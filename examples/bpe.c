/* bpe.c — byte-level BPE (GPT-2 / Tekken style) over a GGUF tokenizer. See bpe.h. */
#include "bpe.h"
#include "gguf.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include "unicode_numbers.h"
#include "unicode_letters.h"
#include "unicode_marks.h"
#include "unicode_qwen35.h"

/* ── string -> int open-addressing hashmap ─────────────────────────────────── */
typedef struct { char **keys; int *vals; int cap; int n; } smap;

static unsigned long fnv1a(const char *s) {
    unsigned long h = 1469598103934665603UL;
    while (*s) { h ^= (unsigned char)*s++; h *= 1099511628211UL; }
    return h;
}
static void smap_init(smap *m, int cap) {
    if (cap < 8) cap = 8;
    m->cap = cap; m->n = 0;
    m->keys = (char**)calloc(cap, sizeof(char*));
    m->vals = (int*)calloc(cap, sizeof(int));
}
static void smap_put(smap *m, const char *k, int v) {
    unsigned long h = fnv1a(k) % m->cap;
    while (m->keys[h]) {
        if (strcmp(m->keys[h], k) == 0) { m->vals[h] = v; return; }
        h = (h + 1) % m->cap;
    }
    m->keys[h] = strdup(k); m->vals[h] = v; m->n++;
}
static int smap_get(const smap *m, const char *k) {
    unsigned long h = fnv1a(k) % m->cap;
    while (m->keys[h]) {
        if (strcmp(m->keys[h], k) == 0) return m->vals[h];
        h = (h + 1) % m->cap;
    }
    return -1;
}
static void smap_free(smap *m) {
    for (int i = 0; i < m->cap; i++) free(m->keys[i]);
    free(m->keys); free(m->vals);
}

/* ── GPT-2 bytes<->unicode ─────────────────────────────────────────────────── */
static void build_byte_table(int cp[256], int cp2byte[512]) {
    for (int i = 0; i < 512; i++) cp2byte[i] = -1;
    int n = 0;
    for (int b = 0; b < 256; b++) {
        int printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        cp[b] = printable ? b : (256 + n);
        if (!printable) n++;
    }
    for (int b = 0; b < 256; b++) if (cp[b] < 512) cp2byte[cp[b]] = b;
}
static int utf8_enc(int cp, char *out) {
    if (cp < 0x80) { out[0] = (char)cp; return 1; }
    if (cp < 0x800) { out[0] = (char)(0xC0 | (cp >> 6)); out[1] = (char)(0x80 | (cp & 0x3F)); return 2; }
    out[0] = (char)(0xE0 | (cp >> 12)); out[1] = (char)(0x80 | ((cp >> 6) & 0x3F)); out[2] = (char)(0x80 | (cp & 0x3F)); return 3;
}
/* Four-byte sequences are not an edge case, they are every emoji. Without this arm a lead
 * byte of 0xF0 was taken as one character and the three continuation bytes as three more,
 * none of which is a legal token, so a vocabulary that has 🍦 whole fell back to four byte
 * tokens for it — correct text out, wrong ids, and the ids are the model's input. */
static int utf8_dec(const char *s, int *cp) {
    unsigned char c = (unsigned char)s[0];
    if (c < 0x80) { *cp = c; return 1; }
    if ((c >> 5) == 0x6) { *cp = ((c & 0x1F) << 6) | ((unsigned char)s[1] & 0x3F); return 2; }
    if ((c >> 4) == 0xE) { *cp = ((c & 0xF) << 12) | (((unsigned char)s[1] & 0x3F) << 6) | ((unsigned char)s[2] & 0x3F); return 3; }
    if ((c >> 3) == 0x1E) {
        *cp = ((c & 0x07) << 18) | (((unsigned char)s[1] & 0x3F) << 12)
            | (((unsigned char)s[2] & 0x3F) << 6) | ((unsigned char)s[3] & 0x3F);
        return 4;
    }
    *cp = c; return 1;
}

/* ── tokenizer ─────────────────────────────────────────────────────────────── */
struct bpe_tokenizer {
    char **tokens; int n_tokens;   /* id -> token string */
    smap vocab;                    /* token string -> id */
    smap merges;                   /* "A B" -> rank (byte-level only) */
    int byte_cp[256];
    int cp2byte[512];
    /* SentencePiece: no merge list, a score per token, space written U+2581,
     * and every byte available as a "<0xHH>" token to fall back on. */
    int spm;
    float *scores;
    int byte_id[256];              /* byte -> id of "<0xHH>", or -1 */
    /* Gemma 4 is the third shape and it is not deducible from the file's contents: it
     * carries BOTH a merge list and a score per token, so the "merges means byte-level,
     * scores means SentencePiece" rule sends it to the wrong one. It is SPM-style BPE —
     * spaces written U+2581 and byte fallback like SentencePiece, merges by rank on raw
     * UTF-8 like BPE, and no word-level pre-split at all, only a break at newlines. The
     * only signal is the name in tokenizer.ggml.model, which is what llama.cpp reads too. */
    int spm_bpe;
    /* Which pre-tokenizer the file asks for, from tokenizer.ggml.pre. llama.cpp keeps a
     * regex per family here and picks by this key; the two that differ for the models this
     * tree runs are kept below, chosen the same way. Getting it wrong is silent: the ids
     * shift from the first whitespace onward and the text still reads like text. */
    int pre_qwen2;
    int pre_smollm;
    int pre_qwen35_ascii;
    int pre_qwen35;        /* the official split over NFC text; 2 once normalized */
    int pre_qwen3;         /* the same split without \p{M}; 2 once normalized */
    int pre_lfm2;          /* llama.cpp's llama3 split, with ignore_merges */
    int *special_id, n_special;
    /* Tokens the file marks USER_DEFINED. They are stored as literal text rather than in the
     * byte-level encoding — a run of four real spaces, not four 'Ġ' — so the merge path can
     * never produce them, and the reference matches them against the raw text before it runs.
     * Skipping this step is quiet on prose and wrong on indented code: OLMoE's vocabulary
     * carries twenty-five of these and they are all whitespace runs. */
    int *added_id;      /* ids, longest string first */
    int n_added;
    int add_bos, bos_id, bos_declared;
    int add_space_prefix;
    /* PEN7 writes byte surfaces in the reversible GPT-2 alphabet, but applies
     * its own whole-input, ASCII-lowercase, ordered merge-pass algorithm. */
    int penelope;
    int32_t *pen_pairs;
    int pen_max_bytes;
};

/* U+2581 LOWER ONE EIGHTH BLOCK — SentencePiece's space. */
#define SPM_SPACE "\xE2\x96\x81"

/* What GPT-2's \s matches: the six characters C calls whitespace, spelled out because
 * isspace() answers by locale and a tokenizer must not. */
static int nt_is_ws(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

/* The value of a "<0xHH>" token, or -1 for anything else. */
static int byte_token_value(const char *s) {
    if (!s || s[0] != '<' || s[1] != '0' || s[2] != 'x' || s[5] != '>' || s[6]) return -1;
    int hi = -1, lo = -1;
    for (int k = 0; k < 2; k++) {
        char c = s[3 + k];
        int v = (c >= '0' && c <= '9') ? c - '0'
              : (c >= 'A' && c <= 'F') ? c - 'A' + 10
              : (c >= 'a' && c <= 'f') ? c - 'a' + 10 : -1;
        if (v < 0) return -1;
        if (k == 0) hi = v; else lo = v;
    }
    return hi * 16 + lo;
}

bpe_tokenizer *bpe_load(const char *path) {
    int nt = 0;
    char **toks = gguf_read_str_array(path, "tokenizer.ggml.tokens", &nt);
    if (!toks || nt <= 0) return NULL;
    int nm = 0;
    char **mg = gguf_read_str_array(path, "tokenizer.ggml.merges", &nm);

    bpe_tokenizer *t = (bpe_tokenizer*)calloc(1, sizeof(*t));
    t->tokens = toks; t->n_tokens = nt;
    build_byte_table(t->byte_cp, t->cp2byte);
    smap_init(&t->vocab, nt * 2);
    for (int i = 0; i < nt; i++) if (toks[i]) smap_put(&t->vocab, toks[i], i);
    smap_init(&t->merges, (nm > 0 ? nm : 1) * 2);
    for (int i = 0; i < nm; i++) if (mg[i]) smap_put(&t->merges, mg[i], i); /* rank = line index */
    for (int i = 0; i < nm; i++) free(mg[i]);
    free(mg);

    /* Which scheme this file carries is decided by what it gives us to work
     * with, not by the name it goes under: a merge list means byte-level BPE
     * and merge ranks; a score per token and no merges means SentencePiece,
     * where the same two operations do not exist. Getting this wrong is quiet
     * — byte-level encode over a SentencePiece vocabulary finds no token for a
     * space and used to drop it, which reads as text with the spaces missing. */
    /* USER_DEFINED is type 4 in tokenizer.ggml.token_type. CONTROL (3) is deliberately left
     * out: the reference only splits on those when asked to parse specials, and a prompt that
     * happens to spell one should not become that token by accident. */
    /* qwen2 lets a word absorb one preceding character that is neither letter, digit nor
     * newline — a tab or a space alike — and takes a run of newlines whole. GPT-2, and the
     * olmo variant OLMoE declares, hand a whitespace run's last character to the word only
     * when it is a space. Anything else, including a file with no key at all, gets the GPT-2
     * rule, which is what llama.cpp falls back to. */
    char pre[64] = {0};
    if (gguf_read_str_kv(path, "tokenizer.ggml.pre", pre, sizeof(pre)) == 0) {
        t->pre_qwen2 = (strcmp(pre, "qwen2") == 0);
        t->pre_smollm = (strcmp(pre, "smollm") == 0);
        t->pre_qwen35_ascii = (strcmp(pre, "qwen35-ascii") == 0);
        t->pre_qwen35 = (strcmp(pre, "qwen35") == 0);
        t->pre_qwen3 = (strcmp(pre, "qwen3") == 0);
        t->pre_lfm2 = (strcmp(pre, "lfm2") == 0);
    }

    int ntt = 0;
    int32_t *ttypes = gguf_read_i32_array(path, "tokenizer.ggml.token_type", &ntt);
    if (ttypes && ntt == nt) {
        for (int i = 0; i < nt; i++)
            if (ttypes[i] == 4 && toks[i] && toks[i][0]) t->n_added++;
        if (t->n_added) {
            t->added_id = (int*)calloc((size_t)t->n_added, sizeof(int));
            int k = 0;
            for (int i = 0; i < nt; i++)
                if (ttypes[i] == 4 && toks[i] && toks[i][0]) t->added_id[k++] = i;
            /* Longest first, so the scan takes the longest match at each position the way a
             * longest-match scan must; insertion sort over a couple of dozen entries. */
            for (int a = 1; a < t->n_added; a++) {
                int v = t->added_id[a];
                size_t vl = strlen(toks[v]);
                int b = a - 1;
                while (b >= 0 && strlen(toks[t->added_id[b]]) < vl) {
                    t->added_id[b + 1] = t->added_id[b];
                    b--;
                }
                t->added_id[b + 1] = v;
            }
        }
    }
    if(ttypes && ntt==nt) {
        for(int i=0;i<nt;i++)if((ttypes[i]==3 || ttypes[i]==4) && toks[i] && toks[i][0])t->n_special++;
        t->special_id=calloc((size_t)t->n_special,sizeof(int));
        if(t->n_special && !t->special_id){free(ttypes);bpe_free(t);return NULL;}
        int k=0;
        for(int i=0;i<nt;i++)if((ttypes[i]==3 || ttypes[i]==4) && toks[i] && toks[i][0])t->special_id[k++]=i;
        for(int a=1;a<t->n_special;a++) {
            int v=t->special_id[a],b=a-1;size_t len=strlen(toks[v]);
            while(b>=0 && strlen(toks[t->special_id[b]])<len){t->special_id[b+1]=t->special_id[b];b--;}
            t->special_id[b+1]=v;
        }
    }
    free(ttypes);

    int ns = 0;
    float *scores = gguf_read_f32_array(path, "tokenizer.ggml.scores", &ns);
    if (nm <= 0 && scores && ns == nt) {
        t->spm = 1;
        t->scores = scores;
        for (int b = 0; b < 256; b++) {
            char name[8];
            snprintf(name, sizeof(name), "<0x%02X>", b);
            t->byte_id[b] = smap_get(&t->vocab, name);
        }
    } else {
        free(scores);
        for (int b = 0; b < 256; b++) t->byte_id[b] = -1;
    }

    /* The name settles what the contents cannot. Gemma 4 hands us merges and scores both,
     * and it wants neither of the two paths above. */
    char model_name[64] = {0};
    if (gguf_read_str_kv(path, "tokenizer.ggml.model", model_name, sizeof(model_name)) == 0 &&
        strcmp(model_name, "gemma4") == 0 && nm > 0) {
        t->spm = 0;
        t->spm_bpe = 1;
        for (int b = 0; b < 256; b++) {
            char name[8];
            snprintf(name, sizeof(name), "<0x%02X>", b);
            t->byte_id[b] = smap_get(&t->vocab, name);
        }
    }

    /* Whether a sequence opens with a beginning-of-text token, for every scheme and not
     * just for the one that noticed first.
     *
     * The rule is: the file decides, and when the file declines to say, nothing is
     * prepended. That is deliberately not what the reference does — it falls back to a
     * default per tokenizer kind, true for SentencePiece — and the reason is measured
     * rather than preferred. Every foreign model on this machine states the key outright:
     * Ministral-3-3B says true, Qwen3.5-0.8B, Qwen3-4B, smallcoder-303M, wtforacle and
     * doe-coder all say false. Ministral is the one that matters twice, because it is a
     * byte-level file that wants an opening marker — so "byte-level means no BOS" is not
     * a safe default either. The key is the answer; the scheme is not.
     *
     * The only file here that omits the key is one of ours, and it demonstrably was not
     * trained with one: nano_arianna Q8_0 at temp 0 answers "the cathedral of the French
     * language, the most important document in the world" without a prepended <s>, and
     * "the pain, there there there there" with one. "Resonance is" degenerates to
     * whitespace. Guessing on this file's behalf costs the model its voice, and the
     * reference's guess is the one that costs it.
     *
     * So a file that says nothing gets nothing, and the disagreement with llama-tokenize
     * that follows is a disagreement about a question the file did not answer. */
    {
        uint64_t v = 0;
        t->bos_declared = (gguf_read_uint_kv(path, "tokenizer.ggml.add_bos_token", &v) == 0);
        /* One family keeps a default, and it keeps it because somebody measured it rather
         * than assumed it: Gemma 4 without its opening marker answers a different question.
         * That is a statement about that family, not about SentencePiece at large, so it
         * does not spread to the file above it. */
        t->add_bos = t->bos_declared ? (int)v : (t->spm_bpe ? 1 : 0);
        uint64_t b = 0;
        t->bos_id = (gguf_read_uint_kv(path, "tokenizer.ggml.bos_token_id", &b) == 0)
                  ? (int)b : (t->spm_bpe ? 2 : 1);
        if (t->add_bos && (t->bos_id < 0 || t->bos_id >= t->n_tokens)) {
            fprintf(stderr, "bpe: bos id %d is outside a %d-token vocabulary — not prepending\n",
                    t->bos_id, t->n_tokens);
            t->add_bos = 0;
        }
    }
    /* SentencePiece defaults to a dummy prefix; Gemma 3 explicitly disables it. */
    uint64_t prefix = 1;
    if (gguf_read_uint_kv(path, "tokenizer.ggml.add_space_prefix", &prefix) != 0)
        prefix = 1;
    t->add_space_prefix = prefix != 0;
    if (!strcmp(model_name, "penelope")) {
        char algorithm[64] = {0}; uint64_t lower = 0, limit = 0, vocab = 0, eos = 1;
        int np = 0;
        t->pen_pairs = gguf_read_i32_array(path, "tokenizer.penelope.merge_pairs", &np);
        if (nt < 256 || nt > 65536 || np != 2*(nt-256) || !t->pen_pairs || nm != nt-256 ||
            !t->bos_declared || t->add_bos || t->n_added ||
            gguf_read_uint_kv(path, "penelope.vocab_size", &vocab) || vocab != (uint64_t)nt ||
            gguf_read_uint_kv(path, "tokenizer.ggml.add_eos_token", &eos) || eos != 0 ||
            gguf_read_str_kv(path, "tokenizer.penelope.algorithm", algorithm, sizeof(algorithm)) ||
            strcmp(algorithm, "byte-rank-pass-v1") ||
            gguf_read_uint_kv(path, "tokenizer.penelope.lowercase_ascii", &lower) || lower != 1 ||
            gguf_read_uint_kv(path, "tokenizer.penelope.max_input_bytes", &limit) || limit != 8191)
            goto pen_invalid;
        /* Validate the redundant surface table against every exact merge ID.
         * Strings here have no embedded NUL: byte zero is its alphabet codepoint. */
        for (int i = 0; i < nt; i++) {
            if (!toks[i]) goto pen_invalid;
            if (i < 256) {
                char encoded[5] = {0}; utf8_enc(t->byte_cp[i], encoded);
                if (strcmp(toks[i], encoded)) goto pen_invalid;
            } else {
                int left = t->pen_pairs[2*(i-256)], right = t->pen_pairs[2*(i-256)+1];
                if (left < 0 || right < 0 || left >= i || right >= i) goto pen_invalid;
                size_t a = strlen(toks[left]), b = strlen(toks[right]);
                if (strlen(toks[i]) != a+b || memcmp(toks[i], toks[left], a) ||
                    memcmp(toks[i]+a, toks[right], b)) goto pen_invalid;
            }
        }
        t->penelope = 1; t->pen_max_bytes = (int)limit;
        t->spm = t->spm_bpe = t->add_space_prefix = 0;
    }
    return t;
pen_invalid:
    fprintf(stderr, "bpe: invalid Penelope tokenizer contract\n");
    bpe_free(t);
    return NULL;
}

int bpe_add_bos(const bpe_tokenizer *t)      { return t ? t->add_bos : 0; }
int bpe_bos_id(const bpe_tokenizer *t)       { return t ? t->bos_id : -1; }
int bpe_bos_declared(const bpe_tokenizer *t) { return t ? t->bos_declared : 0; }

void bpe_free(bpe_tokenizer *t) {
    if (!t) return;
    for (int i = 0; i < t->n_tokens; i++) free(t->tokens[i]);
    free(t->tokens);
    smap_free(&t->vocab); smap_free(&t->merges);
    free(t->scores);
    free(t->added_id);
    free(t->special_id);
    free(t->pen_pairs);
    free(t);
}

int bpe_n_vocab(const bpe_tokenizer *t) { return t ? t->n_tokens : 0; }
int bpe_token_id(const bpe_tokenizer *t, const char *token) { return t ? smap_get(&t->vocab, token) : -1; }

/* A symbol that no token covers and no byte token can carry. Said once per
 * process, because the alternative — the old behaviour — was saying nothing
 * and returning a sentence with holes in it. */
static void warn_dropped(const char *what) {
    static int said = 0;
    if (said) return;
    said = 1;
    fprintf(stderr, "bpe: no token and no byte fallback for %s — input is being lost\n", what);
}

/* ── SentencePiece ──────────────────────────────────────────────────────────
 * Spaces become U+2581 and one is prepended, which is what these vocabularies
 * were built over: 22965 of nano_arianna's 32000 tokens begin with it. Symbols
 * start as UTF-8 characters and the adjacent pair with the highest score is
 * merged until no adjacent pair is a token, which is SentencePiece's rule and
 * not BPE's rank order.
 *
 * The pair scores are kept beside the symbols and only the two around a merge
 * are recomputed, so the vocabulary is consulted O(n) times for the whole
 * string rather than once per scan. Finding the best pair is still a walk, and
 * at the length of a chat line that walk is cheaper than a heap. */
static int spm_encode(const bpe_tokenizer *t, const char *text, int *out, int cap) {
    size_t L = strlen(text);
    if (!L) {
        if (t->add_bos && cap > 0) { out[0] = t->bos_id; return 1; }
        return 0;
    }
    char *buf = (char*)malloc((L + 1) * 3 + 1);
    if (!buf) return 0;
    size_t bl = 0;
    if (t->add_space_prefix && L) { memcpy(buf + bl, SPM_SPACE, 3); bl += 3; }
    for (size_t i = 0; i < L; i++) {
        if (text[i] == ' ') { memcpy(buf + bl, SPM_SPACE, 3); bl += 3; }
        else buf[bl++] = text[i];
    }
    buf[bl] = 0;

    int *off = (int*)malloc((bl + 1) * sizeof(int));
    int *len = (int*)malloc((bl + 1) * sizeof(int));
    int *prv = (int*)malloc((bl + 1) * sizeof(int));
    int *nxt = (int*)malloc((bl + 1) * sizeof(int));
    float *ps = (float*)malloc((bl + 1) * sizeof(float));
    char *tmp = (char*)malloc(bl + 1);
    if (!off || !len || !prv || !nxt || !ps || !tmp) {
        free(buf); free(off); free(len); free(prv); free(nxt); free(ps); free(tmp);
        return 0;
    }

    int n = 0;
    for (size_t i = 0; i < bl; ) {
        unsigned char c = (unsigned char)buf[i];
        int adv = (c < 0x80) ? 1 : (c < 0xE0) ? 2 : (c < 0xF0) ? 3 : 4;
        if (i + (size_t)adv > bl) adv = 1;
        off[n] = (int)i; len[n] = adv;
        prv[n] = n - 1; nxt[n] = -1;
        if (n > 0) nxt[n - 1] = n;
        n++; i += adv;
    }

    /* score of merging symbol i with the one after it, or "not a token" */
    #define PAIR(i) do { \
        int r_ = nxt[i]; \
        if (r_ < 0) { ps[i] = -1e30f; break; } \
        memcpy(tmp, buf + off[i], (size_t)(len[i] + len[r_])); \
        tmp[len[i] + len[r_]] = 0; \
        int id_ = smap_get(&t->vocab, tmp); \
        ps[i] = (id_ >= 0) ? t->scores[id_] : -1e30f; \
    } while (0)

    for (int i = 0; i < n; i++) PAIR(i);

    for (;;) {
        int bi = -1; float best = -1e30f;
        for (int i = 0; i >= 0; i = nxt[i]) if (ps[i] > best) { best = ps[i]; bi = i; }
        if (bi < 0) break;                       /* nothing adjacent is a token */
        int r = nxt[bi];
        len[bi] += len[r];
        nxt[bi] = nxt[r];
        if (nxt[r] >= 0) prv[nxt[r]] = bi;
        PAIR(bi);
        if (prv[bi] >= 0) PAIR(prv[bi]);
    }
    #undef PAIR

    int no = 0;
    if (t->add_bos && no < cap) out[no++] = t->bos_id;
    for (int i = 0; i >= 0 && no < cap; i = nxt[i]) {
        memcpy(tmp, buf + off[i], (size_t)len[i]);
        tmp[len[i]] = 0;
        int id = smap_get(&t->vocab, tmp);
        if (id >= 0) { out[no++] = id; continue; }
        /* One character the vocabulary does not carry. Its bytes do. */
        for (int b = 0; b < len[i] && no < cap; b++) {
            int bid = t->byte_id[(unsigned char)buf[off[i] + b]];
            if (bid >= 0) out[no++] = bid;
            else warn_dropped(tmp);
        }
    }

    free(buf); free(off); free(len); free(prv); free(nxt); free(ps); free(tmp);
    return no;
}

/* Gemma 4: spaces become U+2581, the text is broken only where newlines are, and each piece
 * is merged by rank over its UTF-8 characters. No word-level pre-split, which is the part
 * that separates this from byte-level BPE — a merge is allowed to cross what other families
 * treat as a word boundary, and forbidding that is what produced nine tokens where the
 * reference produces five. */
static int spm_bpe_encode(const bpe_tokenizer *t, const char *text, int *out, int cap) {
    int no = 0;
    if (t->add_bos && no < cap) out[no++] = t->bos_id;

    /* Escape first: one pass, ' ' -> three bytes. */
    int L = (int)strlen(text);
    char *esc = (char*)malloc((size_t)L * 3 + 1);
    if (!esc) return no;
    int el = 0;
    for (int i = 0; i < L; i++) {
        if (text[i] == ' ') { memcpy(esc + el, SPM_SPACE, 3); el += 3; }
        else esc[el++] = text[i];
    }
    esc[el] = 0;

    int i = 0;
    while (i < el) {
        /* One chunk is a run of newlines or a run of everything else. */
        int nl = (esc[i] == '\n');
        int j = i;
        while (j < el && ((esc[j] == '\n') == nl)) j++;

        /* A pure run of newlines that the vocabulary already has stays whole — the merge
         * table cannot be consulted for it, and llama.cpp special-cases it the same way. */
        char whole[64];
        if (nl && j - i < (int)sizeof(whole)) {
            memcpy(whole, esc + i, (size_t)(j - i));
            whole[j - i] = 0;
            int id = smap_get(&t->vocab, whole);
            if (id >= 0) {
                if (no < cap) out[no++] = id;
                i = j;
                continue;
            }
        }

        /* Symbols start as UTF-8 characters, then merge by lowest rank. */
        int nsym = 0;
        for (int p = i; p < j; ) { int cp; p += utf8_dec(esc + p, &cp); nsym++; }
        char **sym = (char**)malloc((size_t)nsym * sizeof(char*));
        int s = 0;
        for (int p = i; p < j; ) {
            int cp; int n = utf8_dec(esc + p, &cp);
            sym[s] = (char*)malloc((size_t)n + 1);
            memcpy(sym[s], esc + p, (size_t)n); sym[s][n] = 0;
            p += n; s++;
        }
        int ns = nsym;
        while (ns > 1) {
            int best_rank = INT_MAX, bi = -1;
            char key[512];
            for (int b = 0; b < ns - 1; b++) {
                size_t la = strlen(sym[b]), lb = strlen(sym[b + 1]);
                if (la + lb + 2 > sizeof(key)) continue;
                memcpy(key, sym[b], la); key[la] = ' ';
                memcpy(key + la + 1, sym[b + 1], lb); key[la + 1 + lb] = 0;
                int r = smap_get(&t->merges, key);
                if (r >= 0 && r < best_rank) { best_rank = r; bi = b; }
            }
            if (bi < 0) break;
            char *merged = (char*)malloc(strlen(sym[bi]) + strlen(sym[bi + 1]) + 1);
            strcpy(merged, sym[bi]); strcat(merged, sym[bi + 1]);
            free(sym[bi]); free(sym[bi + 1]); sym[bi] = merged;
            for (int b = bi + 1; b < ns - 1; b++) sym[b] = sym[b + 1];
            ns--;
        }
        for (int b = 0; b < ns; b++) {
            int id = smap_get(&t->vocab, sym[b]);
            if (id >= 0) { if (no < cap) out[no++] = id; }
            else {
                /* Byte fallback, one <0xHH> per byte of whatever did not resolve. */
                for (const unsigned char *p = (const unsigned char*)sym[b]; *p; p++) {
                    int bid = t->byte_id[*p];
                    if (bid >= 0) { if (no < cap) out[no++] = bid; }
                    else warn_dropped(sym[b]);
                }
            }
            free(sym[b]);
        }
        free(sym);
        i = j;
    }
    free(esc);
    return no;
}

/* Byte-level BPE over one stretch of text with no added token in it. */
static int bpe_encode_span(const bpe_tokenizer *t, const char *text, int len, int *out, int cap);

/* Bounded UTF-8 decoding for the number pre-split. Invalid/truncated input
 * remains an ordinary byte, never a numeric codepoint or an out-of-span read. */
static int smollm_codepoint(const char *s, int len, unsigned int *cp) {
    unsigned int c = (unsigned char)s[0];
    int n = c < 0x80 ? 1 : c >= 0xC2 && c <= 0xDF ? 2 :
            c >= 0xE0 && c <= 0xEF ? 3 : c >= 0xF0 && c <= 0xF4 ? 4 : 1;
    *cp = c < 0x80 ? c : 0x110000;
    if (n > len || n == 1) return 1;
    c &= (1u << (7 - n)) - 1;
    for (int i = 1; i < n; i++) {
        unsigned int b = (unsigned char)s[i];
        if ((b & 0xC0) != 0x80) return 1;
        c = (c << 6) | (b & 0x3F);
    }
    if ((n == 2 && c < 0x80) || (n == 3 && c < 0x800) ||
        (n == 4 && c < 0x10000) || c > 0x10FFFF ||
        (c >= 0xD800 && c <= 0xDFFF)) return 1;
    *cp = c;
    return n;
}
static int smollm_is_number(unsigned int cp) {
    size_t lo = 0, hi = sizeof(smollm_numbers) / sizeof(smollm_numbers[0]);
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (cp < smollm_numbers[mid][0]) hi = mid;
        else if (cp > smollm_numbers[mid][1]) lo = mid + 1;
        else return 1;
    }
    return 0;
}
/* SmolLM runs individual Unicode numbers BEFORE its byte-level splitter.
 * Flush both sides: a space cannot merge with a number's first UTF-8 byte,
 * and adjacent numbers cannot merge together. Other declared pre-types retain
 * their existing path. This adds the number stage, not a new regex engine. */
static int smollm_encode_span(const bpe_tokenizer *t, const char *text, int len,
                             int *out, int cap) {
    int no = 0, gap = 0;
    for (int i = 0; i < len;) {
        unsigned int cp;
        int n = smollm_codepoint(text + i, len - i, &cp);
        if (smollm_is_number(cp)) {
            if (i > gap) no += bpe_encode_span(t, text + gap, i - gap, out + no, cap - no);
            no += bpe_encode_span(t, text + i, n, out + no, cap - no);
            gap = i + n;
        }
        i += n;
    }
    if (len > gap) no += bpe_encode_span(t, text + gap, len - gap, out + no, cap - no);
    return no;
}

/* Added tokens are literal before space escaping in every tokenizer scheme.
 * The SentencePiece reference also reapplies its declared dummy prefix to each
 * ordinary fragment following a special token. Gemma declares that prefix off. */
static int scheme_encode_span(const bpe_tokenizer *t, const char *text, int len,
                              int *out, int cap) {
    if (!t->spm && !t->spm_bpe)
        return t->pre_smollm ? smollm_encode_span(t, text, len, out, cap)
                             : bpe_encode_span(t, text, len, out, cap);
    if (len <= 0 || cap <= 0) return 0;
    char *span = (char*)malloc((size_t)len + 1);
    if (!span) return 0;
    memcpy(span, text, (size_t)len); span[len] = 0;
    bpe_tokenizer raw = *t;
    raw.add_bos = 0; /* The outer sequence owns its one BOS. */
    int n = t->spm ? spm_encode(&raw, span, out, cap)
                   : spm_bpe_encode(&raw, span, out, cap);
    free(span);
    return n;
}

/* The NFC form of text for the "qwen35" pre-type, malloc'd; NULL when refused. */
static char *qwen35_nfc(const char *text);

int bpe_encode(const bpe_tokenizer *t, const char *text, int *out, int cap) {
    if (!t || !text || !out || cap <= 0) return 0;
    /* This declared pre-type has an explicit ASCII boundary. NFC is identity
     * on ASCII; Unicode text must use externally verified IDs until NFC lands. */
    if(t->pre_qwen35_ascii)for(const unsigned char *p=(const unsigned char*)text;*p;p++)if(*p>=128)return 0;
    /* The source normalizer is NFC. Text this cannot normalize exactly is refused
     * the same way, before anything is written. */
    if (t->pre_qwen35 == 1 || t->pre_qwen3 == 1) {
        char *nfc = qwen35_nfc(text);
        if (!nfc) return 0;
        bpe_tokenizer view = *t;
        view.pre_qwen35 *= 2;
        view.pre_qwen3 *= 2;
        int n = bpe_encode(&view, nfc, out, cap);
        free(nfc);
        return n;
    }
    if (t->penelope) {
        int seq[8191], len = 0;
        while (text[len] && len < t->pen_max_bytes) {
            unsigned char c = (unsigned char)text[len];
            seq[len++] = c >= 'A' && c <= 'Z' ? c-'A'+'a' : c;
        }
        for (int m = 0; m < t->n_tokens-256; m++) {
            int left = t->pen_pairs[2*m], right = t->pen_pairs[2*m+1], used = 0;
            for (int i = 0; i < len; i++) {
                if (i+1 < len && seq[i] == left && seq[i+1] == right) {
                    seq[used++] = 256+m; i++;
                } else seq[used++] = seq[i];
            }
            len = used;
        }
        if (len > cap) len = cap;
        memcpy(out, seq, (size_t)len*sizeof(int));
        return len;
    }
    if (!t) return 0;               /* the span path reads t->byte_cp on its first line */
    /* Byte-level vocabularies usually say add_bos_token = false and this is a no-op; the
     * ones that ask for it get it here, once, before any span is merged. */
    int bos = (t->add_bos && cap > 0) ? 1 : 0;
    if (bos) out[0] = t->bos_id;
    if (t->n_added <= 0)
        return bos + scheme_encode_span(t, text, (int)strlen(text), out + bos, cap - bos);

    /* Added tokens are matched against the raw text first, longest at each position, and the
     * merge path only ever sees what lies between them. Doing it the other way round cannot
     * work: these tokens are stored as literal bytes, so no sequence of merges over the
     * byte-level alphabet will ever spell one. */
    int no = bos, L = (int)strlen(text), i = 0, gap = 0;
    while (i < L) {
        int hit = -1, hlen = 0;
        for (int a = 0; a < t->n_added; a++) {
            const char *s = t->tokens[t->added_id[a]];
            int sl = (int)strlen(s);
            if (sl && sl <= L - i && memcmp(text + i, s, (size_t)sl) == 0) {
                hit = t->added_id[a]; hlen = sl; break;   /* the list is longest-first */
            }
        }
        if (hit < 0) { i++; continue; }
        if (i > gap) no += scheme_encode_span(t, text + gap, i - gap, out + no, cap - no);
        if (no < cap) out[no++] = hit;
        i += hlen;
        gap = i;
    }
    if (L > gap) no += scheme_encode_span(t, text + gap, L - gap, out + no, cap - no);
    return no;
}

int bpe_encode_raw(const bpe_tokenizer *t, const char *text, int *out, int cap) {
    if (!t) return 0;
    /* Per-call view: token tables remain shared and immutable; no tokenizer state changes. */
    bpe_tokenizer raw = *t;
    raw.add_bos = 0;
    raw.add_space_prefix = 0;
    return bpe_encode(&raw, text, out, cap);
}

int bpe_encode_special(const bpe_tokenizer *t,const char *text,int *out,int cap) {
    if(!t)return 0;
    bpe_tokenizer view=*t;
    view.added_id=t->special_id;view.n_added=t->n_special;
    return bpe_encode(&view,text,out,cap);
}

static int ascii_letter(char c){return (c>='a' && c<='z') || (c>='A' && c<='Z');}
static int ascii_digit(char c){return c>='0' && c<='9';}
static char ascii_lower(char c){return c>='A' && c<='Z'?c+'a'-'A':c;}
/* Exact ASCII restriction of the Qwen3.5 tokenizer.json split regex, in its
 * declared alternative order. One digit per piece, contractions before words,
 * punctuation may absorb newlines, whitespace hands its last byte to a word. */
static int qwen35_ascii_piece(const char *s,int n) {
    if(s[0]=='\'' && n>1) {
        const char *suffix[]={"s","t","re","ve","m","ll","d"};
        for(int k=0;k<7;k++) {
            int len=(int)strlen(suffix[k]),i=0;
            if(n>len)for(;i<len && ascii_lower(s[i+1])==suffix[k][i];i++);
            if(i==len)return len+1;
        }
    }
    int i=0;
    if(!ascii_letter(s[0]) && !ascii_digit(s[0]) && s[0]!='\r' && s[0]!='\n' && n>1 && ascii_letter(s[1]))i=1;
    if(ascii_letter(s[i])){while(i<n && ascii_letter(s[i]))i++;return i;}
    if(ascii_digit(s[0]))return 1;
    i=s[0]==' '?1:0;int start=i;
    while(i<n && !nt_is_ws(s[i]) && !ascii_letter(s[i]) && !ascii_digit(s[i]))i++;
    if(i>start){while(i<n && (s[i]=='\r' || s[i]=='\n'))i++;return i;}
    i=0;int last_nl=-1;
    while(i<n && nt_is_ws(s[i])){if(s[i]=='\r' || s[i]=='\n')last_nl=i;i++;}
    if(last_nl>=0)return last_nl+1;
    if(i==n)return i;
    return i>1?i-1:1;
}

/* ── "lfm2": llama.cpp's llama3 split ─────────────────────────────────────────
 * The pre-type LiquidAI's files declare, which llama.cpp runs through its custom
 * llama3 splitter (unicode_regex_split_custom_llama3) for the pattern
 *   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|
 *    ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
 * Ported alternative by alternative over codepoints; a byte that is not valid
 * UTF-8 is neither letter, number nor space, as the reference's replacement
 * character is not. */
static int range_in(const unsigned int (*r)[2], size_t n, unsigned int cp) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (cp < r[mid][0]) hi = mid;
        else if (cp > r[mid][1]) lo = mid + 1;
        else return 1;
    }
    return 0;
}
static int lfm2_letter(unsigned int cp) {
    return range_in(bpe_letters, sizeof(bpe_letters) / sizeof(bpe_letters[0]), cp);
}
/* \s as the reference's unicode_set_whitespace has it. */
static int lfm2_space(unsigned int cp) {
    return (cp >= 0x09 && cp <= 0x0D) || cp == 0x20 || cp == 0x85 || cp == 0xA0 ||
           cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 ||
           cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}
/* Codepoint at byte offset off of s[0..n); 0 bytes past the end. */
static int lfm2_at(const char *s, int n, int off, unsigned int *cp) {
    if (off >= n) { *cp = 0x110000; return 0; }
    return smollm_codepoint(s + off, n - off, cp);
}
static unsigned int lfm2_lower(unsigned int c) { return c >= 'A' && c <= 'Z' ? c + 32 : c; }

static int lfm2_piece(const char *s, int n) {
    unsigned int c0, c1, c2, c;
    int l0 = lfm2_at(s, n, 0, &c0), l1 = lfm2_at(s, n, l0, &c1), p, l;

    if (c0 == '\'' && l1) {                                /* contractions */
        unsigned int a = lfm2_lower(c1);
        if (a == 's' || a == 't' || a == 'm' || a == 'd') return l0 + l1;
        int l2 = lfm2_at(s, n, l0 + l1, &c2);
        unsigned int b = lfm2_lower(c2);
        if (l2 && ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')))
            return l0 + l1 + l2;
    }
    if (!(c0 == '\r' || c0 == '\n' || smollm_is_number(c0)) &&   /* optional prefix, letters */
        (lfm2_letter(c0) || (l1 && lfm2_letter(c1)))) {
        for (p = l0; (l = lfm2_at(s, n, p, &c)) && lfm2_letter(c); p += l) {}
        return p;
    }
    if (smollm_is_number(c0)) {                            /* one to three numbers */
        int k = 0;
        for (p = 0; k < 3 && (l = lfm2_at(s, n, p, &c)) && smollm_is_number(c); p += l, k++) {}
        return p;
    }
    p = (c0 == ' ') ? l0 : 0;                              /* space?, punctuation, newlines */
    if (lfm2_at(s, n, p, &c) && !(lfm2_space(c) || lfm2_letter(c) || smollm_is_number(c))) {
        while ((l = lfm2_at(s, n, p, &c)) && !(lfm2_space(c) || lfm2_letter(c) || smollm_is_number(c)))
            p += l;
        while (p < n && (s[p] == '\r' || s[p] == '\n')) p++;
        return p;
    }
    if (c0 == ' ' && !l1) return l0;
    int last_nl = 0, last_start = 0, nws = 0;              /* whitespace */
    for (p = 0; (l = lfm2_at(s, n, p, &c)) && lfm2_space(c); p += l, nws++) {
        if (c == '\r' || c == '\n') last_nl = p + l;
        last_start = p;
    }
    if (last_nl) return last_nl;                           /* \s*[\r\n]+ */
    if (nws > 1 && p < n) return last_start;               /* \s+(?!\S) */
    if (nws) return p;                                     /* \s+ */
    return l0;
}

/* ── "qwen35": the official Qwen3.5 split ─────────────────────────────────────
 *   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|
 *    ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
 * Ported alternative by alternative over codepoints, leftmost-first as the
 * reference (tokenizers, Oniguruma) runs it. A word is letters and marks; a mark
 * may also be its one-character prefix. The reference's (?i) folds 'ſ (U+017F)
 * to 's, which llama.cpp's [sS] does not. Only valid UTF-8 reaches this.
 * With marks = 0 it is the "qwen3" split, Qwen3's tokenizer.json regex:
 *   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|
 *    ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
 * where a word is letters only and a mark is punctuation. */
static int qwen35_word(unsigned int cp, int marks) {
    return lfm2_letter(cp) || (marks && range_in(bpe_marks, sizeof(bpe_marks) / sizeof(bpe_marks[0]), cp));
}
static int qwen35_other(unsigned int cp, int marks) {
    return !(lfm2_space(cp) || qwen35_word(cp, marks) || smollm_is_number(cp));
}
static int qwen35_piece(const char *s, int n, int marks) {
    unsigned int c0, c1, c2, c;
    int l0 = lfm2_at(s, n, 0, &c0), l1 = lfm2_at(s, n, l0, &c1), p, l;

    if (c0 == '\'' && l1) {                                /* contractions */
        unsigned int a = c1 == 0x17F ? 's' : lfm2_lower(c1);
        if (a == 's' || a == 't' || a == 'm' || a == 'd') return l0 + l1;
        int l2 = lfm2_at(s, n, l0 + l1, &c2);
        unsigned int b = lfm2_lower(c2);
        if (l2 && ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')))
            return l0 + l1 + l2;
    }
    if (qwen35_word(c0, marks) || (l1 && qwen35_word(c1, marks) &&   /* optional prefix, word */
        !(c0 == '\r' || c0 == '\n' || lfm2_letter(c0) || smollm_is_number(c0)))) {
        for (p = l0; (l = lfm2_at(s, n, p, &c)) && qwen35_word(c, marks); p += l) {}
        return p;
    }
    if (smollm_is_number(c0)) return l0;                   /* one number */
    p = (c0 == ' ') ? l0 : 0;                              /* space?, punctuation, newlines */
    if (lfm2_at(s, n, p, &c) && qwen35_other(c, marks)) {
        while ((l = lfm2_at(s, n, p, &c)) && qwen35_other(c, marks)) p += l;
        while (p < n && (s[p] == '\r' || s[p] == '\n')) p++;
        return p;
    }
    int last_nl = 0, last_start = 0, nws = 0;              /* whitespace */
    for (p = 0; (l = lfm2_at(s, n, p, &c)) && lfm2_space(c); p += l, nws++) {
        if (c == '\r' || c == '\n') last_nl = p + l;
        last_start = p;
    }
    if (last_nl) return last_nl;                           /* \s*[\r\n]+ */
    if (nws > 1 && p < n) return last_start;               /* \s+(?!\S) */
    return nws ? p : l0;                                   /* \s+ */
}

static unsigned int qwen35_ccc(unsigned int cp) {
    size_t lo = 0, hi = sizeof(nfc_ccc) / sizeof(nfc_ccc[0]);
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (cp < nfc_ccc[mid][0]) hi = mid;
        else if (cp > nfc_ccc[mid][1]) lo = mid + 1;
        else return nfc_ccc[mid][2];
    }
    return 0;
}
typedef struct { unsigned int ccc; int len; size_t off; } qwen35_mark;
static int qwen35_mark_cmp(const void *a, const void *b) {
    const qwen35_mark *x = (const qwen35_mark*)a, *y = (const qwen35_mark*)b;
    if (x->ccc != y->ccc) return x->ccc < y->ccc ? -1 : 1;
    return x->off < y->off ? -1 : x->off > y->off;
}
/* UAX #15 quick check. Text with no codepoint in qwen35_refuse is NFC once each run
 * of non-starters is stably sorted by combining class, and that sort is the whole
 * normalization; anything else is refused, invalid UTF-8 included. */
static char *qwen35_nfc(const char *text) {
    size_t n = strlen(text), k = 0, kcap = 0;
    char *out = (char*)malloc(n + 1);
    qwen35_mark *run = NULL;
    if (!out) return NULL;
    memcpy(out, text, n + 1);
    for (size_t i = 0; i <= n; ) {
        unsigned int cp = 0, ccc = 0;
        int l = 1;
        if (i < n) {
            l = smollm_codepoint(text + i, n - i < 4 ? (int)(n - i) : 4, &cp);
            if (cp > 0x10FFFF ||
                range_in(qwen35_refuse, sizeof(qwen35_refuse) / sizeof(qwen35_refuse[0]), cp)) {
                free(out); free(run); return NULL;
            }
            ccc = qwen35_ccc(cp);
        }
        if (ccc) {
            if (k == kcap) {
                kcap = kcap ? 2 * kcap : 16;
                qwen35_mark *grown = (qwen35_mark*)realloc(run, kcap * sizeof(*run));
                if (!grown) { free(out); free(run); return NULL; }
                run = grown;
            }
            run[k].ccc = ccc; run[k].len = l; run[k].off = i; k++;
        } else if (k) {
            size_t at = run[0].off;
            qsort(run, k, sizeof(*run), qwen35_mark_cmp);
            for (size_t m = 0; m < k; m++) {
                memcpy(out + at, text + run[m].off, (size_t)run[m].len);
                at += (size_t)run[m].len;
            }
            k = 0;
        }
        i += (size_t)l;
    }
    free(run);
    return out;
}

static int bpe_encode_span(const bpe_tokenizer *t, const char *span, int L, int *out, int cap) {
    char *text = (char*)malloc((size_t)L + 1);
    if (!text) return 0;
    memcpy(text, span, (size_t)L);
    text[L] = 0;
    int no = 0, i = 0;
    while (i < L) {
        /* pre-tok piece: [i, j), following GPT-2's pattern rather than approximating it.
         *
         * Whitespace is split by `\s+(?!\S)` before anything else: a run of it goes out whole
         * when nothing follows, and otherwise gives up its LAST character. What happens to
         * that last character is decided by the alternatives that come next — ` ?\p{L}+` and
         * its siblings begin with an optional *space*, not with optional whitespace. So a
         * trailing space joins the word after it and a trailing tab or newline does not; it
         * stands alone, matched by the bare `\s+` at the end of the pattern.
         *
         * This treated only ' ' as whitespace until now, which is right for prose and wrong
         * for anything indented with tabs: `x\n\t\tdeep` came out as "x" + "\n\t\tdeep"
         * where the reference reads "x" + "\n\t" + "\t" + "deep", and every id after it
         * differed. Space-indented code happened to agree, which is why it went unseen. */
        int j;
        if (t->pre_qwen35_ascii) {
            j=i+qwen35_ascii_piece(text+i,L-i);
        } else if (t->pre_qwen35 || t->pre_qwen3) {
            j = i + qwen35_piece(text + i, L - i, t->pre_qwen35 != 0);
        } else if (t->pre_lfm2) {
            j = i + lfm2_piece(text + i, L - i);
        } else if (t->pre_qwen2) {
            /* Qwen's word prefix permits a tab as well as a space. A mixed whitespace
             * run must therefore give up its last character, not merge the whole run
             * into the word. Its earlier \s*[\r\n]+ alternative consumes through the
             * last newline first; trailing space/tab runs remain a complete piece. */
            int run = 0, last_nl = -1;
            while (i + run < L && nt_is_ws(text[i + run])) {
                if (text[i + run] == '\r' || text[i + run] == '\n') last_nl = run;
                run++;
            }
            if (last_nl >= 0) j = i + last_nl + 1;
            else if (run > 1) j = (i + run < L) ? i + run - 1 : L;
            else {
                j = i + 1;
                while (j < L && text[j] != ' ') j++;
            }
        } else {
            int run = 0;
            while (i + run < L && nt_is_ws(text[i + run])) run++;
            if (run > 0) {
                if (i + run >= L)      j = L;           /* nothing follows: the run goes whole */
                else if (run > 1)      j = i + run - 1; /* the last character goes to the word */
                else if (text[i] == ' ') {              /* a lone space joins the word after it */
                    j = i + 1;
                    while (j < L && !nt_is_ws(text[j])) j++;
                } else                 j = i + 1;       /* a lone tab or newline stands alone */
            } else {
                j = i + 1;
                while (j < L && !nt_is_ws(text[j])) j++;
            }
        }
        int nsym = j - i;
        char **sym = (char**)malloc(nsym * sizeof(char*));
        for (int b = 0; b < nsym; b++) {
            char buf[8];
            int cp = t->byte_cp[(unsigned char)text[i + b]];
            int n = utf8_enc(cp, buf); buf[n] = 0;
            sym[b] = strdup(buf);
        }
        if (t->pre_lfm2 && nsym > 1) {
            /* ignore_merges, as the reference sets it for this pre-type: a piece the
             * vocabulary holds whole is that one token, whatever the merges would build. */
            size_t tot = 0;
            for (int b = 0; b < nsym; b++) tot += strlen(sym[b]);
            char *whole = (char*)malloc(tot + 1);
            int id = -1;
            if (whole) {
                whole[0] = 0;
                for (int b = 0; b < nsym; b++) strcat(whole, sym[b]);
                id = smap_get(&t->vocab, whole);
                free(whole);
            }
            if (id >= 0) {
                if (no < cap) out[no++] = id;
                for (int b = 0; b < nsym; b++) free(sym[b]);
                free(sym);
                i = j;
                continue;
            }
        }
        int ns = nsym;
        while (ns > 1) {
            int best_rank = INT_MAX, bi = -1;
            char key[512];
            for (int b = 0; b < ns - 1; b++) {
                snprintf(key, sizeof(key), "%s %s", sym[b], sym[b + 1]);
                int r = smap_get(&t->merges, key);
                if (r >= 0 && r < best_rank) { best_rank = r; bi = b; }
            }
            if (bi < 0) break;
            char *merged = (char*)malloc(strlen(sym[bi]) + strlen(sym[bi + 1]) + 1);
            strcpy(merged, sym[bi]); strcat(merged, sym[bi + 1]);
            free(sym[bi]); free(sym[bi + 1]); sym[bi] = merged;
            for (int b = bi + 1; b < ns - 1; b++) sym[b] = sym[b + 1];
            ns--;
        }
        for (int b = 0; b < ns; b++) {
            int id = smap_get(&t->vocab, sym[b]);
            if (id >= 0) { if (no < cap) out[no++] = id; }
            else warn_dropped(sym[b]);
            free(sym[b]);
        }
        free(sym);
        i = j;
    }
    free(text);            /* the span copy this function made, not the caller's */
    return no;
}

int bpe_decode_token_capacity(const bpe_tokenizer *t, int id) {
    if (!t || id < 0 || id >= t->n_tokens || !t->tokens[id]) return 0;
    size_t n = strlen(t->tokens[id]);
    /* Every current decoder copies or contracts its stored byte spelling. */
    return n < INT_MAX ? (int)n + 1 : 0;
}

int bpe_decode_token(const bpe_tokenizer *t, int id, char *buf, int cap) {
    if (!t || !buf || cap <= 0 || id < 0 || id >= t->n_tokens || !t->tokens[id]) return 0;
    const char *s = t->tokens[id];
    if (t->spm || t->spm_bpe) {
        /* A byte token carries one byte. Everything else is text in which
         * U+2581 stands for a space — three bytes wide, so the table the
         * byte-level path reads (512 entries) could never have mapped it. */
        int bv = byte_token_value(s);
        if (bv >= 0) {
            if (cap < 2) { if (cap > 0) buf[0] = 0; return 0; }
            buf[0] = (char)bv; buf[1] = 0; return 1;
        }
        int n = 0;
        for (int i = 0; s[i] && n < cap - 1; ) {
            if ((unsigned char)s[i] == 0xE2 && (unsigned char)s[i+1] == 0x96
                                            && (unsigned char)s[i+2] == 0x81) {
                buf[n++] = ' '; i += 3;
            } else buf[n++] = s[i++];
        }
        buf[n] = 0;
        return n;
    }
    /* An added token is literal text and was never in the byte-level alphabet, so running it
     * through that table drops every byte it does not recognise — a run of real spaces comes
     * out empty, which is how indentation disappeared from generated code while the ids were
     * right all along. Copy it as it stands. */
    for (int a = 0; a < t->n_added; a++) {
        if (t->added_id[a] != id) continue;
        int len = (int)strlen(s);
        if (len > cap - 1) len = cap - 1;
        if (len < 0) len = 0;
        memcpy(buf, s, (size_t)len);
        buf[len] = 0;
        return len;
    }

    int L = (int)strlen(s), i = 0, n = 0;
    while (i < L && n < cap - 1) {
        int cp; int adv = utf8_dec(s + i, &cp); i += adv;
        int byte = (cp >= 0 && cp < 512) ? t->cp2byte[cp] : -1;
        if (byte >= 0) buf[n++] = (char)byte;
    }
    buf[n] = 0;
    return n;
}

#ifdef BPE_TEST
/* The gate this file had all along, pointed at both schemes instead of one.
 *
 * What it asserts is the property a tokenizer has to have and the one that was
 * broken: text goes in and the same text comes back. SentencePiece prepends a
 * space to what it encodes — add_dummy_prefix, which is what these vocabularies
 * were built over — so the expected answer there carries one leading space and
 * says so rather than being trimmed into looking tidy.
 *
 *   cc -O2 -I. -DBPE_TEST -o bpe_test examples/bpe.c gguf.c notorch.c -lm
 *   ./bpe_test model.gguf   → BPE_OK
 */
int main(int argc, char **argv) {
    if (argc < 2) { printf("usage: %s <gguf> [text ...]\n", argv[0]); return 1; }
    bpe_tokenizer *t = bpe_load(argv[1]);
    if (!t) { printf("bpe_load failed\n"); return 1; }
    printf("bpe  vocab=%d scheme=%s\n", bpe_n_vocab(t),
           t->spm ? "sentencepiece (scores, U+2581, byte fallback)"
                  : "byte-level BPE (merge ranks)");

    static const char *DEFAULT_CASES[] = {
        "The capital of France is Paris.",
        "Privet, mir! Hello world.",
        "  leading and trailing  ",
        "1234567890 !@#$%^&*()",
        "resonance",
        "\xF0\x9F\x94\xA5 fire",          /* not in any of these vocabularies */
    };
    const char **cases = DEFAULT_CASES;
    int ncase = (int)(sizeof(DEFAULT_CASES) / sizeof(DEFAULT_CASES[0]));
    if (argc > 2) { cases = (const char**)&argv[2]; ncase = argc - 2; }

    int fails = 0, ids[4096];
    char out[8192], want[8192];
    for (int c = 0; c < ncase; c++) {
        const char *text = cases[c];
        int n = bpe_encode(t, text, ids, 4096);
        int on = 0;
        for (int i = 0; i < n; i++)
            on += bpe_decode_token(t, ids[i], out + on, (int)sizeof(out) - on);
        out[on] = 0;
        snprintf(want, sizeof(want), "%s%s", t->spm ? " " : "", text);
        int ok = (strcmp(out, want) == 0);
        if (!ok) fails++;
        printf("bpe  [%d tok / %d bytes] '%s' -> '%s'  %s\n",
               n, (int)strlen(text), text, out, ok ? "PASS" : "FAIL");
    }

    /* Merges have to be doing something: a sentence of words must cost far
     * fewer tokens than it has bytes. Character-at-a-time encoding passes a
     * round-trip and is still wrong, which is exactly how this hid. */
    int n = bpe_encode(t, "The capital of France is Paris.", ids, 4096);
    int merged = (n * 3 <= 31);
    if (!merged) fails++;
    printf("bpe  [merges] 31 bytes -> %d tokens  %s\n", n, merged ? "PASS" : "FAIL");

    printf("%s\n", fails ? "BPE_FAIL" : "BPE_OK");
    bpe_free(t);
    return fails ? 1 : 0;
}
#endif

/* End of generation is not always one id. Gemma 4 closes a turn with <turn|> and answers a
 * tool call with <|tool_response>, and a run that only watches <eos> prints those markers as
 * text and keeps going — which is what this harness did on its first gemma run. llama.cpp
 * carries the same list for this family; nothing is assumed for the others, where the eos id
 * from the file is the whole answer. */
int bpe_is_eog(const bpe_tokenizer *t, int id) {
    if (!t || id < 0 || id >= t->n_tokens || !t->tokens[id]) return 0;
    const char *s = t->tokens[id];
    /* Qwen3.5 closes a chat turn with <|im_end|> and a document with <|endoftext|>,
     * and its converted tokenizer carries no eos id; llama.cpp stops on both.
     * "qwen3" is what the converter writes for Qwen3's regex: the same two ends. */
    if (t->pre_qwen35 || t->pre_qwen35_ascii || t->pre_qwen3)
        return strcmp(s, "<|im_end|>") == 0 || strcmp(s, "<|endoftext|>") == 0;
    if (!t->spm_bpe) return 0;
    return strcmp(s, "<eos>") == 0 || strcmp(s, "<turn|>") == 0 ||
           strcmp(s, "<|tool_response>") == 0;
}
