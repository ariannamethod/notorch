/* test_gguf_reader.c — what gguf_open and the path readers accept, refuse and return
 * for files at the edges of the format: names and keys at and past the inline field,
 * embedded NULs, repeated names, impossible shapes, and files cut short anywhere.
 *
 * Every fixture is built byte by byte here, not through gguf_writer, because the writer
 * refuses most of what this test needs to hand the reader. llama.cpp's own reader
 * (ggml/src/gguf.cpp) is the reference for what a GGUF may contain: tensor names under
 * GGML_MAX_NAME = 64 bytes, no NUL in a name or key, no empty key, no repeated tensor
 * name, at most four dimensions, a shape whose element count fits int64, and metadata
 * keys of any length. notorch accepts tensor names up to 127 bytes and refuses longer
 * ones; it keeps metadata keys of any length whole.
 *
 * Build: make test_gguf_reader
 */
#include "gguf.h"
#include "nt_test_tmp.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>

static int pass = 0, fail = 0;
#define CHECK(cond, msg) do { if (cond) { pass++; } else { fail++; printf("  FAIL: %s\n", msg); } } while (0)

/* ── a GGUF built by hand ─────────────────────────────────────────────────── */

typedef struct { uint8_t *b; size_t n, cap; } buf;

static void put(buf *o, const void *p, size_t n) {
    if (o->n + n > o->cap) {
        o->cap = (o->n + n) * 2 + 64;
        o->b = realloc(o->b, o->cap);
        if (!o->b) { fprintf(stderr, "out of memory\n"); exit(2); }
    }
    memcpy(o->b + o->n, p, n);
    o->n += n;
}
static void u32(buf *o, uint32_t v) { put(o, &v, 4); }
static void u64(buf *o, uint64_t v) { put(o, &v, 8); }
static void str(buf *o, const char *s, size_t n) { u64(o, n); put(o, s, n); }
static void cstr(buf *o, const char *s) { str(o, s, strlen(s)); }
static void header(buf *o, uint64_t n_tensors, uint64_t n_kv) {
    u32(o, GGUF_MAGIC); u32(o, 3); u64(o, n_tensors); u64(o, n_kv);
}
static void kv_u32(buf *o, const char *k, size_t kn, uint32_t v) { str(o, k, kn); u32(o, 4); u32(o, v); }
static void kv_str(buf *o, const char *k, const char *v, size_t vn) { cstr(o, k); u32(o, 8); str(o, v, vn); }
static void tinfo(buf *o, const char *name, size_t nn, uint32_t ndim, const uint64_t *shape,
                  uint32_t dtype, uint64_t off) {
    str(o, name, nn); u32(o, ndim);
    for (uint32_t d = 0; d < ndim; d++) u64(o, shape[d]);
    u32(o, dtype); u64(o, off);
}
static void pad32(buf *o) { static const uint8_t z[32] = {0}; put(o, z, (32 - o->n % 32) % 32); }

static char dir[NT_TMP_MAX], path[NT_TMP_MAX + 64];

static void save(const buf *o, size_t n) {
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(o->b, 1, n, f) != n || fclose(f)) { fprintf(stderr, "cannot write %s\n", path); exit(2); }
}

/* A key of `n` bytes, all 'k' except a distinguishing byte at `at`. */
static char *long_key(size_t n, size_t at, char mark) {
    char *k = malloc(n + 1);
    memset(k, 'k', n); k[n] = 0;
    if (at < n) k[at] = mark;
    return k;
}

/* ── metadata keys of any length ─────────────────────────────────────────── */

static void test_long_keys(void) {
    printf("\n── metadata keys past the inline field ──\n");
    /* Two 200-byte keys that agree on their first 150 bytes. The inline field holds 127;
     * cut there, both became the same key and the second was unreachable. */
    char *a = long_key(200, 150, 'A'), *b = long_key(200, 150, 'B');
    char *huge = long_key(600, 599, 'Z');         /* past the old 512-byte scan buffer */
    char exact[GGUF_MAX_NAME];                    /* longest key that fits inline */
    memset(exact, 'e', sizeof exact - 1); exact[sizeof exact - 1] = 0;
    buf o = {0};
    header(&o, 0, 5);
    kv_u32(&o, "general.short", 13, 7);
    kv_u32(&o, a, 200, 1);
    kv_u32(&o, b, 200, 2);
    kv_u32(&o, huge, 600, 3);
    kv_u32(&o, exact, strlen(exact), 4);
    save(&o, o.n);

    gguf_file *gf = gguf_open_metadata(path);
    CHECK(gf != NULL, "a file with 200- and 600-byte keys opens");
    if (gf) {
        const gguf_kv *ka = gguf_get_kv(gf, a), *kb = gguf_get_kv(gf, b), *kh = gguf_get_kv(gf, huge);
        CHECK(ka && ka->val.u32 == 1, "first 200-byte key returns its own value");
        CHECK(kb && kb->val.u32 == 2, "second 200-byte key, same first 150 bytes, returns its own value");
        CHECK(kh && kh->val.u32 == 3, "600-byte key returns its value");
        char prefix[GGUF_MAX_NAME]; memcpy(prefix, a, sizeof prefix - 1); prefix[sizeof prefix - 1] = 0;
        CHECK(gguf_get_kv(gf, prefix) == NULL, "the 127-byte prefix of a long key matches nothing");
        CHECK(gguf_get_kv(gf, "") == NULL, "the empty key matches nothing");
        const gguf_kv *ke = gguf_get_kv(gf, exact);
        CHECK(ke && ke->val.u32 == 4, "a 127-byte key, the longest inline, returns its value");
        const gguf_kv *ks = gguf_get_kv(gf, "general.short");
        CHECK(ks && ks->val.u32 == 7, "a short key beside long ones is unchanged");
#ifndef GGUF_READER_BEFORE
        CHECK(ka && strcmp(gguf_kv_key(gf, ka), a) == 0, "gguf_kv_key gives back the whole 200-byte key");
        CHECK(kh && strcmp(gguf_kv_key(gf, kh), huge) == 0, "gguf_kv_key gives back the whole 600-byte key");
        CHECK(ks && strcmp(gguf_kv_key(gf, ks), "general.short") == 0, "gguf_kv_key gives back an inline key");
        CHECK(gf->kv_long_key != NULL, "long keys are held beside the inline field");
#endif
        gguf_close(gf);
    }
    /* The path readers scan the file themselves. */
    uint64_t v = 0;
    CHECK(gguf_read_uint_kv(path, huge, &v) == 0 && v == 3, "gguf_read_uint_kv finds a 600-byte key");
    CHECK(gguf_read_uint_kv(path, b, &v) == 0 && v == 2, "gguf_read_uint_kv finds the second 200-byte key");

#ifndef GGUF_READER_BEFORE
    /* No long key, no side table: the ordinary file pays nothing for this. */
    buf s = {0};
    header(&s, 0, 1);
    kv_u32(&s, "general.short", 13, 7);
    save(&s, s.n);
    gf = gguf_open_metadata(path);
    CHECK(gf && gf->kv_long_key == NULL, "a file with only short keys allocates no side table");
    gguf_close(gf);
    free(s.b);
#endif
    free(o.b); free(a); free(b); free(huge);
}

static void test_bad_keys(void) {
    printf("\n── keys the format does not allow ──\n");
    buf o = {0};
    header(&o, 0, 1);
    kv_u32(&o, "general.a\0b", 11, 1);            /* would come back as "general.a" */
    save(&o, o.n);
    CHECK(gguf_open_metadata(path) == NULL, "a key with an embedded NUL is refused");
    free(o.b);

    buf e = {0};
    header(&e, 0, 1);
    kv_u32(&e, "", 0, 1);
    save(&e, e.n);
    CHECK(gguf_open_metadata(path) == NULL, "an empty key is refused");
    free(e.b);
}

/* ── string values ───────────────────────────────────────────────────────── */

static void test_string_values(void) {
    printf("\n── string values through the path readers ──\n");
    char *v700 = long_key(700, 699, '!');         /* past the old 512-byte value buffer */
    buf o = {0};
    header(&o, 0, 2);
    kv_str(&o, "general.long", v700, 700);
    kv_str(&o, "general.mid", "forty-byte value, give or take a few....", 40);
    save(&o, o.n);

    char out[1024];
    CHECK(gguf_read_str_kv(path, "general.long", out, sizeof out) == 0 && strcmp(out, v700) == 0,
          "gguf_read_str_kv returns a 700-byte value whole");
    char small[16];
    int rc = gguf_read_str_kv(path, "general.mid", small, sizeof small);
    CHECK(rc != 0, "a 40-byte value into a 16-byte buffer is refused, not cut");
    CHECK(small[0] == 0, "and the refused buffer is left empty");
    CHECK(gguf_read_str_kv(path, "general.mid", out, 41) == 0 && strlen(out) == 40,
          "a 40-byte value fits a 41-byte buffer exactly");
    CHECK(gguf_read_str_kv(path, "general.mid", out, 40) != 0, "and not a 40-byte one");

    /* gguf_open keeps strings under 256 bytes in the kv union; longer ones are present
     * with type 8 and an empty cached value, as gguf.h says. */
    gguf_file *gf = gguf_open_metadata(path);
    const gguf_kv *k = gf ? gguf_get_kv(gf, "general.long") : NULL;
    CHECK(k && k->type == 8 && k->val.str[0] == 0, "a 700-byte value is present in gguf_open, uncached");
    gguf_close(gf);
    free(o.b); free(v700);

    /* An array of strings with one element past the old 2048-byte element buffer. */
    char *tok = long_key(3000, 2999, '$');
    buf a = {0};
    header(&a, 0, 1);
    cstr(&a, "tokenizer.ggml.tokens"); u32(&a, 9); u32(&a, 8); u64(&a, 3);
    cstr(&a, "a"); str(&a, tok, 3000); cstr(&a, "c");
    save(&a, a.n);
    int n = 0;
    char **arr = gguf_read_str_array(path, "tokenizer.ggml.tokens", &n);
    CHECK(arr && n == 3, "a string array with a 3000-byte element reads all three");
    CHECK(arr && n == 3 && strcmp(arr[1], tok) == 0, "and the 3000-byte element comes back whole");
    CHECK(arr && n == 3 && strcmp(arr[2], "c") == 0, "and the element after it is still in step");
    if (arr) { for (int i = 0; i < n; i++) free(arr[i]); free(arr); }
    free(a.b); free(tok);
}

/* ── tensor directory ────────────────────────────────────────────────────── */

/* One F32 tensor of 4 elements named `name` (`nn` bytes), plus a 4-element "next". */
static size_t one_tensor(buf *o, const char *name, size_t nn) {
    uint64_t sh[1] = {4};
    header(o, 2, 1);
    kv_u32(o, "general.alignment", 17, 32);
    tinfo(o, name, nn, 1, sh, GGUF_TYPE_F32, 0);
    tinfo(o, "next", 4, 1, sh, GGUF_TYPE_F32, 32);
    pad32(o);
    size_t data = o->n;
    float x[8] = {1, 2, 3, 4, 0, 0, 0, 0}, y[4] = {5, 6, 7, 8};
    put(o, x, sizeof x); put(o, y, sizeof y);
    return data;
}

static void test_tensor_names(void) {
    printf("\n── tensor names ──\n");
    char n127[127], n128[128], n130[130];
    memset(n127, 't', sizeof n127); memset(n128, 't', sizeof n128); memset(n130, 't', sizeof n130);

    buf o = {0};
    one_tensor(&o, n127, sizeof n127);
    save(&o, o.n);
    gguf_file *gf = gguf_open(path);
    char want[128]; memcpy(want, n127, 127); want[127] = 0;
    CHECK(gf != NULL, "a 127-byte tensor name, the longest that fits, opens");
    CHECK(gf && gguf_find_tensor(gf, want) == 0, "and is found by its whole name");
    CHECK(gf && gguf_find_tensor(gf, "next") == 1, "and the tensor after it is still in step");
    gguf_close(gf);
    free(o.b);

    buf p = {0}; one_tensor(&p, n128, sizeof n128); save(&p, p.n);
    gf = gguf_open(path);
    CHECK(gf == NULL, "a 128-byte tensor name is refused");
    gguf_close(gf); free(p.b);

    buf q = {0}; one_tensor(&q, n130, sizeof n130); save(&q, q.n);
    gf = gguf_open(path);
    CHECK(gf == NULL, "a 130-byte tensor name is refused, not emptied");
    gguf_close(gf); free(q.b);

    buf r = {0}; one_tensor(&r, "blk.0\0x", 7); save(&r, r.n);
    gf = gguf_open(path);
    CHECK(gf == NULL, "a tensor name with an embedded NUL is refused");
    gguf_close(gf); free(r.b);

    buf d = {0}; one_tensor(&d, "next", 4); save(&d, d.n);
    gf = gguf_open(path);
    CHECK(gf == NULL, "two tensors with one name are refused");
    gguf_close(gf); free(d.b);

    /* The metadata-only open never reads the directory, so it is not refused there. */
    buf m = {0}; one_tensor(&m, n130, sizeof n130); save(&m, m.n);
    gf = gguf_open_metadata(path);
    CHECK(gf != NULL, "gguf_open_metadata does not read tensor names and still opens");
    gguf_close(gf); free(m.b);
}

static void test_tensor_shapes(void) {
    printf("\n── tensor shapes ──\n");
    uint64_t four[4] = {4, 1, 1, 1}, five[5] = {4, 1, 1, 1, 1};
    buf o = {0};
    header(&o, 1, 0);
    tinfo(&o, "w", 1, 4, four, GGUF_TYPE_F32, 0);
    pad32(&o);
    float x[4] = {1, 2, 3, 4}; put(&o, x, sizeof x);
    save(&o, o.n);
    gguf_file *gf = gguf_open(path);
    CHECK(gf && gf->tensors[0].n_elements == 4, "four dimensions open");
    gguf_close(gf); free(o.b);

    buf p = {0};
    header(&p, 1, 0);
    tinfo(&p, "w", 1, 5, five, GGUF_TYPE_F32, 0);
    pad32(&p); put(&p, x, sizeof x);
    save(&p, p.n);
    gf = gguf_open(path);
    CHECK(gf == NULL, "five dimensions are refused");
    gguf_close(gf); free(p.b);

    /* 2^32 * 2^32 wraps a uint64_t to 0, and 0 elements passed every size check. */
    uint64_t wrap[2] = {(uint64_t)1 << 32, (uint64_t)1 << 32};
    buf w = {0};
    header(&w, 1, 0);
    tinfo(&w, "w", 1, 2, wrap, GGUF_TYPE_F32, 0);
    pad32(&w); put(&w, x, sizeof x);
    save(&w, w.n);
    gf = gguf_open(path);
    CHECK(gf == NULL, "a shape whose element count overflows is refused");
    gguf_close(gf); free(w.b);

    uint64_t neg[1] = {(uint64_t)1 << 63};
    buf g = {0};
    header(&g, 1, 0);
    tinfo(&g, "w", 1, 1, neg, GGUF_TYPE_F32, 0);
    pad32(&g); put(&g, x, sizeof x);
    save(&g, g.n);
    gf = gguf_open(path);
    CHECK(gf == NULL, "a dimension past INT64_MAX, negative to llama.cpp, is refused");
    gguf_close(gf); free(g.b);

    /* A tensor whose bytes reach past the end of the file. */
    uint64_t sh[1] = {64};
    buf t = {0};
    header(&t, 1, 0);
    tinfo(&t, "w", 1, 1, sh, GGUF_TYPE_F32, 0);
    pad32(&t); put(&t, x, sizeof x);           /* 16 bytes of the 256 declared */
    save(&t, t.n);
    gf = gguf_open(path);
    CHECK(gf == NULL, "a tensor whose bytes run past the end of the file is refused");
    gguf_close(gf); free(t.b);
}

/* ── files cut short ─────────────────────────────────────────────────────── */

static void test_truncation(void) {
    printf("\n── a file cut at every byte ──\n");
    char *lk = long_key(300, 299, 'L');
    char *lv = long_key(300, 299, 'V');
    buf o = {0};
    uint64_t sh[2] = {4, 2};
    header(&o, 2, 3);
    kv_u32(&o, "general.n", 9, 5);
    kv_u32(&o, lk, 300, 6);
    kv_str(&o, "general.desc", lv, 300);
    tinfo(&o, "a", 1, 2, sh, GGUF_TYPE_F32, 0);
    tinfo(&o, "b", 1, 2, sh, GGUF_TYPE_F32, 32);
    pad32(&o);
    size_t data = o.n;
    float x[16] = {0}; put(&o, x, sizeof x);
    size_t whole = o.n;
    size_t kv_end = 24;
    { /* where the metadata ends: header + three key-values */
        kv_end += 8 + 9 + 4 + 4;
        kv_end += 8 + 300 + 4 + 4;
        kv_end += 8 + 12 + 4 + 8 + 300;
    }

    save(&o, whole);
    gguf_file *gf = gguf_open(path);
    CHECK(gf != NULL, "the whole file opens");
    gguf_close(gf);

    int opened_full = 0, opened_meta = 0, cuts = 0;
    for (size_t cut = 0; cut < whole; cut++) {
        save(&o, cut);
        cuts++;
        gguf_file *g = gguf_open(path);
        if (g) { opened_full++; if (opened_full <= 3) printf("  gguf_open accepted a file cut at byte %zu of %zu (data at %zu)\n", cut, whole, data); }
        gguf_close(g);
        if (cut < kv_end) {
            g = gguf_open_metadata(path);
            if (g) { opened_meta++; if (opened_meta <= 3) printf("  gguf_open_metadata accepted a file cut at byte %zu inside the metadata (ends at %zu)\n", cut, kv_end); }
            gguf_close(g);
        }
    }
    char msg[128];
    snprintf(msg, sizeof msg, "gguf_open refuses the file cut at each of its %d shorter lengths", cuts);
    CHECK(opened_full == 0, msg);
    CHECK(opened_meta == 0, "gguf_open_metadata refuses every cut inside the metadata");
    save(&o, kv_end);
    gf = gguf_open_metadata(path);
    CHECK(gf != NULL, "gguf_open_metadata opens a file cut exactly where the metadata ends");
    gguf_close(gf);

    /* The same sweep over tensors of a dtype this library cannot size. The bounds check above
     * cannot vouch for them, so a directory cut short is caught by the field reads alone. */
    {
        buf u = {0};
        uint64_t shu[2] = {4, 2};
        header(&u, 2, 0);
        tinfo(&u, "a", 1, 2, shu, 99, 0);
        tinfo(&u, "b", 1, 2, shu, 99, 32);
        pad32(&u);
        size_t dir_end = u.n;
        put(&u, x, sizeof x);
        save(&u, u.n);
        gguf_file *g = gguf_open(path);
        CHECK(g != NULL, "a file of tensors of an unsized dtype opens whole");
        gguf_close(g);
        int opened = 0;
        for (size_t cut = 24; cut < dir_end; cut++) {
            save(&u, cut);
            g = gguf_open(path);
            if (g) opened++;
            gguf_close(g);
        }
        CHECK(opened == 0, "and is refused cut anywhere inside its tensor directory");
        free(u.b);
    }

    /* A string that claims a terabyte at the end of the file. */
    buf h = {0};
    header(&h, 0, 1);
    cstr(&h, "general.desc"); u32(&h, 8); u64(&h, (uint64_t)1 << 40);
    put(&h, "only this", 9);
    save(&h, h.n);
    CHECK(gguf_open_metadata(path) == NULL, "a string claiming 2^40 bytes in a short file is refused");
    char out[64];
    CHECK(gguf_read_str_kv(path, "general.desc", out, sizeof out) != 0, "and gguf_read_str_kv does not report it found");
    free(h.b);

    /* An array of 2^60 one-byte elements in a file of a few dozen bytes. Skipping it used to
     * be one fseek per element, each succeeding past the end of the file. */
    buf big = {0};
    header(&big, 0, 2);
    cstr(&big, "general.huge"); u32(&big, 9); u32(&big, 0); u64(&big, (uint64_t)1 << 60);
    kv_u32(&big, "general.after", 13, 9);
    save(&big, big.n);
    CHECK(gguf_open_metadata(path) == NULL, "an array claiming 2^60 bytes in a short file is refused");
    uint64_t v = 0;
    CHECK(gguf_read_uint_kv(path, "general.after", &v) != 0, "and a path reader does not walk past it");
    free(big.b);

    /* An array of arrays: llama.cpp refuses the element type; skipping it used to recurse. */
    buf nest = {0};
    header(&nest, 0, 1);
    cstr(&nest, "general.nested"); u32(&nest, 9); u32(&nest, 9); u64(&nest, 1);
    u32(&nest, 4); u64(&nest, 1); u32(&nest, 7);
    save(&nest, nest.n);
    CHECK(gguf_open_metadata(path) == NULL, "an array of arrays is refused");
    free(nest.b);
    free(o.b); free(lk); free(lv);
}

/* Every refusal prints its reason, and this test makes several thousand on purpose (one
 * per cut length). Those go to /dev/null; NT_GGUF_READER_VERBOSE=1 keeps them. */
static void quiet(void) {
    const char *v = getenv("NT_GGUF_READER_VERBOSE");
    if (v && *v == '1') return;
    int fd = open("/dev/null", O_WRONLY);
    if (fd >= 0) { dup2(fd, 2); close(fd); }
}

int main(void) {
    quiet();
    nt_test_tmp(dir, sizeof dir, "nt_gguf_reader_XXXXXX");
    if (!mkdtemp(dir)) { perror("mkdtemp"); return 2; }
    nt_test_fmt(path, sizeof path, "%s/f.gguf", dir);
    printf("GGUF reader at the edges of the format\n");
    test_long_keys();
    test_bad_keys();
    test_string_values();
    test_tensor_names();
    test_tensor_shapes();
    test_truncation();
    remove(path);
    remove(dir);
    printf("\n%d passed, %d failed\n", pass, fail);
    printf(fail ? "GGUF_READER_FAIL\n" : "GGUF_READER_OK\n");
    return fail ? 1 : 0;
}
