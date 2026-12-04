/* arch_llama.c — the llama, qwen2 and qwen3 family.
 *
 * SmolLM2, nanollama, Qwen2.5, Qwen3, LLaMA, Mistral, and the distills of any of
 * them: any GGUF whose blocks are attn_norm / attn_{q,k,v,output} / ffn_norm /
 * ffn_{gate,up,down}. GQA, bias and tied embeddings are read off the file rather
 * than configured.
 *
 * Qwen3 lives here rather than in a file of its own because it is this shape plus
 * two tensors. It drops the qkv bias Qwen2 carries — already optional here, so it
 * costs nothing — and adds an RMS norm over each head of q and of k before the
 * rotation. Two optional weights and two lines in the rotation loop is not a
 * family; a separate file would be 280 lines copied to hold them. arch.h asks
 * whether a family can be added without editing runtime.c, and the question
 * before that is whether it is a family at all.
 *
 * What is not here: qwen3moe, which routes its feed-forward to experts and
 * belongs beside olmoe rather than beside this.
 *
 * Moved from examples/infer_llama.c with the arithmetic untouched. That file
 * stays put as the reference this is measured against.
 *
 * Prints go to stderr: stdout belongs to the model. */
#include "harness/arch_models.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>


static void llama_free(void *model);

static void *llama_load(gguf_file *gf, nt_dims *dims) {
    int nl = gf->n_layers;
    llama_model *m = (llama_model*)calloc(1, sizeof(llama_model) + nl * sizeof(m->layers[0]));
    if (!m) return NULL;

    m->n_layers = nl;
    m->n_heads = gf->n_heads;
    m->n_kv_heads = gf->n_kv_heads;
    m->embed = gf->embed_dim;
    m->ffn = gf->ffn_dim;
    m->rope_base = gf->rope_freq_base;
    m->rms_eps = gf->rms_eps;
    /* Which lanes the rotation pairs is a property of the converter, not of the
     * file, so it is a list and the list is named rather than inferred. llama
     * and mistral come out of llama.cpp's converter with the weights permuted
     * for adjacent-lane rotation; qwen2 and qwen3 rotate halves. Writing this as
     * "anything that is not llama is neox" made the answer for a new name a
     * coin-flip, and mistral3 is the name that would have lost it. */
    m->rope_neox = !(strcmp(gf->arch, "llama") == 0 || strcmp(gf->arch, "mistral3") == 0);

    int ti = gguf_find_tensor(gf, "blk.0.attn_q.weight");
    if (ti >= 0) {
        m->q_dim = (int)gf->tensors[ti].shape[1];
        m->head_dim = m->q_dim / m->n_heads;
    } else {
        m->head_dim = m->embed / m->n_heads;
        m->q_dim = m->n_heads * m->head_dim;
    }
    m->kv_dim = m->head_dim * m->n_kv_heads;

    ti = gguf_find_tensor(gf, "token_embd.weight");
    if (ti >= 0) m->vocab = (int)gf->tensors[ti].shape[1];
    else if (gf->vocab_size > 0) m->vocab = gf->vocab_size;
    else m->vocab = 32000;

    fprintf(stderr, "llama: E=%d H=%d KV=%d FFN=%d V=%d L=%d HD=%d Q=%d\n",
            m->embed, m->n_heads, m->n_kv_heads, m->ffn, m->vocab, nl,
            m->head_dim, m->q_dim);

    m->gf = gf;
    m->emb_ti = gguf_find_tensor(gf, "token_embd.weight");
    wt_load(&m->tok_emb, gf, "token_embd.weight");
    ti = gguf_find_tensor(gf, "output_norm.weight");
    if (ti >= 0) m->out_norm = gguf_dequant(gf, ti);   /* [embed], f32 either way */
    m->has_output_weight = wt_load(&m->out_weight, gf, "output.weight");

    int missing = 0;
    for (int l = 0; l < nl; l++) {
        char name[128];
        /* 1-D: norms and biases are a few thousand floats and are read
         * elementwise, so they are expanded. 2-D: everything the matvec
         * touches stays packed. */
        #define L(field, fmt) do { \
            snprintf(name, sizeof(name), fmt, l); \
            ti = gguf_find_tensor(gf, name); \
            if (ti >= 0) m->layers[l].field = gguf_dequant(gf, ti); \
        } while(0)
        /* wt_load's answer was thrown away here until 2026-09-12, and a file
         * missing one attention matrix loaded, ran, and answered — with a
         * different sentence on a scalar build and a BLAS abort on Accelerate,
         * from the same file. A weight this forward will dereference is not
         * optional, so the loop stops at the first one that is not there and
         * names it. The 1-D reads above stay optional: biases genuinely are. */
        #define W(field, fmt) do { \
            snprintf(name, sizeof(name), fmt, l); \
            if (!wt_load(&m->layers[l].field, gf, name)) { \
                fprintf(stderr, "llama: required tensor '%s' missing or unreadable\n", name); \
                missing = 1; \
            } \
        } while(0)
        L(attn_norm, "blk.%d.attn_norm.weight");
        W(wq, "blk.%d.attn_q.weight");
        W(wk, "blk.%d.attn_k.weight");
        W(wv, "blk.%d.attn_v.weight");
        W(wo, "blk.%d.attn_output.weight");
        L(q_bias, "blk.%d.attn_q.bias");
        L(k_bias, "blk.%d.attn_k.bias");
        L(v_bias, "blk.%d.attn_v.bias");
        L(q_norm, "blk.%d.attn_q_norm.weight");
        L(k_norm, "blk.%d.attn_k_norm.weight");
        L(ffn_norm, "blk.%d.ffn_norm.weight");
        W(wgate, "blk.%d.ffn_gate.weight");
        W(wup, "blk.%d.ffn_up.weight");
        W(wdown, "blk.%d.ffn_down.weight");
        snprintf(name, sizeof(name), "blk.%d.ffn_down.bias", l);
        ti = gguf_find_tensor(gf, name);
        if (ti >= 0) {
            if (gf->tensors[ti].ndim != 1 ||
                gf->tensors[ti].shape[0] != (uint64_t)m->embed ||
                !(m->layers[l].ffn_down_bias = gguf_dequant(gf, ti))) {
                fprintf(stderr, "llama: invalid FFN down bias '%s'\n", name);
                missing = 1;
            }
        }
        #undef L
        #undef W
    }

    if (!(m->tok_emb.q || m->tok_emb.f32) || !m->out_norm) {
        fprintf(stderr, "llama: missing critical weights\n");
        missing = 1;
    }
    /* llama_free and not free: every tensor already expanded belongs to this
     * model, and dropping the struct alone left them behind — on a 24B that is
     * the difference between a refused load and a refused load that took the
     * machine down with it. */
    if (missing) { llama_free(m); return NULL; }
    /* Every 2-D weight here is read through qmv / qmm alone — the embedding rows come from
     * the file through gguf_dequant_row — so each may be regrouped where the build has the
     * kernel. Nothing changes in the results; the head and the matmuls get cheaper. The
     * embedding table is regrouped only when it is also the head: with a separate
     * output.weight nothing reads it through qmv, and its copy would be memory for nothing. */
    int regrouped = wt_regroup(m->has_output_weight ? &m->out_weight : &m->tok_emb);
    for (int l = 0; l < nl; l++)
        regrouped += wt_regroup(&m->layers[l].wq) + wt_regroup(&m->layers[l].wk) +
                     wt_regroup(&m->layers[l].wv) + wt_regroup(&m->layers[l].wo) +
                     wt_regroup(&m->layers[l].wgate) + wt_regroup(&m->layers[l].wup) +
                     wt_regroup(&m->layers[l].wdown);
    if (m->layers[0].q_bias) fprintf(stderr, "  (has attention bias — qwen-style)\n");
    if (!m->has_output_weight) fprintf(stderr, "  (tied embeddings)\n");
    fprintf(stderr, "  rope: %s | weights: packed%s", m->rope_neox ? "neox" : "norm",
            m->tok_emb.use_i8 ? " (int8 dot)" : "");
    if (regrouped) fprintf(stderr, ", %d Q4_0 regrouped eight rows to a stream", regrouped);
    fprintf(stderr, "\n");

    dims->n_layers = m->n_layers;
    dims->kv_dim = m->kv_dim;
    dims->vocab = m->vocab;
    return m;
}

/* Only the expanded copies are ours; a packed pointer belongs to the gguf_file. */
static void llama_free(void *model) {
    llama_model *m = (llama_model*)model;
    if (!m) return;
    free(m->tok_emb.f32); free(m->out_norm); free(m->out_weight.f32);
    free(m->tok_emb.own); free(m->out_weight.own);
    for (int l = 0; l < m->n_layers; l++) {
        free(m->layers[l].wq.own); free(m->layers[l].wk.own);
        free(m->layers[l].wv.own); free(m->layers[l].wo.own);
        free(m->layers[l].wgate.own); free(m->layers[l].wup.own); free(m->layers[l].wdown.own);
        free(m->layers[l].attn_norm);
        free(m->layers[l].wq.f32); free(m->layers[l].wk.f32);
        free(m->layers[l].wv.f32); free(m->layers[l].wo.f32);
        free(m->layers[l].q_bias); free(m->layers[l].k_bias); free(m->layers[l].v_bias);
        free(m->layers[l].q_norm); free(m->layers[l].k_norm);
        free(m->layers[l].ffn_norm);
        free(m->layers[l].ffn_down_bias);
        free(m->layers[l].wgate.f32); free(m->layers[l].wup.f32); free(m->layers[l].wdown.f32);
    }
    free(m);
}


/* One head of causal GQA attention, for every row of the chunk. Split out so that a fan-out
 * can hand a worker a range of heads: everything it touches is either read-only or indexed
 * by the head. */
/* Row j of a forward is at position pos[j] of the cache kvs[j]. Prefill hands every row
 * the same cache and consecutive positions; a multi-sequence decode hands each row its own
 * sequence. The layer's slice of a cache starts at layer * max_seq * kv_dim of that cache. */
typedef struct {
    const float *q_all;
    float *attn_out;
    kv_cache *const *kvs;
    const int *pos;
    float *scores;                 /* one row per head, stride wide */
    int n, layer, stride, H, HD, KVD, Q_DIM, gqa;
    float scale;
} attn_ctx;

typedef struct {
    float *q_all, *k_new, *v_new;
    const float *q_norm, *k_norm;
    kv_cache *const *kvs;
    const int *pos;
    int layer, H, KV, HD, KVD, Q_DIM, neox;
    float rope_base, eps;
} rope_ctx;

/* One token per item. Token j writes its own slice of q_all and k_new and its own
 * slot in the cache, so nothing here is shared. It was 147 ms of a 2540 ms prefill
 * on one core while the matmuls beside it used six — the same shape of waste the
 * attention loop had, and the same fix. */
static void rope_tokens(void *vctx, int j0, int j1) {
    const rope_ctx *r = (const rope_ctx *)vctx;
    for (int j = j0; j < j1; j++) {
        int pos = r->pos[j];
        kv_cache *kv = r->kvs[j];
        long base = (long)r->layer * kv->max_seq * r->KVD;
        float *qj = r->q_all + (long)j * r->Q_DIM, *kj = r->k_new + (long)j * r->KVD;
        for (int h = 0; h < r->H; h++) {
            if (r->q_norm) rmsnorm(qj + h*r->HD, qj + h*r->HD, r->q_norm, r->HD, r->eps);
            rope(qj + h*r->HD, pos, r->HD, r->rope_base, r->neox);
        }
        for (int h = 0; h < r->KV; h++) {
            if (r->k_norm) rmsnorm(kj + h*r->HD, kj + h*r->HD, r->k_norm, r->HD, r->eps);
            rope(kj + h*r->HD, pos, r->HD, r->rope_base, r->neox);
        }
        memcpy(kv->k + base + (long)pos * r->KVD, kj, r->KVD * sizeof(float));
        memcpy(kv->v + base + (long)pos * r->KVD,
               r->v_new + (long)j * r->KVD, r->KVD * sizeof(float));
    }
}

typedef struct { float *gate; const float *up; int ffn; } silu_ctx;

/* Per token, not per element: nt_par_for hands out one item at a time, so the item
 * has to be worth an atomic. A token's row is FFN wide and carries FFN expf calls. */
static void silu_tokens(void *vctx, int j0, int j1) {
    const silu_ctx *c = (const silu_ctx *)vctx;
    for (long i = (long)j0 * c->ffn; i < (long)j1 * c->ffn; i++) {
        float g = c->gate[i];
        c->gate[i] = (g / (1.0f + expf(-g))) * c->up[i];
    }
}

/* The same by element, for nt_par_pool: [i0, i1) indexes the whole [n, FFN] block. */
static void silu_elems(void *vctx, int i0, int i1) {
    const silu_ctx *c = (const silu_ctx *)vctx;
    for (long i = i0; i < i1; i++) {
        float g = c->gate[i];
        c->gate[i] = (g / (1.0f + expf(-g))) * c->up[i];
    }
}

static void attn_heads(void *vctx, int h0, int h1) {
    const attn_ctx *a = (const attn_ctx *)vctx;
    for (int h = h0; h < h1; h++) {
        int kv_h = h / a->gqa;
        float *scores = a->scores + (long)h * a->stride;
        for (int j = 0; j < a->n; j++) {
            int pos = a->pos[j];
            const kv_cache *kv = a->kvs[j];
            long base = (long)a->layer * kv->max_seq * a->KVD;
            const float *q = a->q_all + (long)j * a->Q_DIM + h * a->HD;
            for (int t = 0; t <= pos; t++) {
                const float *kt = kv->k + base + (long)t * a->KVD + kv_h * a->HD;
                scores[t] = dot_f32(q, kt, a->HD) * a->scale;
            }
            softmax(scores, pos + 1);
            float *out_h = a->attn_out + (long)j * a->Q_DIM + h * a->HD;
            for (int t = 0; t <= pos; t++) {
                const float *vt = kv->v + base + (long)t * a->KVD + kv_h * a->HD;
                axpy_f32(out_h, scores[t], vt, a->HD);
            }
        }
    }
}

/* One forward for a group of consecutive positions. Decode calls it with n = 1
 * and gets exactly the old arithmetic; prefill calls it with a chunk of the
 * prompt and the weight traffic drops by the chunk width, which is the whole
 * difference between a prompt that costs the same as generating it and one
 * that does not. Attention still runs per row — it reads the KV cache rather
 * than the weights, so batching it buys little and costs a mask. */
/* The forward itself, over rows that each name their cache and position. Prefill and a
 * single decode are one cache and consecutive positions; a multi-sequence decode is one
 * row per sequence. `head_rows` is how many trailing rows get logits (1 for a prefill,
 * n for a multi-sequence decode), written [head_rows, vocab]. With `users` NULL the
 * callback sees the whole block once per layer, as it always has; with `users` it is
 * called per row with that row's user pointer, n = 1 and its own position. Callers have
 * validated every row. `rows`, when not NULL, puts rows[j] in place of the embedding of
 * tokens[j] wherever it is not NULL; `hidden` receives the final-norm output of the last
 * row. Both are nt_arch.forward_embd's. */
static int llama_rows(llama_model *m, int n, const int *tokens, kv_cache *const *kvs,
                      const int *pos, float *logits, int head_rows,
                      nt_residual_fn post_attention, nt_residual_fn callback,
                      void *user, void *const *users, const float *const *rows, float *hidden) {
    int rc = NT_OK;
    int E = m->embed, H = m->n_heads, KV = m->n_kv_heads;
    int HD = m->head_dim, KVD = m->kv_dim, FFN = m->ffn, Q_DIM = m->q_dim;
    float eps = m->rms_eps;
    int gqa = H / KV;

    /* Rows of the embedding table, decoded where they lie. For a 1.5B Qwen
     * that table is the largest tensor in the file and expanding it would cost
     * 933 MB to read 1536 floats per token. */
    double pft = pf_mark();
    float *x = (float*)calloc((size_t)n * E, sizeof(float));
    if (!x) return NT_E_MEMORY;
    for (int j = 0; j < n; j++) {
        float *xj = x + (long)j * E;
        if (rows && rows[j]) memcpy(xj, rows[j], E * sizeof(float));
        else if (m->tok_emb.f32) memcpy(xj, m->tok_emb.f32 + (long)tokens[j] * E, E * sizeof(float));
        else if (gguf_dequant_row(m->gf, m->emb_ti, (uint64_t)tokens[j], xj) != 0)
            memset(xj, 0, E * sizeof(float));
    }
    pf_add(PF_EMBED, pft);

    float *xn = (float*)calloc((size_t)n * E, sizeof(float));
    float *q_all = (float*)calloc((size_t)n * Q_DIM, sizeof(float));
    float *k_new = (float*)calloc((size_t)n * KVD, sizeof(float));
    float *v_new = (float*)calloc((size_t)n * KVD, sizeof(float));
    float *attn_out = (float*)calloc((size_t)n * Q_DIM, sizeof(float));
    float *ffn_gate = (float*)calloc((size_t)n * FFN, sizeof(float));
    float *ffn_up = (float*)calloc((size_t)n * FFN, sizeof(float));
    float *ffn_out = (float*)calloc((size_t)n * E, sizeof(float));
    /* One scores row for the whole forward. It used to be a calloc and a free per
     * (position, head): at 53 positions, 32 heads and 36 layers that is 61 thousand
     * allocations in one prefill, for a buffer whose largest size is known before the
     * first one. Nothing about the arithmetic changes. */
    int stride = 0, last = 0;
    for (int j = 0; j < n; j++) {
        if (kvs[j]->max_seq > stride) stride = kvs[j]->max_seq;
        if (pos[j] > last) last = pos[j];
    }
    float *scratch_scores = (float*)calloc((size_t)stride * (size_t)H, sizeof(float));
    if (!xn || !q_all || !k_new || !v_new || !attn_out || !ffn_gate || !ffn_up || !ffn_out ||
        !scratch_scores) {
        free(x); free(xn); free(q_all); free(k_new); free(v_new);
        free(attn_out); free(ffn_gate); free(ffn_up); free(ffn_out); free(scratch_scores);
        return NT_E_MEMORY;
    }

    for (int l = 0; l < m->n_layers; l++) {
        pft = pf_mark();
        for (int j = 0; j < n; j++)
            rmsnorm(xn + (long)j * E, x + (long)j * E, m->layers[l].attn_norm, E, eps);
        pf_add(PF_NORM, pft);

        pft = pf_mark();
        qmm(q_all, &m->layers[l].wq, xn, n);
        qmm(k_new, &m->layers[l].wk, xn, n);
        qmm(v_new, &m->layers[l].wv, xn, n);
        for (int j = 0; j < n; j++) {
            add_bias(q_all + (long)j * Q_DIM, m->layers[l].q_bias, Q_DIM);
            add_bias(k_new + (long)j * KVD, m->layers[l].k_bias, KVD);
            add_bias(v_new + (long)j * KVD, m->layers[l].v_bias, KVD);
        }
        pf_add(PF_QKV, pft);

        pft = pf_mark();
        {
            /* Qwen3 normalises each head of q and k before rotating it, with the
             * model's own epsilon. Before, not after: the rotation mixes lanes
             * within a head, so a norm taken afterwards is a different function.
             * Absent weights mean an older file and the loop is the old loop. */
            rope_ctx rc = { q_all, k_new, v_new,
                            m->layers[l].q_norm, m->layers[l].k_norm, kvs, pos,
                            l, H, KV, HD, KVD, Q_DIM, m->rope_neox,
                            m->rope_base, eps };
            if ((long)n * (H + KV) * HD >= 65536) nt_par_for(rope_tokens, &rc, n, 2);
            else                                  rope_tokens(&rc, 0, n);
        }
        pf_add(PF_ROPE, pft);

        /* GQA attention, causal: row j sees 0..pos0+j, all already in cache.
         *
         * Fanned out over heads, which is the only thing that changed and changes no
         * arithmetic: a head reads the whole cache and writes its own slice of attn_out, so
         * no two of them touch the same float. It was running on one core while every
         * matmul in the same layer ran on six — 353 ms of a 2402 ms prefill, at 1.17 GMAC/s
         * where one core can do about fourteen.
         *
         * Each worker needs its own scores row, so the scratch is one row per head. */
        pft = pf_mark();
        {
            attn_ctx ac = { q_all, attn_out, kvs, pos, scratch_scores,
                            n, l, stride, H, HD, KVD, Q_DIM, gqa,
                            1.0f / sqrtf((float)HD) };
            memset(attn_out, 0, (size_t)n * Q_DIM * sizeof(float));
            /* Threading decode was a regression: at one row per head the work is a single
             * dot over the cache, and waking five threads 36 times per token cost more than
             * it saved — 8.8 t/s down to 6.9. The gate is the work, not the head count;
             * for a block of consecutive positions n * (last + 1) is the old n * (pos0 + n). */
            long work = (long)n * (long)(last + 1) * (long)HD;
            if (work >= 65536) nt_par_for(attn_heads, &ac, H, 2);
            /* That cost was creating the threads. notorch's matvec workers are already
             * awake between the matvecs, and on the UNO Q one token's heads on one core
             * took 6.2 ms of a 75 ms token at a 47-token prompt. */
            else               nt_par_pool(attn_heads, &ac, H);
        }
        pf_add(PF_ATTN, pft);

        pft = pf_mark();
        qmm(ffn_out, &m->layers[l].wo, attn_out, n);
        pf_add(PF_PROJ, pft);
        pft = pf_mark();
        for (long i = 0; i < (long)n * E; i++) x[i] += ffn_out[i];
        pf_add(PF_RESID, pft);

        if (post_attention) {
            rc = post_attention(user, l, pos[0], n, E, x);
            if (rc != NT_OK) goto done;
        }

        pft = pf_mark();
        for (int j = 0; j < n; j++)
            rmsnorm(xn + (long)j * E, x + (long)j * E, m->layers[l].ffn_norm, E, eps);
        pf_add(PF_NORM, pft);
        pft = pf_mark();
        qmm(ffn_gate, &m->layers[l].wgate, xn, n);
        qmm(ffn_up, &m->layers[l].wup, xn, n);
        pf_add(PF_FFN, pft);
        pft = pf_mark();
        {
            silu_ctx sc = { ffn_gate, ffn_up, FFN };
            if ((long)n * FFN >= 65536) nt_par_for(silu_tokens, &sc, n, 2);
            /* One token's row alone is FFN expf calls — 4.7 ms a token on the UNO Q's A53s
             * for Qwen2.5-0.5B, run on one core. The persistent workers take it by element. */
            else                        nt_par_pool(silu_elems, &sc, n * FFN);
        }
        pf_add(PF_SILU, pft);
        pft = pf_mark();
        qmm(ffn_out, &m->layers[l].wdown, ffn_gate, n);
        pf_add(PF_FFN, pft);
        pft = pf_mark();
        for (long i = 0; i < (long)n * E; i++) x[i] += ffn_out[i];
        /* Keep the addition order of an equivalent residual callback, so an
         * exported additive direction reproduces the live intervention. */
        if (m->layers[l].ffn_down_bias)
            for (int j = 0; j < n; j++)
                add_bias(x + (long)j * E, m->layers[l].ffn_down_bias, E);
        pf_add(PF_RESID, pft);
        if (callback && !users) {
            rc = callback(user, l, pos[0], n, E, x);
            if (rc != NT_OK) goto done;
        }
        if (callback && users)
            for (int j = 0; j < n; j++) {
                rc = callback(users[j], l, pos[j], 1, E, x + (long)j * E);
                if (rc != NT_OK) goto done;
            }
    }

    /* The head is the single largest matvec in the model — 151936 rows against
     * 896 for a 0.5B Qwen — so running it at every prompt position spends a
     * tenth of the prefill on distributions nobody reads. A multi-sequence decode
     * reads it once for all its rows; qmm gives each row the qmv result bit for bit. */
    if (logits || hidden) {
        pft = pf_mark();
        int first = n - head_rows;
        for (int j = 0; j < head_rows; j++)
            rmsnorm(xn + (long)j * E, x + (long)(first + j) * E, m->out_norm, E, eps);
        if (hidden) memcpy(hidden, xn + (long)(head_rows - 1) * E, E * sizeof(float));
        const wt *lm_head = m->has_output_weight ? &m->out_weight : &m->tok_emb;
        if (logits && head_rows == 1) qmv(logits, lm_head, xn);
        else if (logits)              qmm(logits, lm_head, xn, head_rows);
        pf_add(PF_HEAD, pft);
    }

done:
    free(x); free(xn); free(q_all); free(k_new); free(v_new);
    free(attn_out); free(ffn_gate); free(ffn_up); free(ffn_out); free(scratch_scores);
    return rc;
}

int nt_llama_forward_hooks(void *model, kv_cache *kv, const int *tokens, int n,
                           int pos0, float *logits, nt_residual_fn post_attention,
                           nt_residual_fn post_block, void *user) {
    if (!model) return NT_E_ARG;
    llama_model *m = (llama_model*)model;
    int rc = nt_check_call(kv, tokens, n, pos0, m->vocab, m->n_layers, m->kv_dim);
    if (rc != NT_OK) return rc;
    int *pos = (int*)malloc((size_t)n * sizeof(int));
    kv_cache **kvs = (kv_cache**)malloc((size_t)n * sizeof(kv_cache*));
    if (!pos || !kvs) { free(pos); free(kvs); return NT_E_MEMORY; }
    for (int j = 0; j < n; j++) { pos[j] = pos0 + j; kvs[j] = kv; }
    rc = llama_rows(m, n, tokens, kvs, pos, logits, 1, post_attention, post_block, user, NULL, NULL, NULL);
    free(pos); free(kvs);
    return rc;
}

/* Media rows in place of token embeddings, for a vision tower's output (harness/
 * smolvlm_vision.h). A NULL rows array is forward exactly. */
static int llama_forward_embd(void *model, kv_cache *kv, const int *tokens,
                              const float *const *rows, int n, int pos0,
                              float *logits, float *hidden) {
    if (!model) return NT_E_ARG;
    llama_model *m = (llama_model*)model;
    int rc = nt_check_call(kv, tokens, n, pos0, m->vocab, m->n_layers, m->kv_dim);
    if (rc != NT_OK) return rc;
    for (int j = 0; rows && j < n; j++)
        for (int e = 0; rows[j] && e < m->embed; e++)
            if (!isfinite(rows[j][e])) return NT_E_ARG;
    int *pos = (int*)malloc((size_t)n * sizeof(int));
    kv_cache **kvs = (kv_cache**)malloc((size_t)n * sizeof(kv_cache*));
    if (!pos || !kvs) { free(pos); free(kvs); return NT_E_MEMORY; }
    for (int j = 0; j < n; j++) { pos[j] = pos0 + j; kvs[j] = kv; }
    rc = llama_rows(m, n, tokens, kvs, pos, logits, 1, NULL, NULL, NULL, NULL, rows, hidden);
    free(pos); free(kvs);
    return rc;
}

static int llama_forward_residual(void *model, kv_cache *kv, const int *tokens, int n,
                                  int pos0, float *logits,
                                  nt_residual_fn callback, void *user) {
    return nt_llama_forward_hooks(model, kv, tokens, n, pos0, logits, NULL, callback, user);
}

static int llama_forward(void *model, kv_cache *kv, const int *tokens, int n,
                         int pos0, float *logits) {
    return llama_forward_residual(model, kv, tokens, n, pos0, logits, NULL, NULL);
}

/* One decode step for n independent sequences. Row j is tokens[j] at position pos[j] of
 * the sequence whose cache is kvs[j]; the caches must be distinct. Every row runs the
 * arithmetic of forward_residual(model, kvs[j], &tokens[j], 1, pos[j], ...), while each
 * weight matrix is read once for all rows. */
static int llama_forward_multi(void *model, kv_cache *const *kvs, const int *tokens,
                               const int *pos, int n, float *logits,
                               nt_residual_fn callback, void *const *users) {
    llama_model *m = (llama_model*)model;
    if (!m || !kvs || !tokens || !pos || n < 1 || (callback && !users)) return NT_E_ARG;
    for (int j = 0; j < n; j++) {
        if (!kvs[j]) return NT_E_ARG;
        for (int i = 0; i < j; i++) if (kvs[i] == kvs[j]) return NT_E_ARG;
        int rc = nt_check_call(kvs[j], &tokens[j], 1, pos[j], m->vocab, m->n_layers, m->kv_dim);
        if (rc != NT_OK) return rc;
    }
    return llama_rows(m, n, tokens, kvs, pos, logits, n, NULL, callback, NULL, users, NULL, NULL);
}

static const gguf_file *llama_describe(const void *model, nt_dims *dims) {
    const llama_model *m = model;
    *dims = (nt_dims){m->n_layers, m->kv_dim, m->vocab};
    return m->gf;
}

static const float *llama_doe_norm(const void *model, int index) {
    const llama_model *m = model;
    char name[64];
    const float *norm;
    if (index < 0 || index > 2*m->n_layers) return NULL;
    if (index == 2*m->n_layers) {
        strcpy(name, "output_norm.weight");
        norm = m->out_norm;
    } else {
        int l = index/2;
        snprintf(name, sizeof(name), index%2 ? "blk.%d.ffn_norm.weight" : "blk.%d.attn_norm.weight", l);
        norm = index%2 ? m->layers[l].ffn_norm : m->layers[l].attn_norm;
    }
    int ti = gguf_find_tensor(m->gf, name);
    return ti >= 0 && m->gf->tensors[ti].ndim == 1 &&
           m->gf->tensors[ti].shape[0] == (unsigned)m->embed ? norm : NULL;
}

static const nt_doe_decoder llama_doe = {nt_llama_forward_hooks, llama_describe, llama_doe_norm, 2, 0, NULL};

static const char *const llama_names[] = { "llama", "mistral3", "qwen2", "qwen3", NULL };

const nt_arch nt_arch_llama = {
    .names = llama_names,
    .load = llama_load,
    .free = llama_free,
    .forward = llama_forward,
    .forward_residual = llama_forward_residual,
    .forward_multi = llama_forward_multi,
    .doe = &llama_doe,
    .forward_embd = llama_forward_embd,
};
