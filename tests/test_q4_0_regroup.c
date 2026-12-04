/*
 * test_q4_0_regroup.c — Q4_0 regrouped to a stream must give the bits of row-major Q4_0.
 *
 * nt_q4_0_repack8 (eight rows, cores without SDOT) and nt_q4_0_repack4 (four rows, cores
 * with it) change where the weights lie, not what is computed: every row keeps its integers
 * and its float tail, block by block in ascending order. So the assertion is equality of the
 * bit pattern against the row-major matrix through the same entry point — per token, per
 * token over ragged row ranges that start and end inside a group, batched, and threaded with
 * chunk edges that fall wherever the pool puts them. A build has at most one of the layouts;
 * the other repack returns NULL, and a build with neither says so and passes.
 */
#include "notorch.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t rng = 12345;
static uint32_t rnd(void) { rng = rng * 1664525u + 1013904223u; return rng >> 8; }

static uint8_t *q4_0_matrix(int m, int k) {
    const long blocks = (long)m * (k / 32);
    uint8_t *W = malloc((size_t)blocks * 18);
    for (long b = 0; b < blocks; b++) {
        uint8_t *blk = W + b * 18;
        /* a normal f16 scale of either sign, around 2^-6 .. 2^-3 */
        uint16_t h = (uint16_t)(0x2000 + (rnd() % 0xC00)) | (uint16_t)((rnd() & 1) << 15);
        blk[0] = (uint8_t)h;
        blk[1] = (uint8_t)(h >> 8);
        for (int i = 0; i < 16; i++) blk[2 + i] = (uint8_t)rnd();
    }
    return W;
}

static float *vec(long n) {
    float *x = malloc((size_t)n * sizeof(float));
    for (long i = 0; i < n; i++) x[i] = ((float)(rnd() % 20001) - 10000.0f) / 3000.0f;
    return x;
}

static int same(const float *a, const float *b, long n) { return !memcmp(a, b, (size_t)n * sizeof(float)); }

typedef struct {
    const char *name;
    uint8_t *(*repack)(const uint8_t *, int, int);
    int dtype, group;
} layout;

static int pass, fail;
static void report(const layout *L, const char *what, int m, int k, int ok) {
    printf("  %-6s %-30s m=%-5d k=%-5d %s\n", L->name, what, m, k, ok ? "bit-identical" : "DIFFERS");
    if (ok) pass++; else fail++;
}

static void check(const layout *L, int m, int k, int n) {
    uint8_t *W = q4_0_matrix(m, k), *R = L->repack(W, m, k);
    float *x = vec((long)n * k), *ref = malloc((size_t)m * n * sizeof(float)),
          *got = malloc((size_t)m * n * sizeof(float));

    int ok = R && nt_qmatvec_i8(ref, W, 2, x, m, k) == 0 &&
             nt_qmatvec_i8(got, R, L->dtype, x, m, k) == 0 && same(ref, got, m);
    report(L, "per token", m, k, ok);

    /* ragged ranges: the edges fall inside groups of four and of eight */
    const int nb = k / 32;
    int8_t *qa = malloc((size_t)k);
    float *da = malloc((size_t)nb * sizeof(float));
    nt_quant_act_batch(x, 2, k, 1, qa, da, NULL);
    const int r0 = m > 8 ? 3 : 1, r1 = m > 8 ? m - 5 : m - 1;
    memset(ref, 0, (size_t)m * sizeof(float));
    memset(got, 0, (size_t)m * sizeof(float));
    ok = R && nt_qmatvec_i8_rows(ref, W, 2, qa, da, r0, r1, k) == 0 &&
         nt_qmatvec_i8_rows(got, R, L->dtype, qa, da, r0, r1, k) == 0 && same(ref, got, m);
    report(L, "per token, ragged row range", m, k, ok);

    ok = R && nt_qmatmul_i8(ref, W, 2, x, m, k, n) == 0 &&
         nt_qmatmul_i8(got, R, L->dtype, x, m, k, n) == 0 && same(ref, got, (long)m * n);
    report(L, n > 1 ? "batched" : "batched (n = 1)", m, k, ok);

    free(W); free(R); free(x); free(ref); free(got); free(qa); free(da);
}

int main(void) {
    const layout layouts[] = {
        { "x8", nt_q4_0_repack8, NT_DTYPE_Q4_0X8, 8 },
        { "x4", nt_q4_0_repack4, NT_DTYPE_Q4_0X4, 4 },
    };
    const int shapes[][3] = {
        { 8, 32, 3 }, { 12, 64, 2 }, { 64, 896, 5 },
        { 136, 2048, 33 },      /* more activations than one tile */
        { 4864, 896, 7 },       /* threaded: chunk edges wherever the pool puts them */
        { 896, 4864, 2 },
    };
    uint8_t probe[8 * 18] = {0};
    int layouts_here = 0;
    for (int l = 0; l < 2; l++) {
        const layout *L = &layouts[l];
        uint8_t *R = L->repack(probe, 8, 32);
        if (!R) { printf("test_q4_0_regroup: no %s kernel on this build, skipped\n", L->name); continue; }
        free(R);
        layouts_here++;
        if (L->repack(probe, L->group - 1, 32) || L->repack(probe, L->group, 31)) {
            printf("FAIL: %s repack accepted a shape it cannot regroup\n", L->name);
            return 1;
        }
        for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); s++)
            if (shapes[s][0] % L->group == 0) check(L, shapes[s][0], shapes[s][1], shapes[s][2]);
    }
    if (!layouts_here) { printf("test_q4_0_regroup: nothing to compare on this build\n"); return 0; }
    printf("\nResults: %d passed, %d failed\n", pass, fail);
    return fail ? 1 : 0;
}
