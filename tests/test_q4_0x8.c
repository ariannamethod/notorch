/*
 * test_q4_0x8.c — Q4_0 regrouped eight rows to a stream must give the bits of row-major Q4_0.
 *
 * nt_q4_0_repack8 changes where the weights lie, not what is computed: every row keeps its
 * integers and its float tail, block by block in ascending order. So the assertion is
 * equality of the bit pattern against the row-major matrix through the same entry point —
 * per token, per token over ragged row ranges that start and end inside a group of eight,
 * batched, and threaded with chunk edges that fall wherever the pool puts them. A build
 * without the regrouped kernel gets NULL from the repack and the test says so and passes.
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

static int pass, fail;
static void report(const char *what, int m, int k, int ok) {
    printf("  %-34s m=%-5d k=%-5d %s\n", what, m, k, ok ? "bit-identical" : "DIFFERS");
    if (ok) pass++; else fail++;
}

static void check(int m, int k, int n) {
    uint8_t *W = q4_0_matrix(m, k), *R = nt_q4_0_repack8(W, m, k);
    float *x = vec((long)n * k), *ref = malloc((size_t)m * n * sizeof(float)),
          *got = malloc((size_t)m * n * sizeof(float));

    int ok = nt_qmatvec_i8(ref, W, 2, x, m, k) == 0 &&
             nt_qmatvec_i8(got, R, NT_DTYPE_Q4_0X8, x, m, k) == 0 && same(ref, got, m);
    report("per token", m, k, ok);

    /* ragged ranges: the edges fall inside groups of eight */
    const int nb = k / 32;
    int8_t *qa = malloc((size_t)k);
    float *da = malloc((size_t)nb * sizeof(float));
    nt_quant_act_batch(x, 2, k, 1, qa, da, NULL);
    const int r0 = m > 8 ? 3 : 1, r1 = m > 8 ? m - 5 : m - 1;
    memset(ref, 0, (size_t)m * sizeof(float));
    memset(got, 0, (size_t)m * sizeof(float));
    ok = nt_qmatvec_i8_rows(ref, W, 2, qa, da, r0, r1, k) == 0 &&
         nt_qmatvec_i8_rows(got, R, NT_DTYPE_Q4_0X8, qa, da, r0, r1, k) == 0 && same(ref, got, m);
    report("per token, ragged row range", m, k, ok);

    ok = nt_qmatmul_i8(ref, W, 2, x, m, k, n) == 0 &&
         nt_qmatmul_i8(got, R, NT_DTYPE_Q4_0X8, x, m, k, n) == 0 && same(ref, got, (long)m * n);
    report(n > 1 ? "batched" : "batched (n = 1)", m, k, ok);

    free(W); free(R); free(x); free(ref); free(got); free(qa); free(da);
}

int main(void) {
    uint8_t probe[8 * 18] = {0};
    uint8_t *R = nt_q4_0_repack8(probe, 8, 32);
    if (!R) {
        printf("test_q4_0x8: no regrouped Q4_0 kernel on this build (it has SDOT or is not "
               "AArch64) — nothing to compare, skipped\n");
        return 0;
    }
    free(R);
    if (nt_q4_0_repack8(probe, 7, 32) || nt_q4_0_repack8(probe, 8, 31)) {
        printf("FAIL: repack accepted a shape it cannot regroup\n");
        return 1;
    }
    check(8, 32, 3);
    check(64, 896, 5);
    check(136, 2048, 33);      /* more activations than one tile */
    check(4864, 896, 7);       /* threaded: chunk edges wherever the pool puts them */
    check(896, 4864, 2);
    printf("\nResults: %d passed, %d failed\n", pass, fail);
    return fail ? 1 : 0;
}
