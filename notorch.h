// notorch.h — Neural Networks in pure C
// Train and run neural networks without Python.
//
// Extracted from ariannamethod.ai/core/ (Arianna Method)
// Copyright (C) 2026 Oleg Ataeff & Arianna Method contributors
// SPDX-License-Identifier: LGPL-3.0-or-later


#ifndef NOTORCH_H
#define NOTORCH_H

#include <stdlib.h>
#include <stdint.h>
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

// ═══════════════════════════════════════════════════════════════════════════════
// TENSOR — multi-dimensional array with refcounting + optional GPU
// ═══════════════════════════════════════════════════════════════════════════════

#define NT_MAX_DIMS     8
#define NT_MAX_ELEMENTS (1 << 28)  // 268M floats max per tensor (Qwen-0.5B vocab×embed = 136M)

typedef struct {
    float*   data;              // CPU data (heap-allocated)
    int      ndim;              // number of dimensions (1..NT_MAX_DIMS)
    int      shape[NT_MAX_DIMS];// shape[0] = outermost, shape[ndim-1] = innermost
    int      stride[NT_MAX_DIMS];
    int      len;               // total number of elements (product of shape)
    int      refcount;
#ifdef USE_CUDA
    float*   d_data;            // GPU device pointer
    int      gpu_valid;         // 1 = GPU copy is up to date with last write
    int      cpu_dirty;         // 1 = GPU was last writer, CPU mirror stale, needs ensure_cpu
#endif
} nt_tensor;

// Create a 1D tensor of given length, zeroed
nt_tensor* nt_tensor_new(size_t len);

// Create a 2D tensor (rows × cols), zeroed
nt_tensor* nt_tensor_new2d(int rows, int cols);

// Create a tensor from shape array
nt_tensor* nt_tensor_new_shape(const int* shape, int ndim);

// Free tensor (decrements refcount, frees at 0)
void nt_tensor_free(nt_tensor* t);

// Increment refcount (for shared references)
nt_tensor* nt_tensor_ref(nt_tensor* t);

// Deep copy
nt_tensor* nt_tensor_clone(const nt_tensor* src);

// Fill with value
void nt_tensor_fill(nt_tensor* t, float val);

// Fill with random uniform [-scale, scale]
void nt_tensor_rand(nt_tensor* t, float scale);

// Fill with Xavier/Kaiming init
void nt_tensor_xavier(nt_tensor* t, int fan_in, int fan_out);

// Kaiming uniform initialization (variance = 1 / fan_in).
// Uniform in [-sqrt(3/fan_in), +sqrt(3/fan_in)] — variance a²/3 = 1/fan_in.
// Used for LoRA A matrix init (per-fan_in scale, NOT per-rank).
void nt_kaiming_uniform_init(nt_tensor* t, int fan_in);

// Reshape in-place (total elements must match). Returns 0 on success.
int nt_tensor_reshape(nt_tensor* t, const int* new_shape, int new_ndim);

// Sync GPU mirror to CPU. No-op on non-USE_CUDA builds. Use before reading
// param->data after a Chuck/Adam step on GPU (e.g. saving LoRA adapter).
void nt_tensor_sync_cpu(nt_tensor* t);

// Print tensor info (shape, first/last few values)
void nt_tensor_print(const nt_tensor* t, const char* name);

// ═══════════════════════════════════════════════════════════════════════════════
// AUTOGRAD TAPE — reverse-mode automatic differentiation
// ═══════════════════════════════════════════════════════════════════════════════

#define NT_TAPE_MAX_ENTRIES  8192
#define NT_TAPE_MAX_PARAMS    512

// Tape operation types
#define NT_OP_NONE            0
#define NT_OP_MATVEC          1   // y = W @ x
#define NT_OP_ADD             2   // y = a + b
#define NT_OP_MUL             3   // y = a * b (element-wise)
#define NT_OP_SCALE           4   // y = a * scalar
#define NT_OP_SOFTMAX         5   // y = softmax(x)
#define NT_OP_RMSNORM         6   // y = rmsnorm(x, gamma)
#define NT_OP_SILU            7   // y = silu(x) = x * sigmoid(x)
#define NT_OP_CROSS_ENT       8   // loss = -log(softmax(logits)[target])
#define NT_OP_EMB_LOOKUP      9   // y = wte[token_id, :]
#define NT_OP_MATMUL         10   // C = A @ B
#define NT_OP_SEQ_EMBED      11   // h = wte[tokens] + wpe[positions]
#define NT_OP_SEQ_MATVEC     12   // Y[t] = W @ X[t] for T positions
#define NT_OP_SEQ_RMSNORM    13   // rmsnorm each position independently
#define NT_OP_CAUSAL_ATTN    14   // causal self-attention over T positions
#define NT_OP_SEQ_CROSSENT   15   // cross-entropy over T positions
#define NT_OP_MH_CAUSAL_ATTN 16   // multi-head causal self-attention
#define NT_OP_GEGLU          17   // y = GELU(x @ W1) * (x @ W2) — Gemma-3 FFN
#define NT_OP_ROPE           18   // rotary position embedding
#define NT_OP_DROPOUT        19   // zero mask with probability p
#define NT_OP_LAYERNORM      20   // (x - mean) / sqrt(var + eps) * gamma + beta
#define NT_OP_SEQ_LAYERNORM  21   // layernorm per position
#define NT_OP_GELU           22   // GELU activation
#define NT_OP_GQA_ATTN       23   // grouped-query causal attention
#define NT_OP_RRPRAM_ATTN    24   // RRPRAM positional attention (x @ Wr, causal)
#define NT_OP_CONCAT         25   // concatenate two tensors per position
#define NT_OP_SEQ_MATVEC_T  26   // Y[t] = W^T @ X[t] — transposed seq_linear for Janus Echo
#define NT_OP_SIGMOID       27   // y = 1 / (1 + exp(-x)) — logistic activation
#define NT_OP_SCALE_BY_T    28   // y[i] = a[0] * x[i], a is scalar tensor [1]
#define NT_OP_SWIGLU        29   // y = SiLU(gate) * up (element-wise, pre-computed tensors)
#define NT_OP_BIT_LINEAR    30   // y = bitquant(W) @ x — BitNet 1.58, STE backward
#define NT_OP_BIT_SEQ_LINEAR 31  // Y[t] = bitquant(W) @ X[t] for T positions (BitNet seq)
#define NT_OP_SEQ_CROSSENT_MASKED 32  // masked sequence cross-entropy (parent3 = mask)
#define NT_OP_RRPRAM_LR     33   // low-rank RRPRAM (Wr = Wr_a × Wr_b packed in one tensor)
#define NT_OP_RRPRAM_BCAST  34   // broadcast RRPRAM — mid[h,r] = Σ_t x[t]·Wr_a[h] (canonical Janus pattern, sc=1/sqrt(D))
#define NT_OP_RELU          35   // y = max(0, x) — rectified linear unit
#define NT_OP_SEQ_GATE      36   // out[t,d] = x[t,d] * gate[t,gi] — per-position mechanism gate
#define NT_OP_TANH          37   // y = tanh(x) — shape-preserving activation

typedef struct {
    nt_tensor* output;          // forward result
    nt_tensor* grad;            // gradient (allocated on backward)
    int        op;              // NT_OP_* type
    int        parent1;         // index into tape (-1 = none)
    int        parent2;
    int        parent3;
    float      aux;             // auxiliary scalar (target for CE, scale for SCALE, T for seq)
    float      aux2;            // second auxiliary (D for seq ops, V for seq_crossent)
    float      aux3;            // third auxiliary (n_heads for GQA)
    float      aux4;            // fourth auxiliary (n_kv_heads for GQA)
    int        is_param;        // 1 = trainable parameter
    int        no_decay;        // 1 = skip weight decay (embeddings)
    int        frozen;          // 1 = skip backward computation (frozen base in LoRA)
    int        slot;            // index into the optimizer arrays (adam[], chuck_params[]);
                                // -1 = no slot: not a param, or registered through
                                // nt_tape_param_frozen(). Step loops address moments by
                                // this field, never by counting params on the tape.
} nt_tape_entry;

// Adam optimizer state per parameter
typedef struct {
    nt_tensor* m;               // first moment
    nt_tensor* v;               // second moment
    nt_tensor* acc_grad;        // gradient accumulation buffer
    int        t;               // timestep counter
} nt_adam_state;

// ── Chuck optimizer — self-aware Adam ──
// θ -= (α × λ × λ_l) × m̂/(√v̂ + ε) + η
// github.com/iamolegataeff/chuck.optimizer

// In-house Chuck: a reduced, per-param variant derived from PyTorch chuck.py
// (iamolegataeff/chuck.optimizer, last reconciled 2026-04-06). NOT a verbatim
// sync — it has diverged from the reference (the reference carries extra levels
// and per-layer granularity that this C version intentionally drops/retunes).
// This is the production-proven implementation (Arianna LoRA SFT 2026-05-11).
// CPU golden vectors: tests/test_notorch.c:test_chuck_golden_vector.
#define NT_CHUCK_WINDOW      16
#define NT_CHUCK_DAMP_LO     0.3f
#define NT_CHUCK_DAMP_HI     2.0f
#define NT_CHUCK_DAMP_DOWN   0.97f    // was 0.95, PyTorch = 0.97 (less aggressive)
#define NT_CHUCK_DAMP_UP     1.03f    // was 1.05, PyTorch = 1.03 (less aggressive)
#define NT_CHUCK_TREND_BRAKE  0.02f   // loss rising > 2% → brake
#define NT_CHUCK_TREND_PUSH  -0.02f   // loss falling > 2% → push (symmetric)
#define NT_CHUCK_STAG_THRESH 0.001f
#define NT_CHUCK_STAG_STEPS  8
#define NT_CHUCK_NOISE_MAG   0.001f
#define NT_CHUCK_NOISE_DECAY 0.9f     // exponential noise decay per step
#define NT_CHUCK_FREEZE_THRESH 0.01f
#define NT_CHUCK_MACRO_INT   1000     // was 500, PyTorch = 1000
#define NT_CHUCK_MACRO_PAT   3
#define NT_CHUCK_MACRO_DECAY 0.5f
#define NT_CHUCK_MEAN_REVERT 0.999f   // dampen → 1.0 EMA (prevents drift)

typedef struct {
    float grad_hist[NT_CHUCK_WINDOW];
    float dampen;
    int   frozen;
    int   pos;
    int   full;
    int   stag;
} nt_chuck_param_state;

typedef struct {
    float loss_hist[NT_CHUCK_WINDOW];
    float dampen;
    float noise;
    float loss_ema;
    float macro_ema;
    float best_macro;
    float lr_scale;
    int   macro_stag;
    int   global_step;
    int   pos;
    int   full;
    int   stag;
    int   initialized;
} nt_chuck_state;

// The tape itself
typedef struct {
    nt_tape_entry entries[NT_TAPE_MAX_ENTRIES];
    int           count;
    int           active;

    nt_adam_state  adam[NT_TAPE_MAX_PARAMS];
    int           n_params;

    nt_chuck_state       chuck;
    nt_chuck_param_state chuck_params[NT_TAPE_MAX_PARAMS];
} nt_tape;

// ── Tape API ──

void     nt_tape_start(void);
void     nt_tape_clear(void);
void     nt_tape_destroy(void);
int      nt_tape_is_active(void);
nt_tape* nt_tape_get(void);

// Record operations on tape (returns entry index)
int  nt_tape_record(nt_tensor* output, int op, int p1, int p2, float aux);
int  nt_tape_record3(nt_tensor* output, int op, int p1, int p2, int p3, float aux, float aux2);
int  nt_tape_record4(nt_tensor* output, int op, int p1, int p2, int p3, float aux, float aux2, float aux3, float aux4);
int  nt_tape_param(nt_tensor* param);
void nt_tape_no_decay(int idx);   // mark param as no-decay (embeddings)
void nt_tape_freeze_param(int param_idx);  // post-registration freeze: entry + Chuck slot

// Register a tape entry for `param` WITHOUT allocating a Chuck optimizer slot.
// Sets entry->frozen=1 so backward skips dw accumulation. Use this for base
// weights when downstream LoRA A,B (or other adapters) are the actual trainable
// params: keeps Chuck's chuck_params[] array 1:1 with TRULY trainable entries
// only, so optimizer slot indexing stays correct.
//
// Returns the tape entry index (mirrors nt_tape_param's return contract).
// Contrast with nt_tape_param() + nt_tape_freeze_param() which still consume
// a Chuck slot and can mis-route LoRA grads in current Chuck step indexing.
int  nt_tape_param_frozen(nt_tensor* param);

// Backward pass
void nt_tape_backward(int loss_idx);

// Optimizers
// Plain SGD: p -= lr * grad. Frozen / absent-gradient params are skipped.
// Leaves gradients and Adam/Chuck state intact; clipping belongs to the caller.
void  nt_tape_sgd_step(float lr);
void  nt_tape_adam_step(float lr);
void  nt_tape_adamw_step(float lr, float weight_decay, float beta1, float beta2);
void  nt_tape_chuck_step(float lr, float loss_val);

// Chuck: Loss Architect — state, policy, typed actions.
// The Architect lives outside nt_tape; existing tape/state layouts are stable.
typedef enum {
    NT_CHUCK_ACTION_LEGACY = 0,
    NT_CHUCK_ACTION_HOLD,
    NT_CHUCK_ACTION_BRAKE,
    NT_CHUCK_ACTION_PUSH,
    NT_CHUCK_ACTION_SET_DAMPEN,
    NT_CHUCK_ACTION_SET_LR_SCALE,
    NT_CHUCK_ACTION_SET_NOISE,
    NT_CHUCK_ACTION_COUNT
} nt_chuck_action_kind;

#define NT_CHUCK_ACTION_BIT(kind) (UINT32_C(1) << (kind))
#define NT_CHUCK_ALL_ACTIONS ((UINT32_C(1) << NT_CHUCK_ACTION_COUNT) - 1)
#define NT_CHUCK_LR_SCALE_LO 0.05f
#define NT_CHUCK_LR_SCALE_HI 2.0f
#define NT_CHUCK_NOISE_LO 0.0f
#define NT_CHUCK_NOISE_HI 0.01f

typedef struct {
    nt_chuck_action_kind kind;
    float value; // SET_* absolute value; zero for LEGACY/HOLD/BRAKE/PUSH.
} nt_chuck_action;

typedef struct {
    uint32_t enabled_actions;
    float dampen_min, dampen_max;
    float lr_scale_min, lr_scale_max;
    float noise_min, noise_max;
} nt_chuck_action_limits;

typedef struct {
    float loss, loss_ema, loss_trend;
    float macro_ema, best_macro;
    float dampen, lr_scale, noise;
    float grad_norm, grad_trend, frozen_fraction;
    int step, stag, macro_stag, history_len;
} nt_chuck_observation;

enum {
    NT_CHUCK_OK = 0,
    NT_CHUCK_E_ARGUMENT = -1,
    NT_CHUCK_E_ACTION = -2,
    NT_CHUCK_E_BOUNDS = -3,
    NT_CHUCK_E_STATE = -4
};

void nt_chuck_action_limits_default(nt_chuck_action_limits *limits);
int nt_chuck_action_limits_validate(const nt_chuck_action_limits *limits);
// Read-only observation of the pending step: current loss is incorporated into
// a copy of loss/history/macro state, before any action. Controls are pre-action;
// a cold tape observes dampen=lr_scale=1. grad_trend compares this gradient norm
// with the preceding per-slot gradient norms. frozen_fraction counts slots.
// Local ring/counter/shape state and finite gradient norms are checked. CUDA
// observes device reductions; CPU observation reads the authoritative mirror.
// Each present gradient/moment tensor must cover its complete parameter, even
// when another absent buffer causes that parameter's update to be skipped.
int nt_tape_chuck_observe(float loss, nt_chuck_observation *out);
// NULL/zero action selects canonical legacy; NULL limits uses the hard bounds.
// Other actions replace the global policy while retaining the per-slot policy.
// HOLD retains controls; BRAKE/PUSH scale dampen by 0.97/1.03 and saturate within
// the supplied bounds; SET_* refuses out-of-bounds values. All request validation
// precedes mutation: arguments, local rings/counters/shapes and finite gradient
// square sums in the float range. Validated norms are reused by the update.
// Existing nt_tape_chuck_step retains its original CPU arithmetic.
int nt_tape_chuck_step_action(float lr, float loss,
                             const nt_chuck_action *action,
                             const nt_chuck_action_limits *limits);
// Chuck's noise stream is independent of nt_seed. Save both streams when the
// training body also consumes nt_seed's RNG; this API preserves legacy lifetime.
uint32_t nt_chuck_rng_get(void);
int nt_chuck_rng_set(uint32_t state);

// Gradient utilities
float nt_tape_clip_grads(float max_norm);
void  nt_tape_accum_grads(void);
void  nt_tape_apply_accum(int n_accum);

// ── GPU mode toggle ──
// When on (1), hot tape ops (seq_linear / seq_linear_t / seq_rmsnorm / silu /
// swiglu / add / mh_causal_attention / seq_cross_entropy) dispatch to CUDA via
// notorch_cuda.{h,cu}. Default = off (CPU path). Compiled out when USE_CUDA
// is undefined. Caller is responsible for gpu_init() / gpu_shutdown().
void nt_set_gpu_mode(int on_off);
int  nt_get_gpu_mode(void);

// ═══════════════════════════════════════════════════════════════════════════════
// LR SCHEDULE — warmup + cosine annealing + step decay
// ═══════════════════════════════════════════════════════════════════════════════

#define NT_SCHED_NONE     0
#define NT_SCHED_COSINE   1   // cosine annealing to min_lr
#define NT_SCHED_STEP     2   // multiply by gamma every step_size steps
#define NT_SCHED_LINEAR   3   // linear decay to min_lr

typedef struct {
    int   type;               // NT_SCHED_*
    float base_lr;            // starting learning rate
    float min_lr;             // floor (default 0)
    int   warmup_steps;       // linear warmup from min_lr to base_lr
    int   total_steps;        // for cosine/linear: total training steps
    // Step decay params
    int   step_size;          // decay every N steps (NT_SCHED_STEP)
    float step_gamma;         // multiply factor (NT_SCHED_STEP, default 0.1)
    // State
    int   current_step;
} nt_schedule;

// Create schedule
nt_schedule nt_schedule_cosine(float base_lr, int warmup_steps, int total_steps, float min_lr);
nt_schedule nt_schedule_step(float base_lr, int warmup_steps, int step_size, float gamma);
nt_schedule nt_schedule_linear(float base_lr, int warmup_steps, int total_steps, float min_lr);

// Get current LR and advance step
float nt_schedule_get_lr(nt_schedule* s);

// ═══════════════════════════════════════════════════════════════════════════════
// NaN/Inf GUARD — detect divergence, auto loss scaling
// ═══════════════════════════════════════════════════════════════════════════════

typedef struct {
    float loss_scale;         // dynamic loss scale (starts at 1.0)
    float scale_factor;       // multiply/divide by this (default 2.0)
    int   stable_steps;       // consecutive clean steps
    int   scale_window;       // increase scale after this many clean steps (default 100)
    int   total_nan_count;    // lifetime NaN detections
    int   skipped_steps;      // steps skipped due to NaN
} nt_nan_guard;

// Initialize guard
nt_nan_guard nt_nan_guard_new(void);

// Check gradients for NaN/Inf. Returns 1 if clean, 0 if NaN detected.
// On NaN: zeros grads, halves loss_scale, increments skipped_steps.
// On clean: increments stable_steps, doubles loss_scale if stable enough.
int nt_nan_guard_check(nt_nan_guard* guard);

// ═══════════════════════════════════════════════════════════════════════════════
// TRAINING MODE — dropout needs this
// ═══════════════════════════════════════════════════════════════════════════════

void nt_train_mode(int training);   // 1 = training, 0 = eval
int  nt_is_training(void);

// ═══════════════════════════════════════════════════════════════════════════════
// FORWARD OPS — record on tape and compute forward pass
// All return tape entry index.
// ═══════════════════════════════════════════════════════════════════════════════

// Embedding lookup: y = wte[token_id, :]
int nt_embedding(int wte_idx, int token_id);

// Sequence embedding: h[t] = wte[tokens[t]] + wpe[t]
int nt_seq_embedding(int wte_idx, int wpe_idx, int tokens_idx, int T, int D);

// Linear: y = W @ x (+ bias if bias_idx >= 0)
int nt_linear(int w_idx, int x_idx, int bias_idx);

// Sequence linear: Y[t] = W @ X[t] for t=0..T-1
int nt_seq_linear(int w_idx, int x_idx, int T);

// Transposed sequence linear: Y[t] = W^T @ X[t] — Janus Echo W^T·W
// W is [rows, cols]. Computes Y[t] = W^T @ X[t] where X[t] has rows elements,
// output Y[t] has cols elements. Same W, gradient flows through both passes.
int nt_seq_linear_t(int w_idx, int x_idx, int T);

// RMSNorm: y = x / rms(x) * gamma
int nt_rmsnorm(int x_idx, int gamma_idx);

// Sequence RMSNorm: normalize each of T positions independently (eps = 1e-6)
int nt_seq_rmsnorm(int x_idx, int gamma_idx, int T, int D);

// Same with an explicit eps (> 0), e.g. the GGUF *.attention.layer_norm_rms_epsilon
// of the body being trained. Backward uses the same eps. Under USE_CUDA only
// eps == 1e-6 runs on the GPU; any other eps runs this op on the CPU.
int nt_seq_rmsnorm_eps(int x_idx, int gamma_idx, int T, int D, float eps);

// SiLU activation: y = x * sigmoid(x)
int nt_silu(int x_idx);

// Sigmoid activation: y = 1 / (1 + exp(-x))
int nt_sigmoid(int x_idx);

// Tanh activation: y = tanh(x), preserving shape; dy/dx = 1 - y*y.
int nt_tanh(int x_idx);

// ReLU activation: y = max(0, x)
int nt_relu(int x_idx);

// Per-position mechanism gate (q triple-attention): out[t,d] = x[t,d] * gate[t*nm+gi].
// x is [T, B] (B = x.len/T), gate is [T, nm]; gi selects which gate column scales this
// mechanism's block. Backward flows to x (dout*gate) and to gate column gi
// (Σ_d dout[t,d]*x[t,d]); other gate columns get zero gradient.
int nt_seq_gate(int x_idx, int g_idx, int T, int nm, int gi);

// Broadcast scale: y[i] = a[0] * x[i], where a is a scalar tensor (shape [1]).
// Grad flows to both x (gx = a*gy) and a (ga = sum(gy*x)).
int nt_scale_by_t(int x_idx, int a_idx);

// GEGLU: y = GELU(x @ W1) * (x @ W2) — Gemma-3 style FFN
int nt_geglu(int x_idx, int w1_idx, int w2_idx, int T, int D_in, int D_out);

// Softmax
int nt_softmax(int x_idx);

// Causal self-attention (single head)
int nt_causal_attention(int q_idx, int k_idx, int v_idx, int T, int D);

// Multi-head causal self-attention
int nt_mh_causal_attention(int q_idx, int k_idx, int v_idx, int T, int head_dim);

// Grouped-Query Attention (GQA): Q has n_heads, K/V have n_kv_heads
// Q: [T, n_heads * head_dim], K/V: [T, n_kv_heads * head_dim]
int nt_gqa_causal_attention(int q_idx, int k_idx, int v_idx, int T, int head_dim, int n_heads, int n_kv_heads);

// Cross-entropy loss (single position)
int nt_cross_entropy(int logits_idx, int target);

// Sequence cross-entropy loss (T positions)
int nt_seq_cross_entropy(int logits_idx, int targets_idx, int T, int V);

// Masked sequence cross-entropy: loss only on positions where mask[t] == 1.
// mask tensor must have T float elements; gradient zeroed on positions with mask=0.
int nt_seq_cross_entropy_masked(int logits_idx, int targets_idx, int mask_idx, int T, int V);

// Element-wise add
int nt_add(int a_idx, int b_idx);

// Element-wise multiply
int nt_mul(int a_idx, int b_idx);

// Scale by scalar
int nt_scale(int x_idx, float s);

// RoPE: apply rotary position embeddings in-place (default freq_base = 10000)
int nt_rope(int x_idx, int T, int head_dim);

// RoPE with explicit freq_base — Qwen2 uses 1000000, Llama uses 10000
int nt_rope_freq(int x_idx, int T, int head_dim, float freq_base);

// Split-half RoPE — pairs (i, i+head_dim/2) instead of even/odd (2i, 2i+1).
// Sign convention matches canonical Janus rope_pos (infer_v4.c:35-49):
//   q[i]      =  q0*cos + q1*sin
//   q[i+half] = -q0*sin + q1*cos
// Used by nanochat / Janus v4 / similar split-half-trained bases.
// CPU-only forward; GPU backward dispatches only for even/odd, split-half
// falls back to CPU.
int nt_rope_split_half_freq(int x_idx, int T, int head_dim, float freq_base);

// Split-half RoPE in the GGUF NEOX sign, as Qwen2/Qwen3/Gemma3 inference rotates
// (harness/runtime.c rope with neox=1, harness/arch_gemma3.c gemma3_rope):
//   q[i]      = q0*cos - q1*sin
//   q[i+half] = q0*sin + q1*cos
// The opposite direction to nt_rope_split_half_freq. CPU-only forward and backward.
int nt_rope_neox_freq(int x_idx, int T, int head_dim, float freq_base);

// Dropout: zero random elements with probability p (training only)
int nt_dropout(int x_idx, float p);

// LayerNorm: y = gamma * (x - mean) / sqrt(var + eps) + beta
int nt_layernorm(int x_idx, int gamma_idx, int beta_idx);

// Sequence LayerNorm: normalize each of T positions independently
int nt_seq_layernorm(int x_idx, int gamma_idx, int beta_idx, int T, int D);

// GELU activation: x * 0.5 * (1 + tanh(sqrt(2/pi) * (x + 0.044715*x^3)))
int nt_gelu(int x_idx);

// RRPRAM attention: positional pattern recognition via x @ Wr
// wr: [nr_heads * n_embd, ctx], x: [T, n_embd], v: [T, nr_heads * head_dim]
// output: [T, nr_heads * head_dim]
int nt_rrpram_attention(int wr_idx, int x_idx, int v_idx, int T, int n_embd, int nr_heads, int head_dim);

// Low-rank RRPRAM: same as nt_rrpram_attention but Wr = Wr_a × Wr_b factorized.
// wr_combined holds Wr_a (size H*E*R) followed by Wr_b (size H*R*T_r), so total
// length = H*R*(E+T_r). Assumption: T_r == T (positional dim equals current ctx).
// Rank derived from tensor length: R = len / (H * (E + T)).
// Per head: scores[i,j] = (xi @ Wr_a[h]) @ Wr_b[h] [:, j] for j ≤ i (causal).
// Backward propagates gradients to Wr_a, Wr_b (stored in same combined buffer
// at proper offsets), x, v separately. Same V interpretation as nt_rrpram_attention.
//
// Saves params relative to full-rank when R << min(E, T_r). Plan #5.1: R=128
// at E=1024, T_r=2048 reduces RRPRAM weights from H·E·T_r per layer down to
// H·R·(E+T_r) — a 5× reduction at this configuration.
int nt_rrpram_lowrank_attention(int wr_combined_idx, int x_idx, int v_idx,
                                 int T, int n_embd, int nr_heads, int head_dim);

// Broadcast RRPRAM low-rank attention — canonical Janus pattern (per dario/infer_v4.c:218-249).
// mid[h,r] = Σ_t Σ_e x[t,e] · Wr_a[h,e,r] computed once per layer (broadcast over t).
// score[h,j] = Σ_r mid[h,r] · Wr_b[h,r,j] * sc with sc = 1/sqrt(D) (canonical scale).
// attn[h,i,j] = softmax_causal(scores[h])[i,j] for j ≤ i.
// out[i, h_off+d] = Σ_{j≤i} attn[h,i,j] · v[j, h_off+d].
//
// Use this when training/inferring against weights produced by canonical Janus models —
// nt_rrpram_lowrank_attention's per-position pattern is a function-class-different op
// and DoE LoRA training against it plateaus near uniform-distribution loss.
// rank is REQUIRED — packed weight is H*R*(E + ctx_T), and ctx_T is derived from
// combined_len / (H*rank) - n_embd. Caller passes the model's rank from JANU header.
// head_dim must satisfy nr_heads*head_dim == n_embd (Janus invariant).
int nt_rrpram_broadcast_attention(int wr_combined_idx, int x_idx, int v_idx,
                                   int T, int n_embd, int nr_heads, int head_dim, int rank);

// Concatenate per-position: out[t] = [a[t], b[t]]. a: [T, D_a], b: [T, D_b] → out: [T, D_a+D_b]
int nt_concat(int a_idx, int b_idx, int T);

// SwiGLU: y = SiLU(gate) * up (element-wise)
// gate and up must have same length (typically pre-computed via nt_seq_linear or nt_bit_seq_linear).
// Used in LLaMA/Qwen/BitNet FFN: gate = W_gate @ x, up = W_up @ x, h = swiglu(gate, up), out = W_down @ h.
int nt_swiglu(int gate_idx, int up_idx);

// BitLinear (BitNet b1.58): y = bitquant(W) @ x
// W quantized to ternary {-1, 0, +1} via absmean (γ_W = mean|W|).
// x quantized to int8 via absmax (γ_x = max|x|). Output rescaled: y = (γ_W γ_x / 127) × int_matmul.
// Backward uses Straight-Through Estimator: gradient flows through quantization as identity,
// so dW = dout ⊗ x, dx = W^T @ dout (using full-precision W).
int nt_bit_linear(int w_idx, int x_idx);

// Sequence BitLinear: Y[t] = bitquant(W) @ X[t] for t = 0..T-1.
// W is quantized once per forward (shared across positions), x is per-position absmax quantized.
int nt_bit_seq_linear(int w_idx, int x_idx, int T);

// SPA — Sentence Phonon Attention (inference-time helpers; no tape, no gradient).
// Compute sentence embedding via exponentially-weighted mean of token embeddings.
// tokens: token IDs in sentence (len n_tokens). W_embed: pointer to [vocab_size × dim] matrix.
// alpha: recency bias (0.85 typical — larger α = more recent tokens weighted higher).
// out_emb: caller-provided buffer of length `dim`.
void nt_spa_embed_sentence(const int* tokens, int n_tokens,
                           const float* W_embed, int vocab_size, int dim,
                           float alpha, float* out_emb);

// SPA connectedness: max softmax attention score between query_emb and history of sentence embeddings.
// Returns value in [0, 1]. Larger = current sentence more connected to history.
float nt_spa_connectedness(const float* query_emb, int dim,
                           const float* sentence_embeddings, int n_sentences);

// Modulate logits by SPA connectedness (higher conn → sharper distribution via effective-temperature drop).
// logits: buffer of V values modified in place. strength ∈ [0, 1] (0.3 typical).
void nt_spa_modulate_logits(float* logits, int V, float connectedness, float strength);

// ═══════════════════════════════════════════════════════════════════════════════
// BLAS — direct matmul API for inference engines
// ═══════════════════════════════════════════════════════════════════════════════

// C[m,n] = A[m,k] @ B[n,k]^T  (B stored row-major [n,k])
void nt_blas_mmT(float *C, const float *A, const float *BT, int m, int k, int n);

// C[m,n] = A[m,k] @ B[k,n]
void nt_blas_mm(float *C, const float *A, const float *B, int m, int k, int n);

// out[m] = W[m,n] @ x[n]  — matrix–vector path for inference engines that
// call matvec per-token inside a hot loop. Under USE_BLAS uses cblas_sgemv
// (Accelerate / OpenBLAS); without BLAS falls back to the naive nested loop.
void nt_blas_matvec(float *out, const float *W, const float *x, int m, int n);

// Packed quantized matvec: out[m] = Wq[m,k] @ x[k] with weights kept PACKED
// (no dense-f32 blow-up), dequantized inline per block in registers. dtype is the
// GGUF type code (2 = Q4_0, ...). Same result as gguf_dequant -> nt_blas_matvec but
// a fraction of the RAM and weight bandwidth. Returns 0 on success, -1 if the dtype
// has no packed kernel yet (caller falls back to dequant -> nt_blas_matvec).
int nt_qmatvec(float *out, const uint8_t *Wq, int dtype,
               const float *x, int m, int k);

// Quantize one activation row to the layout the i8 matvecs expect: per-32 symmetric int8.
// qa needs k bytes, da needs k/32 floats. Split out so a consumer that dots the SAME row
// against many matrices — a MoE layer against its top-k experts — quantizes it once.
void nt_quant_act(const float *x, int k, int8_t *qa, float *da);

// Row-range packed matvec against a PRE-quantized activation, with NO threading inside:
// the caller owns the parallel region. nt_qmatvec_i8 owns its one-off dispatch, which is
// right for one big matrix and wrong for a MoE — 3 matmuls x 8 experts x 48 layers is
// 1152 dispatches per token. With this entry the engine opens one region per layer and
// hands out row ranges.
// Returns 0, or -1 if the dtype has no i8 kernel or the shape does not fit it.
int nt_qmatvec_i8_rows(float *out, const uint8_t *Wq, int dtype,
                       const int8_t *qa, const float *da, int r0, int r1, int k);

// Threading floor for the packed matvecs, in weight elements (m*k). Below it a call stays
// single-threaded, because fan-out costs more than it saves on small shapes. Non-OpenMP
// builds reuse persistent pthread workers by default (`NT_QMV_POOL=0` restores per-call
// pthread create/join); OpenMP builds reuse the caller/runtime team. The default is 64K
// elements: with the atomic, spin-first pool a dispatch costs around five microseconds, and
// an Exynos 1580 decoding Qwen2.5-0.5B reads 35.0 t/s at this floor against 27.3 at the 4M
// it used to be — everything below 64K measures the same, so the default sits where the
// curve flattens. A caller that knows its shapes should still say so: a 30B MoE expert is
// 768x2048 = 1.57M and an engine that fuses experts may want the floor higher rather than
// lower. NT_QMV_THREAD_MIN still works and is read only if the API was never called.
void nt_qmv_set_thread_min(long elems);

// int8 dynamic-activation-quant matvec — the llama.cpp / MNN fast path. Quantizes
// the activation to per-block int8 and dots it against the packed weights with
// INTEGER accumulation (SDOT/VNNI-friendly). APPROXIMATE: a little accuracy traded
// for speed; nt_qmatvec (f32 dequant) stays the exact reference. dtype = GGUF type
// code: Q4_0 (2), Q5_0 (6), Q8_0 (8), Q4_K (12), Q6_K (14). The K-quants need k
// divisible by 256, the others by 32.
// Returns 0 on success, -1 if no int8 kernel for the dtype yet.
/* How many threads the packed matvec will fan out to, and on which cores. On a machine whose
 * cores are not all the same speed notorch narrows itself to the fastest class, because the
 * matvec splits into equal chunks and waits for the slowest one; an explicit NT_QMV_THREADS,
 * an affinity mask already narrower than the machine, or NT_QMV_BIG_ONLY=0 all leave that
 * decision to the caller. Exposed so a test can check the plan rather than infer it. */
int nt_qmv_planned_threads(void);

/* One activation through several weight matrices in a single fan-out. `slices` holds n_slices
 * bases, each the start of `rows_each` packed rows of `k` values in `dtype`; `out` receives
 * n_slices * rows_each results, slice s at s * rows_each. Written for a mixture, where the
 * experts a token needs are scattered through a much larger stack and copying them together
 * would cost the bandwidth the gathering is trying to save. Same arithmetic per row as calling
 * nt_qmatvec_i8 once per slice, and the same result bit for bit. */
int nt_qmatvec_i8_gather(float *out, const uint8_t *const *slices, int n_slices,
                         int dtype, const float *x, int rows_each, int k);

int nt_qmatvec_i8(float *out, const uint8_t *Wq, int dtype,
                  const float *x, int m, int k);

/* Q4_0 regrouped eight rows to a stream, for cores without SDOT (Cortex-A53). Pass the
 * result to nt_qmatvec_i8, nt_qmatvec_i8_rows or nt_qmatmul_i8 with NT_DTYPE_Q4_0X8 and
 * the original rows and cols; the results are those of the row-major Q4_0 bit for bit.
 * Returns a malloc'd copy the caller frees, or NULL when rows % 8 or cols % 32 is not zero
 * or the build has no kernel for the layout — keep the row-major matrix then. Not a GGUF
 * type: the number lies outside GGUF's range on purpose. */
#define NT_DTYPE_Q4_0X8 1002
uint8_t *nt_q4_0_repack8(const uint8_t *W, int rows, int cols);

/* Q4_0 regrouped four rows to a stream, for cores with SDOT (Cortex-A720 and the like): the
 * same contract with NT_DTYPE_Q4_0X4, NULL when rows % 4 or cols % 32 is not zero or the build
 * has no kernel for the layout. A build has at most one of the two layouts. */
#define NT_DTYPE_Q4_0X4 1003
uint8_t *nt_q4_0_repack4(const uint8_t *W, int rows, int cols);

/* Run fn(ctx, i0, i1) over [0, n_items) on the packed matvec's persistent workers, the
 * calling thread taking part, items handed out in chunks as the matvec hands out rows. For
 * the small elementwise and per-head work between matvecs, where creating threads per call
 * costs more than the work does. fn must not call a packed matvec: one dispatch is in flight
 * at a time and a nested one would wait for itself. Returns -1 and runs nothing when the
 * pool is off, the plan has one thread or the build is OpenMP; the caller then runs fn. */
typedef void (*nt_pool_fn)(void *ctx, int i0, int i1);
int nt_pool_for(nt_pool_fn fn, void *ctx, int n_items);

// Quantize one row of f32 weights into a packed block format, in place of the whole
// tensor. dtype is the GGUF type code: Q4_0 (2), Q5_0 (6), Q8_0 (8). k must be a multiple
// of 32. dst needs the packed size for k elements — 18, 22 and 34 bytes per 32 values
// respectively. Returns 0, or -1 for an unsupported dtype or a k that does not divide.
//
// The arithmetic is llama.cpp's reference quantizer, deliberately: absmax with the SIGNED
// extreme for the 4- and 5-bit formats, the same +8.5 / +16.5 rounding offsets, the same
// half-float scale. A file this produces is byte-identical to one llama-quantize produces
// from the same weights, which is the only definition of "compatible" worth having — and
// tests/test_quantize.c asserts it against a reference file rather than against a tolerance.
int nt_quantize_row(const float *x, void *dst, int k, int dtype);

// Batched int8 matvec: n activation vectors against ONE packed weight matrix, which is
// what prefill does and what the per-token entry above pays for n times over. X is
// [n, k] row-major, out is [n, m] row-major. Same quantization and the same per-row
// accumulation order as nt_qmatvec_i8, so results are identical to calling it n times,
// not merely close. Returns 0, or -1 if the dtype has no batched kernel yet (Q4_0 so
// far) — a caller that gets -1 loops nt_qmatvec_i8 and is correct, only slower.
int nt_qmatmul_i8(float *out, const uint8_t *Wq, int dtype,
                  const float *X, int m, int k, int n);

// The same in two halves, for a caller that reuses one quantized tile against several
// weights — a mixture reading each expert against the positions that chose it. qa is
// [n][k] int8, da is [n][k/32] floats, asum is [n][k/32] int32 and may be NULL for the
// formats that do not lift a bias out of the dot (everything but Q4_K and Q5_0).
int nt_quant_act_batch(const float *X, int dtype, int k, int n,
                       int8_t *qa, float *da, int32_t *asum);
int nt_qmatmul_i8_pre(float *out, const uint8_t *Wq, int dtype,
                      const int8_t *qa, const float *da, const int32_t *asum,
                      int m, int k, int n);

// The same with float activations, for the formats the int8 entry refuses or a caller
// keeps off it: F16, whose tensors are what a model is made of before anyone quantizes
// it, and Q8_0 under NT_NO_I8. The F32 tensors in a real file are norms and biases and
// carry no traffic worth batching. X is [n, k]
// row-major, out is [n, m] row-major, and the per-row accumulation order is the one
// nt_qmatvec uses, so results are identical to calling it n times rather than close.
// Returns -1 for any other dtype; a caller that gets it loops nt_qmatvec and is correct.
int nt_qmatmul(float *out, const uint8_t *W, int dtype,
               const float *X, int m, int k, int n);

// ═══════════════════════════════════════════════════════════════════════════════
// IMAGE OPS — forward-only conv2d + group norm for diffusion inference engines
// ═══════════════════════════════════════════════════════════════════════════════
// Unfold [Cin,Hin,Win] into columns [Cin*kH*kW, Hout*Wout] (im2col).
void nt_im2col(float *col, const float *in, int Cin, int Hin, int Win,
               int kH, int kW, int stride, int padding);
// out[Cout,Hout,Wout] = weight[Cout,Cin*kH*kW] @ im2col(in) + bias. bias may be NULL.
int nt_conv2d(float *out, const float *in, const float *weight, const float *bias,
              int Cin, int Hin, int Win, int Cout, int kH, int kW, int stride, int padding);
// Unfold [Cin,Lin] into columns [Cin*K, Lout] — the 1-D im2col, same tap order as
// nt_im2col with kH collapsed to 1: row (c*K + k). Out-of-range taps are zero.
void nt_im2col_1d(float *col, const float *in, int Cin, int Lin,
                  int K, int stride, int padding);
// out[Cout,Lout] = weight[Cout,Cin*K] @ im2col_1d(in) + bias. bias may be NULL.
// The 1-D companion to nt_conv2d and its argument order: sizes in, sizes out,
// kernel, stride, padding. Audio front ends are the caller — a mel spectrogram
// is [n_mel, n_frames] and the two stem convolutions of a whisper-shaped encoder
// run over it at stride 1 then stride 2.
int nt_conv1d(float *out, const float *in, const float *weight, const float *bias,
              int Cin, int Lin, int Cout, int K, int stride, int pad);
// The same convolution with every im2col column rounded to f16 before the GEMM.
// Not an approximation of nt_conv1d but a different, intentional arithmetic: ggml
// stores the unfolded columns as f16, so an engine reproducing a ggml graph bit for
// bit has to round where ggml rounds. The weights are untouched and the
// accumulation stays f32 — only the columns move.
int nt_conv1d_f16cols(float *out, const float *in, const float *weight, const float *bias,
                      int Cin, int Lin, int Cout, int K, int stride, int pad);
// GroupNorm over [C,H,W] with num_groups; per-channel affine (gamma/beta may be NULL).
int nt_group_norm(float *out, const float *in, const float *gamma, const float *beta,
                  int C, int H, int W, int num_groups, float eps);
// Nearest-neighbour upsample [C,H,W] -> [C,H*scale,W*scale].
void nt_upsample_nearest(float *out, const float *in, int C, int H, int W, int scale);
// Scaled dot-product attention (single head): Q[T,d], K[S,d], V[S,d] -> out[T,d]. Self/cross.
int nt_attention(float *out, const float *Q, const float *K, const float *V, int T, int S, int d);

// ═══════════════════════════════════════════════════════════════════════════════
// AUDIO OPS — window, STFT, log-mel — the front end of a speech model
// ═══════════════════════════════════════════════════════════════════════════════
// Everything a waveform passes through before it is a tensor. Forward-only, no
// tape, pre-trained filters supplied by the caller, in the manner of the image ops
// above. The mel filter bank is NOT generated here: a speech model ships its own
// bank inside the weight file and generating a nominally equivalent one is how a
// port stops matching the model it is porting.

// Periodic Hann window of length n: w[i] = 0.5 * (1 - cos(2*pi*i/n)).
// Periodic, so the divisor is n and not n-1 — the symmetric window is a different
// window and puts every later stage off by a smooth envelope.
void nt_hann_window(float *w, int n);

// Short-time Fourier transform of a real signal, magnitude squared.
// power is [n_frames][n_fft/2 + 1], frame f reading signal[f*hop .. f*hop+n_fft),
// zero past n_signal. window is n_fft values, or NULL for a rectangular window.
// The transform is a real-input Cooley-Tukey recursion that splits while the length
// is even and finishes an odd length with a direct DFT, so any n_fft is accepted
// and a power of two costs the least. n_threads splits the frame loop; the result
// does not depend on it. Returns 0, or -1 on bad geometry / allocation failure.
int nt_stft(float *power, const float *signal, int n_signal,
            int n_fft, int hop, int n_frames, const float *window, int n_threads);

// A log-mel spectrogram, mel-major: data[j * n_len + i] for bin j and frame i, the
// layout a speech encoder reads so that one bin is contiguous across time.
typedef struct {
    int    n_mel;      // filter bank rows
    int    n_len;      // frames over the padded signal
    int    n_len_org;  // frames that carry real audio
    float *data;       // [n_mel][n_len]
} nt_mel;

// The whisper-shaped front end, end to end: reflect-pad, window, transform, power,
// filter bank, log10 with a 1e-10 floor, clamp to (global max - 8), then (x+4)/4.
//
// pcm is n_samples mono f32 at any rate the filters were built for; filters is
// [n_mel][n_fft/2 + 1] from the model file. pad_tail is the silence appended before
// the frame count is taken (whisper pads to a fixed 30 s window: 16000*30); pass 0
// for none. n_threads splits the frame loop and does not change the result.
//
// Returns 0 and fills out — caller calls nt_mel_free — or -1 on bad args or
// allocation failure.
int nt_logmel(nt_mel *out, const float *pcm, int n_samples,
              const float *filters, int n_mel, int n_fft_bins,
              int n_fft, int hop, int pad_tail, int n_threads);
void nt_mel_free(nt_mel *m);

// ═══════════════════════════════════════════════════════════════════════════════
// PROFILER — op timing + memory tracking
// ═══════════════════════════════════════════════════════════════════════════════

typedef struct {
    double forward_ms;        // total forward time
    double backward_ms;       // total backward time
    double optimizer_ms;      // total optimizer time
    long   peak_memory;       // peak bytes allocated
    long   current_memory;    // current bytes allocated
    int    n_ops;             // number of ops recorded
    int    n_params;          // number of params
    long   total_param_elems; // total parameter elements
    int    enabled;           // 1 = profiling active
} nt_profiler;

void         nt_profiler_enable(void);
void         nt_profiler_disable(void);
void         nt_profiler_reset(void);
nt_profiler* nt_profiler_get(void);
void         nt_profiler_print(void);

// ═══════════════════════════════════════════════════════════════════════════════
// BPE TOKENIZER — byte-pair encoding for training and inference
// ═══════════════════════════════════════════════════════════════════════════════

#define NT_BPE_MAX_MERGES 32768
#define NT_BPE_MAX_VOCAB  (256 + NT_BPE_MAX_MERGES)
#define NT_BPE_MAX_TOKEN_LEN 64

typedef struct {
    int merges[NT_BPE_MAX_MERGES][2];  // merge pairs: (a, b) → 256 + merge_idx
    int n_merges;
    int vocab_size;                     // 256 + n_merges
    // Decode table: token_id → byte sequence
    unsigned char tokens[NT_BPE_MAX_VOCAB][NT_BPE_MAX_TOKEN_LEN];
    int token_len[NT_BPE_MAX_VOCAB];
} nt_bpe;

// Load merges from text file: one "a b\n" pair per line
int nt_bpe_load(nt_bpe* bpe, const char* path);

// Load merges from C array (for embedded merges)
void nt_bpe_init(nt_bpe* bpe, const int merges[][2], int n_merges);

// Encode text → token IDs. Returns number of tokens written.
int nt_bpe_encode(const nt_bpe* bpe, const char* text, int text_len, int* out, int max_tokens);

// Decode token IDs → text. Returns number of bytes written.
int nt_bpe_decode(const nt_bpe* bpe, const int* tokens, int n_tokens, char* out, int max_bytes);

// ═══════════════════════════════════════════════════════════════════════════════
// DATALOADER — batch iterator for training
// ═══════════════════════════════════════════════════════════════════════════════

typedef struct {
    int*   tokens;              // all tokenized data
    int    n_tokens;            // total tokens
    int    seq_len;             // sequence length per sample
    int    batch_size;
    int    pos;                 // current position in token stream
    int    epoch;               // current epoch counter
    // Shuffle state
    int*   shuffle_indices;     // shuffled start positions
    int    n_batches;           // total batches per epoch
    int    batch_idx;           // current batch within epoch
} nt_dataloader;

// Create dataloader from text file + BPE tokenizer
nt_dataloader* nt_dataloader_create(const char* text_file, nt_bpe* bpe,
                                     int seq_len, int batch_size);

// Create dataloader from pre-tokenized file (one int per token, binary)
nt_dataloader* nt_dataloader_from_tokens(const char* token_file,
                                          int seq_len, int batch_size);

// Get next batch. Writes input[batch_size * seq_len] and target[batch_size * seq_len].
// Returns 0 on success, -1 on epoch end (auto-resets, increments epoch).
int nt_dataloader_next(nt_dataloader* dl, int* input, int* target);

// Reset to beginning
void nt_dataloader_reset(nt_dataloader* dl);

// Shuffle for new epoch
void nt_dataloader_shuffle(nt_dataloader* dl);

// Free
void nt_dataloader_free(nt_dataloader* dl);

// ═══════════════════════════════════════════════════════════════════════════════
// SAVE / LOAD — binary weight format
// ═══════════════════════════════════════════════════════════════════════════════

// Save N tensors to binary file. Format: [magic][n][for each: ndim, shape[], data[]]
int nt_save(const char* path, nt_tensor** params, int n_params);

// Load N tensors from binary file. Returns array of tensors (caller frees each).
// Sets *n_params to number loaded. Returns NULL on failure.
nt_tensor** nt_load(const char* path, int* n_params);

// ═══════════════════════════════════════════════════════════════════════════════
// NOTORCH HEBBIAN — runtime microlearning without backward pass
// ═══════════════════════════════════════════════════════════════════════════════

// Update low-rank delta matrices from experience (Hebbian-style)
// A: [in_dim × rank], B: [rank × out_dim]
// x: input, dy: output gradient proxy, signal: teaching signal
void nt_hebbian_step(float* A, float* B, int out_dim, int in_dim, int rank,
                     const float* x, const float* dy, float signal,
                     float lr, float decay);

// ═══════════════════════════════════════════════════════════════════════════════
// NOTORCH LoRA — low-rank adapters on a frozen base weight
// ═══════════════════════════════════════════════════════════════════════════════
//
// Classic LoRA: y = W_frozen @ x + (alpha/rank) * B @ (A @ x).
// A : [rank, in_dim] — kaiming_uniform_(fan_in=in_dim) init, trainable
// B : [out_dim, rank] — zeros init, trainable
// W : [out_dim, in_dim] — frozen base weight, registered separately via
//                         nt_tape_param_frozen() so it does not consume a
//                         Chuck optimizer slot.
//
// LoRA pair owns persistent A,B tensors on the heap. The trainer's per-step
// loop calls nt_lora_forward() which registers A,B into THAT step's tape via
// nt_tape_param() (allocating Chuck slots ONLY for A,B — clean indexing).
// Chuck step then advances A,B's optimizer state correctly while base entries
// are skipped (they have no Chuck slots).

typedef struct {
    nt_tensor* A;          // [rank, in_dim] persistent, trainable
    nt_tensor* B;          // [out_dim, rank] persistent, trainable
    int        rank;
    float      alpha;
    float      scaling;    // alpha / rank
    int        in_dim;
    int        out_dim;
} nt_lora_pair;

// Allocate persistent A, B; init A ~ kaiming_uniform_(fan_in=in_dim), B = 0.
// Returns 0 on success, -1 on alloc fail.
int  nt_lora_init(nt_lora_pair* lora, int in_dim, int out_dim, int rank, float alpha);

// Free persistent A, B. Call once at trainer shutdown.
void nt_lora_free(nt_lora_pair* lora);

// Per-step forward: registers persistent A,B as trainable into the active tape
// (via nt_tape_param), then composes
//     y = nt_seq_linear(w_idx, x_idx, T) + scaling * nt_seq_linear(b_tape_idx,
//                                              nt_seq_linear(a_tape_idx, x_idx, T), T)
// Returns the tape entry index of y (final sum). Must be called inside an
// active nt_tape_start()/nt_tape_clear() pair. -1 on failure.
int  nt_lora_forward(int w_idx, nt_lora_pair* lora, int x_idx, int T);

// Single-artifact save: writes ALL targets × all layers into one file.
// `pairs` is flat-indexed [layer * num_targets + target_idx].
// Calls nt_tensor_ensure_cpu(A,B) before reading host buffers (GPU-safe).
// Returns 0 on success, -1 on I/O / format fail.
//
// File format:
//   [u32 magic 0x4C4F5241 'LORA'][u32 version=1]
//   [u32 num_targets][per-target: u8 namelen, name bytes]
//   [u32 num_layers][u32 rank][u32 alpha_int][u32 in_dim][u32 out_dim]
//   [for each L in [0,num_layers): for each T in [0,num_targets):
//       A floats (rank × in_dim), B floats (out_dim × rank)]
int  nt_lora_save(const nt_lora_pair* pairs, int num_layers, int num_targets,
                  const char* const* target_names, const char* path);

// Single-artifact load. Caller pre-allocates pairs (init'd via nt_lora_init).
// Verifies magic/version/dims/rank/alpha and target_names against caller's,
// then reads A,B into caller's persistent tensors. -1 on mismatch / I/O fail.
int  nt_lora_load(nt_lora_pair* pairs, int num_layers, int num_targets,
                  const char* const* target_names, const char* path);

// Merge LoRA delta into a CPU float buffer:
//     W_dst[i,j] = W_frozen[i,j] + scaling * sum_k B[i,k] * A[k,j]
// Calls nt_tensor_ensure_cpu(lora->A,B) internally. W_frozen and W_dst may
// alias for in-place merge. Layout: row-major [out_dim, in_dim].
void nt_lora_merge_into(float* W_dst, const float* W_frozen,
                        const nt_lora_pair* lora, int in_dim, int out_dim);

// ═══════════════════════════════════════════════════════════════════════════════
// UTILITIES
// ═════���═════════════════════════════════════════════════════════════════════════

// Count total parameters across N tensors
long nt_count_params(nt_tensor** params, int n);

// Print parameter summary
void nt_print_params(nt_tensor** params, int n, const char** names);

// Seed RNG
void nt_seed(uint64_t seed);

// Explicitly owned sampling stream: PCG32 XSH-RR, fixed sequence 54.
// All 64-bit seeds and states are valid; copy *state to snapshot the stream.
// These functions are independent of nt_seed(), Chuck, and libc rand().
// NULL is a no-op for seed and returns zero for u32/uniform.
void nt_rng_seed(uint64_t* state, uint64_t seed);
uint32_t nt_rng_u32(uint64_t* state);
// One word, upper 24 bits scaled to an exactly representable float in [0,1).
float nt_rng_uniform(uint64_t* state);
// Unbiased integer in [0,bound), using one or more words. bound must be > 0.
// Checked samplers return 0 on success, -1 on error, preserving state/output
// on error. Output storage must not overlap input/state storage.
int nt_rng_index(uint64_t* state, uint32_t bound, uint32_t* out);
// Weights are finite and nonnegative with at least one positive entry;
// n and finite temperature must be positive, and finite draw is in [0,1).
// Uses weight^(1/temperature), double accumulation, and strict CDF selection.
// All sampling is allocation-free; weights are borrowed and never modified.
int nt_categorical_index(const float* weights, int n, float temperature,
                         double draw, int* out);
// Consumes one full 32-bit word divided by 2^32, including singleton support.
int nt_rng_categorical(uint64_t* state, const float* weights, int n,
                       float temperature, int* out);

// Stateless numerical values. Inputs are borrowed finite CPU float buffers;
// outputs must be disjoint from all inputs and have the documented capacity.
// No function allocates, retains pointers, or reads/modifies the global tape.
// Return 0 on success, -1 for invalid arguments or nonfinite arithmetic.
// Treat output as unpublished scratch: discard it on any failure (arithmetic
// failure may leave a partial result). Inputs are never modified.
// Every vector/matrix/output length is positive and <= NT_MAX_ELEMENTS.
// W is row-major [rows, cols]; accumulate each row starting with its bias.
int nt_linear_values(const float* w, const float* b, const float* x,
                     int rows, int cols, float* out); // out[rows]
// Vector-Jacobian product, packed as [dW(rows*cols), db(rows), dx(cols)].
int nt_linear_vjp_values(const float* w, const float* x, const float* dy,
                         int rows, int cols, float* out);
int nt_tanh_values(const float* x, int n, float* out); // out[n]
// y is the saved activation, within [-1,1]; out = dy * (1-y*y).
int nt_tanh_vjp_values(const float* y, const float* dy, int n, float* out);
// out[n+1] = [mean((pred-target)^2), 2*(pred-target)/n ...].
int nt_mse_grad_values(const float* pred, const float* target, int n, float* out);
// Functional SGD, out[n] = params - lr*grad; finite lr >= 0.
int nt_sgd_values(const float* params, const float* grad, int n,
                  float lr, float* out);
// Owned standard normals: two PCG32 words per value, Box-Muller cosine branch,
// no spare cache. State commits only after success; same scratch-output rule.
// u1=(word1+1)/4294967297, u2=word2/4294967296 (computed in double).
int nt_rng_normal_values(uint64_t* state, int n, float* out);

// Borrowed-buffer parliament arithmetic. Lifecycle, rewards, clocks and RNG
// belong to the caller. No allocation, retained pointers, tape or optimizer use.
// Return 0 on success, -1 on invalid input/nonfinite arithmetic. Unlike the
// scratch-output values APIs above, failure preserves EVERY output byte.
// Output capacity is given below; overlap with any input is rejected.
#define NT_PARLIAMENT_MAX_EXPERTS 16
#define NT_PARLIAMENT_MAX_RANK 16
// E is in [1,16], min_experts in [1,E], old consensus finite in [0,1].
// Inputs have E finite entries; alive entries are exactly 0 or 1.
// vote = vote_dot + resonance (resonance is already scaled by the caller).
// c' = .9*c + .1*min(1,sqrt(var(vote)+1e-8)/(abs(mean(vote))+1)).
// k = clamp(floor(n_alive*(1-c')), min_experts, n_alive). Top-k ties choose
// the lower slot. Selected votes receive softmax; dead/unelected gates are 0.
// out[E+2] = [gates[E], c', k]. Fewer than min_experts alive returns zero
// gates, unchanged consensus and k=0. nt_linear_values supplies vote dots.
int nt_parliament_elect_values(const float* vote_dot, const float* resonance,
                               const float* alive, int experts, int min_experts,
                               float consensus, float* out);
// A[E,D,R], B[E,R,D], gates[E], x[D]; E in [1,16], R in [1,16].
// Each matrix length <= NT_MAX_ELEMENTS. Gates are finite and nonnegative.
// out[D] = x + alpha*sum_e(gate[e]*A_e@(B_e@x)), alpha finite.
// x must be finite. A/B are read and checked only for nonzero gates when
// alpha != 0: disabled experts and alpha=0 are true numerical no-ops.
int nt_parliament_inject_values(const float* a, const float* b,
                                const float* gates, const float* x,
                                int experts, int dim, int rank,
                                float alpha, float* out);
// One square DoE/Oja expert: A[D,R], B[R,D], x[D], dy[D]. R in [1,16],
// cursor in [0,R), window in [1,R], lr finite >=0, signal finite. Caller
// supplies window standard-normal samples and owns EACH expert's cursor.
// u_j = dot(B[(cursor+j)%R],dy) + .01*noise[j], eta=lr*clamp(signal,-2,2).
// A_ir += eta*u*(x_i-u*A_ir); B_ri += eta*u*(dy_i-u*B_ri).
// Other rank components stay identical. out[2*D*R+1] = [A',B',next_cursor],
// length <= NT_MAX_ELEMENTS. |signal|<1e-8 copies inputs/cursor unchanged.
// This is the explicit Oja equation, separate from nt_hebbian_step's rule.
int nt_oja_values(const float* a, const float* b, const float* x,
                   const float* dy, const float* noise, int dim, int rank,
                   int cursor, int window, float lr, float signal, float* out);

#ifdef __cplusplus
}
#endif

#endif // NOTORCH_H
