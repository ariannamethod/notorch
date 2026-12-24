/* CPU tape access for python/notorch_train.py. Only C knows the layout of
 * nt_tape, nt_tensor and optimizer slots. Python receives copies of values. */
#include "notorch.h"
#include <limits.h>
#include <stdatomic.h>
#include <string.h>

static atomic_flag in_use = ATOMIC_FLAG_INIT;
static uint32_t previous_noise;
static int previous_mode;

int nt_py_begin(void) {
    if (atomic_flag_test_and_set(&in_use)) return -1;
    nt_tape *t = nt_tape_get();
    if (nt_get_gpu_mode() || t->active || t->count || t->n_params) goto busy;
    /* nt_tape_clear preserves moments owned by the previous trainer. */
    for (int i = 0; i < NT_TAPE_MAX_PARAMS; ++i)
        if (t->adam[i].m || t->adam[i].v || t->adam[i].acc_grad) goto busy;
    previous_noise = nt_chuck_rng_get();
    previous_mode = nt_is_training();
    nt_chuck_rng_set(UINT32_C(2463534242));
    nt_train_mode(1);
    nt_tape_start();
    return 0;
busy:
    atomic_flag_clear(&in_use);
    return -1;
}

void nt_py_end(void) {
    nt_tape_destroy();
    nt_train_mode(previous_mode);
    nt_chuck_rng_set(previous_noise);
    atomic_flag_clear(&in_use);
}

/* Parameters form a fixed prefix, in Adam slot order, for the entire run. */
int nt_py_param(int rows, int cols, int decay) {
    nt_tape *t = nt_tape_get();
    if (!t->active || t->count != t->n_params || t->n_params >= NT_TAPE_MAX_PARAMS)
        return -1;
    nt_tensor *p = cols ? nt_tensor_new2d(rows, cols) : nt_tensor_new(rows);
    if (!p) return -1;
    if (cols) nt_tensor_xavier(p, cols, rows);
    else nt_tensor_fill(p, 1.0f);
    int i = nt_tape_param(p);
    nt_tensor_free(p);
    if (i < 0 || !t->adam[i].m || !t->adam[i].v) return -1;
    if (!decay) nt_tape_no_decay(i);
    return i;
}

void nt_py_rewind(void) {
    nt_tape *t = nt_tape_get();
    nt_tensor *p[NT_TAPE_MAX_PARAMS];
    int no_decay[NT_TAPE_MAX_PARAMS];
    int count = t->n_params;
    for (int i = 0; i < count; ++i) {
        p[i] = nt_tensor_ref(t->entries[i].output);
        no_decay[i] = t->entries[i].no_decay;
    }
    nt_tape_start();
    for (int i = 0; i < count; ++i) {
        int entry = nt_tape_param(p[i]);
        if (no_decay[i]) nt_tape_no_decay(entry);
        nt_tensor_free(p[i]);
    }
}

int nt_py_tokens(const int *ids, int n, int vocab) {
    if (!ids || n < 1 || vocab < 1 || vocab > (1 << 24)) return -1;
    nt_tensor *x = nt_tensor_new(n);
    if (!x) return -1;
    for (int i = 0; i < n; ++i) {
        if (ids[i] < 0 || ids[i] >= vocab) { nt_tensor_free(x); return -1; }
        x->data[i] = (float)ids[i];
    }
    int entry = nt_tape_record(x, NT_OP_NONE, -1, -1, 0);
    nt_tensor_free(x);
    return entry;
}

/* A borrowed pointer, valid only until rewind/end. 0 = value, 1 = gradient,
 * 2/3 = the two Adam moments. Check the requested element count on this side. */
float *nt_py_buffer(int i, int field, int n) {
    nt_tape *t = nt_tape_get();
    if (i < 0 || i >= t->count) return NULL;
    nt_tape_entry *e = &t->entries[i];
    nt_tensor *x = NULL;
    if (field == 0) x = e->output;
    else if (field == 1) x = e->grad;
    else if (e->slot >= 0 && e->slot < t->n_params && e->is_param) {
        if (field == 2) x = t->adam[e->slot].m;
        if (field == 3) x = t->adam[e->slot].v;
    }
    return x && x->len == n ? x->data : NULL;
}

int nt_py_time(int i, int set_to) {
    nt_tape *t = nt_tape_get();
    if (i < 0 || i >= t->n_params || t->entries[i].slot != i) return -1;
    if (set_to >= 0) t->adam[i].t = set_to;
    return t->adam[i].t;
}

/* Version 1, same-build checkpoints. Only fixed-width, pointer-free state
 * crosses this boundary. Fail the build if the native record sizes change. */
_Static_assert(sizeof(nt_chuck_state) == 112, "update Python Chuck codec");
_Static_assert(sizeof(nt_chuck_param_state) == 84, "update Python Chuck codec");

int nt_py_chuck_state(unsigned char *bytes, int size, int restore) {
    nt_tape *t = nt_tape_get();
    nt_chuck_state *s = &t->chuck;
    uint32_t noise = nt_chuck_rng_get();
    size_t local = t->n_params * sizeof(t->chuck_params[0]);
    int expected = (int)(sizeof(noise) + sizeof(*s) + local);
    if (!bytes) return expected;
    if (size != expected) return -1;
    if (!restore) {
        memcpy(bytes, &noise, sizeof(noise));
        memcpy(bytes + sizeof(noise), s, sizeof(*s));
        memcpy(bytes + sizeof(noise) + sizeof(*s), t->chuck_params, local);
        return 0;
    }
    /* Fresh contexts only. Reuse the core's history and slot validation
     * before accepting the noise stream or installing any model weights. */
    if (s->initialized || t->count != t->n_params) return -1;
    memcpy(&noise, bytes, sizeof(noise));
    memcpy(s, bytes + sizeof(noise), sizeof(*s));
    memcpy(t->chuck_params, bytes + sizeof(noise) + sizeof(*s), local);
    nt_chuck_observation obs;
    if (!noise || s->initialized != 1 || s->global_step < 1 ||
        s->stag == INT_MAX || s->macro_stag == INT_MAX ||
        s->dampen < NT_CHUCK_DAMP_LO || s->dampen > NT_CHUCK_DAMP_HI ||
        s->lr_scale < NT_CHUCK_LR_SCALE_LO || s->lr_scale > NT_CHUCK_LR_SCALE_HI ||
        s->noise < 0 || s->noise > NT_CHUCK_NOISE_HI ||
        nt_tape_chuck_observe(0.0f, &obs) != NT_CHUCK_OK) {
        memset(s, 0, sizeof(*s));
        memset(t->chuck_params, 0, local);
        return -1;
    }
    return nt_chuck_rng_set(noise);
}
