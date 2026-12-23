/* gguf_layout.c — print the layout the C side actually has, so a binding can
 * be checked against it instead of against a guess. A ctypes Structure whose
 * offsets have drifted reads neighbouring fields and reports them as data,
 * which is the kind of wrong that looks right.
 *
 * Every field of every struct the binding mirrors is printed, not a selection:
 * the selection this replaces left out gguf_file.path, and the binding lost that
 * field without any listed offset moving. test_binding.py checks the two field
 * lists against each other in both directions, then every offset and size.
 *
 * Build and run: make test_python (part of make test)
 */
#include "gguf.h"
#include <stddef.h>
#include <stdio.h>

#define SIZE(s, label)    printf("%s %zu\n", label, sizeof(s))
#define FIELD(s, label, f) printf("%s.%s %zu\n", label, #f, offsetof(s, f))

int main(void) {
    SIZE(gguf_tensor_info, "tensor_info");
    FIELD(gguf_tensor_info, "tensor_info", name);
    FIELD(gguf_tensor_info, "tensor_info", ndim);
    FIELD(gguf_tensor_info, "tensor_info", shape);
    FIELD(gguf_tensor_info, "tensor_info", dtype);
    FIELD(gguf_tensor_info, "tensor_info", offset);
    FIELD(gguf_tensor_info, "tensor_info", n_elements);

    SIZE(gguf_kv, "kv");
    FIELD(gguf_kv, "kv", key);
    FIELD(gguf_kv, "kv", type);
    FIELD(gguf_kv, "kv", val);

    SIZE(gguf_file, "file");
    FIELD(gguf_file, "file", version);
    FIELD(gguf_file, "file", n_tensors);
    FIELD(gguf_file, "file", n_kv);
    FIELD(gguf_file, "file", kv);
    FIELD(gguf_file, "file", n_kv_parsed);
    FIELD(gguf_file, "file", tensors);
    FIELD(gguf_file, "file", kv_end);
    FIELD(gguf_file, "file", data);
    FIELD(gguf_file, "file", data_offset);
    FIELD(gguf_file, "file", data_size);
    FIELD(gguf_file, "file", map_base);
    FIELD(gguf_file, "file", map_len);
    FIELD(gguf_file, "file", n_layers);
    FIELD(gguf_file, "file", n_heads);
    FIELD(gguf_file, "file", n_kv_heads);
    FIELD(gguf_file, "file", embed_dim);
    FIELD(gguf_file, "file", ffn_dim);
    FIELD(gguf_file, "file", vocab_size);
    FIELD(gguf_file, "file", ctx_len);
    FIELD(gguf_file, "file", rope_freq_base);
    FIELD(gguf_file, "file", rms_eps);
    FIELD(gguf_file, "file", arch);
    FIELD(gguf_file, "file", path);
    FIELD(gguf_file, "file", kv_long_key);
    return 0;
}
