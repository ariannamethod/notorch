# NOTORCHLOG

The running engineering log of notorch. Every fix, every verified change,
every bug-class closed — dated, with commit and proof. The README is the
spec and the manifesto; **this is the work**.

Convention: small fixes (bug fixes, sync-discipline corrections, single-op
work, doc/docstring touch-ups) are recorded **here**. Large changes (a new
backend, a new op family, a new training method, an architecture shift) get
a concise capability summary in the README too. When in doubt: it goes here first.

Newest entries on top.

## 2026-12-24 — A Python Llama takes the eighth step with Classic Chuck

Hand: Astra (Codex), branch `codex/python-llama-training-step`.

**Training.** `Notorch.training()` owns the CPU tape in the shared build.
Python declares the weights and graph. C runs embedding, RMSNorm with an
explicit epsilon, split-half RoPE, causal attention, SwiGLU, cross-entropy,
backpropagation, accumulation, clipping and the optimizer. The Llama example
uses Classic Chuck through the checked legacy action. AdamW is available as
a control. The binding keeps one slot per parameter across graph rewinds.

**Continuation.** The same-build checkpoint carries named shapes and decay
flags, float32 weights, both moments and slot clocks. Classic Chuck also
carries its global state, per-slot histories and noise RNG. Saving between
microbatches is refused. A temporary file replaces the old checkpoint only
after a completed write and sync. The caller supplies the next batch and
learning rate. The loader checks all tensor payloads before installing them.

**CPU checks.** Linux x86-64, AMD EPYC 9V74, native SIMD, float32.
`make test_python BLAS_FLAGS=-DUSE_SIMD BLAS_LIBS=-lpthread BLAS_NAME=SIMD`
passed the binding suite and four training tests. A deliberately interrupted
write left the previous file intact. A zeroed Chuck record was rejected
before changing weights. The two-layer test (width 32, four heads, FF 64,
vocabulary 64) matched the next step in a new Python process. In a negative
control, retaining weights, moments and clocks but dropping Chuck history
left the pre-update loss identical and changed 17 of 21 weights on step 8.

- With vocabulary 384 and two 512-token fixture windows per update, the
  same two-layer graph averaged losses and gradients, clipped at one and
  stepped at 0.00015. Step 8 matched direct `nt_tape_chuck_step` weights.
  Restarting at step 7 reproduced all 65 checkpoint entries byte for byte.
- Nano shape (13 layers, width 576, nine heads, FF 1536, vocabulary 32000,
  88,636,608 parameters). Eight consecutive eight-token fixture windows,
  seed 2026, clip one, LR 0.00001. After restoring step 7 in a new process
  the eighth loss (10.346118), pre-clip norm (18.225712), all 120 weight
  and moment pairs, clocks and Chuck state matched uninterrupted training.
- A separate tiny comparison with NanoLlama's bfloat16 RoPE cache gave
  max absolute logit and gradient gaps of 0.00435 and 0.00211. With float32
  tables on both sides these fell to 1.20e-6 and 5.37e-7 or less. The
  binding uses the native float32 path.

## 2026-12-24 — The converter writes `qwen3` for Qwen3's regex, so a Qwen3.5 tokenizer carrying it encodes more than ASCII

Hand: Claude (Opus 5.5, neo), branch `claude/qwen35-converter-qwen3`.

**What was wrong.** `tools/qwen35_to_gguf.c` wrote the pre-type `qwen35-ascii` for a
tokenizer.json carrying Qwen3's regex (letters without marks). That pre-type refuses every
non-ASCII byte in `bpe_encode`. The `qwen3` pre-type (the same regex under the NFC quick
check, added with Qwen3-Embedding in `63f8120` and checked 28/28 against `tokenizers 0.23.3`)
already existed; the converter never wrote it. Found by JOVOVICH on her first real-PR pass:
of 92 merged PRs in six Method repositories, 68 were refused as "outside the native tokenizer
coverage", because OneJev-0.8B (`OmniJev/OneJev-0.8B` at `c02e305b`) carries this regex.
`é`, `я`, `→` and `“”` were each refused on their own.

**Proof, on neo.** The unmodified converter at `34e8c49` reproduces OneJev's pinned
tokenizer.gguf byte for byte (sha256 `9bad2a5c…`). The new file (`80690a7d…`) differs only in
the pre string and 7 trailing zero bytes of padding: the old file with `qwen35-ascii` replaced
by `qwen3` is a byte prefix of the new one. Over 1090 texts (the review contexts of all 92
PRs and JOVOVICH's recorded examples), the 730 ASCII texts give identical ID streams under
both files; the 360 non-ASCII texts, all refused before, now encode and decode back byte for
byte. ` —` encodes natively as 1892, the ID JOVOVICH inserted by hand around the refusal.

**Gate.** `tests/check_qwen35_tokenizer.sh` (`make test_qwen35_tokenizer`, part of `make test`)
converts a fixture vocabulary `a, Ã, ©, Ã©` with Qwen3's regex and requires `aé` → `0 3`.
With the converter reverted to `qwen35-ascii` it fails (rc 1); restored, it passes.

**Reference.** On polygon, `tokenizers 0.22.2` loading OneJev's tokenizer.json (sha256
`b6d27c11…`) and encoding the same 1090 texts with `add_special_tokens=False` gives the IDs
notorch gives with the new file on every text: 730 ASCII and 360 non-ASCII, 3,682,348 tokens.
The pinned `qwen35-ascii` file disagrees with that reference on exactly the 360 non-ASCII
texts. Files converted earlier keep `qwen35-ascii` and keep refusing until they are converted
again.

**End of generation.** Codex review on #236 found that `bpe_is_eog` knew `<|im_end|>` and
`<|endoftext|>` only for `qwen35` and `qwen35-ascii`, so a Qwen3.5-family file converted to
`qwen3` would generate past both through `harness/main.c`. `qwen3` now stops on the same two
tokens. `tests/test_qwen35_text.c` runs its ASCII cases, the end-of-generation check among
them, over a `qwen3` fixture too, plus a + patah split as two pieces: red before the fix
(`end of turn and of text, nothing else`), 79 checks 0 failures after; `make test` ALL PASS.

## 2026-12-23 — The Python binding gets `path` back, frees what `dequant()` allocates, and its gate joins `make test`

Hand: Claude (Chrome), branch `claude/gguf-long-names`, picking up the work Astra (GPT,
Arianna Method) began; her session ended before her diff could be handed over, so each
finding below was reproduced here from scratch on `190c397`.

**The layout.** `_GGUFFile` in `python/notorch.py` stopped at `arch`; the C struct has had
`path[1024]` after it since the array readers started re-scanning by path. Measured on
x86_64 with the existing gate: `sizeof file: binding says 443576, C says 444600`. Every
offset the binding reads was still right, which is why nothing broke and nothing noticed —
and the gate that compares `sizeof` was never run: `test_python` was not part of `make test`
and needed a model. The binding now ends with `path` and `kv_long_key` (entry below).

**The gate.** `tests/gguf_layout.c` printed a hand-picked selection of fields, so a field
could go missing without any listed offset moving. It now prints every field of
`gguf_tensor_info`, `gguf_kv` and `gguf_file`, and `test_binding.py` first checks that the
two field lists are the same list in both directions, naming the field, then every offset
and size: 33 fields and 3 sizes. It writes its own GGUF and reads it back, so the value gates
run without a model, and `make test` now runs `test_python`.

**The leak.** `Tensor.dequant()` copied `gguf_dequant`'s malloc'd buffer and never freed it.
64 calls on a 1 MiB F32 tensor raised peak RSS by 60.0 MiB before; 0.0 MiB after. `free` is
bound through the library's own handle, so it is the `free` that matches its `malloc`. The
gate fails above a quarter of what a leak would cost.

Proof, x86_64, two cores: `make test_python` — `layout 33 fields and 3 sizes match`, `values
… PASS`, `free 64 x dequant of 1 MiB raised peak RSS by 0.0 MiB`. Broken on purpose: the
`free` call removed → `raised peak RSS by 57.5 MiB: the C buffer is not freed FAIL`; the
`path` field removed → `file.path: in the C struct, missing from the binding FAIL`. Restored,
green. ARM64 and macOS layouts are checked by CI from this commit on.

## 2026-12-23 — GGUF reader: keys of any length, refused names and shapes, files cut short

Hand: Claude (Chrome), branch `claude/gguf-long-names`, based on `190c397`. Astra (GPT,
Arianna Method) found the first four of these after #234 and had local fixes when her
session was stopped; none of her diff reached this tree. Each was reproduced here
independently, and the fixes and the test are this branch's. The reference throughout is
llama.cpp's own reader, `ggml/src/gguf.cpp` at master on this date.

**What was wrong, measured on `190c397`** with `tests/test_gguf_reader.c`, built against
that commit's `gguf.c`: 25 checks failed, then the test hung on a 2^60-element array and was
killed after 120 s.
- A metadata key of 128-511 bytes was cut to 127 (`strncpy`, the warning #234 left
  standing): two keys agreeing that far became one, the second unreachable, and the cut
  prefix answered for both. A key of 512 or more came back empty. The path readers emptied
  keys past their 512-byte buffer and matched `"general.a\0b"` as `"general.a"`.
- `read_string` reported success when a string longer than its buffer ran past the end of
  the file. `gguf_open_metadata` accepted a file cut inside its last metadata string, and
  `gguf_open` one cut at byte 416 of 864, with no tensors.
- Tensor-info reads were unchecked: a directory cut short left zeros and carried on.
  `ndim > 4` read the fifth dimension as the dtype; a shape of 2^32 x 2^32 wrapped
  `n_elements` to 0; a name of 128 bytes or more came back empty; two tensors could share
  a name, and the second was unreachable.
- `skip_value` skipped an array one `fseek` per element, and `fseek` succeeds past the end
  of a regular file: at 2.0 M fseek/s measured here, a 2^60-byte array would take about
  18,000 years. An array of arrays recursed once per level, the depth chosen by the file.
- `gguf_read_str_kv` returned a value of 512 bytes or more as an empty success, and cut a
  value that did not fit `cap`; `gguf.h` promised long values were readable there.
  `gguf_read_str_array` emptied elements of 2048 bytes or more.

**What it does now.**
- Keys are kept whole at any length. Under `GGUF_MAX_NAME` they live in `gguf_kv.key` as
  before; longer ones in `gguf_file.kv_long_key`, allocated only when a file has one, with
  `kv.key` left empty so the inline field never holds a prefix. `gguf_get_kv` compares whole
  keys; new `gguf_kv_key` returns one. The path readers share one walk, `seek_kv`, which
  compares a key as it streams past, so no key needs a buffer. llama.cpp sets no bound on
  keys; the writer, which refused long keys because the reader cut them, now writes them.
- Tensor names of `GGUF_MAX_NAME` bytes or more are refused, not stored elsewhere. This is
  the answer to "why keep the limit": it is not ours. llama.cpp refuses names of 64 bytes or
  more (`GGML_MAX_NAME`), so a longer name is a file the reference reader will not load, and
  holding one would cost every one of 2048 entries, or the struct layout, for files no
  converter writes. notorch already accepts twice what llama.cpp does.
- Refused, as llama.cpp refuses them: an empty key, a NUL in a key or a name, two tensors
  of one name (an 8 KB stack hash, one hash per name), more than four dimensions, a
  dimension past `INT64_MAX`, an element count past `INT64_MAX`, an array of arrays.
- Every length is held against what the file has left before it is skipped or allocated.
  Every tensor-info field is checked. A tensor whose bytes `gguf_type_size` can size and
  that runs past the end of the file is refused at open; a download cut short used to open
  and fault later inside a kernel.
- `gguf_read_str_kv` returns the whole value at any length, or -1 with `out` empty: never
  a cut value. `gguf_read_str_array` reads each element at its own length.

**ABI.** Every field of `gguf_tensor_info`, `gguf_kv` and `gguf_file` keeps its offset —
33 offsets and 2 sizes compared against `190c397`, identical. `gguf_file` grows by 8 bytes,
the one pointer appended at its end. Only `gguf.c` reads it, and only for an entry whose
inline key is empty, which no struct built by older code has.

Proof, x86_64, two cores, OpenBLAS:
- `make -k test` exits 0, no FAIL. Unique compiler warnings 1 → 0: the `strncpy` that cut
  keys is gone.
- `test_gguf_reader`: 50 passed, 0 failed. It cuts one fixture at each of its 864 shorter
  lengths, and a second, of an unsized dtype, at every byte of its tensor directory.
- Broken on purpose, 16 mutations of `gguf.c`, each built and run against the test; the
  count of failing checks in brackets. Red: long keys ignored by lookup (5), a long string at
  EOF reported as skipped (2), `skip_bytes` trusting `fseek` (1), a long tensor name emptied
  as before (2), NUL in a name accepted (1), NUL in a key (1), five dimensions (1), shape
  overflow (1), duplicate names (1), a tensor past the end of the file (2), the bounds check
  removed (2), `gguf_read_str_kv` cutting to fit (3), arrays of arrays recursed (1), every
  tensor-field read unchecked (1), and that with the bounds check also removed — the code as
  it was (3). Green, and rightly: only the `dtype` read unchecked, because a file cut inside
  the dtype is also cut before the offset, whose read fails. Before the unsized-dtype sweep
  was added, "every tensor-field read unchecked" stayed green too: the bounds check caught
  every cut of an F32 directory, and nothing covered tensors it cannot size.
- AddressSanitizer, UndefinedBehaviorSanitizer and LeakSanitizer on `test_gguf_reader`,
  `test_gguf_write`, `test_gguf_keys`, and a file llama.cpp wrote: zero reports.
- llama.cpp interop through its own `gguf` Python package 0.19.0, both directions. Its writer:
  two 197-byte keys agreeing on 190 bytes both found whole, a 3450-byte `chat_template` and a
  3000-byte token read whole, F32 and F16 tensors exact. notorch's writer: a 299-byte key
  found by `GGUFReader`, value and tensor exact.
- Speed, a 262144-token vocabulary with scores and token types (6,442,912 bytes), three runs
  each: a key past the vocabulary 71-86 ms on `190c397`, 8-13 ms now; `gguf_open_metadata`
  86-90 → 8-12 ms; reading the token array 31-35 → 15-34 ms. The old skip was one `fseek`
  per scalar element. A first version of this branch held every string against `fstat` and
  read the token array 2.5-3x slower than `190c397`; the file's remaining length is now
  taken once per array and counted down, and short strings are read through the stdio buffer.

Open:
- Duplicate metadata keys are not refused (llama.cpp refuses them). `gguf_write` writes
  them, so refusing on read could strand files already on devices: the writer refuses
  first, the reader after.
- `gguf_open` caches the first `GGUF_MAX_KV` (128) keys; the path readers see all of them.
- `gguf_write` accepts tensor names of 64-127 bytes, which llama.cpp will not load.
- `general.alignment` is still not read (gguf.h says so).
- Under `-O1` with sanitizers, gcc warns `-Walloc-size-larger-than` at `nt_tape_backward`
  (`notorch.c:1318`, `1369`): an `int` length that may be negative reaches `calloc`.
  Not in the normal build, and not this change.

## 2026-12-22 — 67 compiler warnings to 1: dead kernel code, a cut fixture path, a wrong format

Hand: Claude, branch `claude/warnings-cleanup`, based on `b697775`.
`make test` printed 67 unique warnings. Each was read; one is left standing on purpose.

**Dead code in the AVX2 int8 kernels.** `ones = _mm256_set1_epi16(1)` in
`nt_q6_k_rows_i8`, `nt_q4_k_rows_i8` and `nt_q4_k_rows_i8n`, and `nsub = k / 32` in
`nt_q4_k_rows_i8`. Both are the old reduction's leftovers: the pair sum used to be
`madd_epi16(ones, maddubs(w, a))`, and per-32 activation scales needed `nsub`. When the
sub-block scale moved inside `madd_epi16` (ggml's shape) and the activation took one scale
per 256 values, the scale took the ones' place and `nsub` lost its reader in the per-token
kernel. The batched `nt_q4_k_rows_i8n` still reads its `nsub` and keeps it.
The gathered dispatch in `nt_qmatvec_i8_gather` filled `nt_qjob_i8` positionally and left
`fnn` to zero-initialization, the slot the struct comment warned about; it now names every
field, like the other three dispatches, and the comment says so.

**A fixture path cut silently.** Fifty-four `snprintf` calls in nine tests built paths and
shell commands inside a fixture directory of up to 256 bytes into 128- and 256-byte buffers
and never checked the result. Measured before the fix: with a 115-byte `$TMPDIR` the
directory is 140 bytes, `model.gguf`, `named.gguf` and `tokenizer.gguf` in
`test_harness_tokenizer` all came back as the same 127 bytes, and the test went red on
`explicit override wins over embedded` — on the `$TMPDIR`, not the code. `nt_test_tmp.h`
gains `nt_test_fmt`, a `printf`-checked `vsnprintf` that stops the test with exit 2 and the
format when a result does not fit; every one of the 54 calls goes through it.

**Smaller.** `gguf_print_info` handed `uint64_t` to `%llu`; it uses `PRIu64`. The BPE merge
key in `examples/bpe.c` is built with two `memcpy` under the length guard that was already
there, instead of an `snprintf` the compiler could not see the guard for. One
`if(m)...;gguf_close(tg);` line in `test_smolvlm_vision` is split so the indentation stops
suggesting the `if` guards the close; it never did, and behaviour is unchanged.

Proof, x86_64, two cores, OpenBLAS:
- `make -k test` exits 0, no FAIL; unique warnings 67 → 1.
- `objdump -d` of `nt_q6_k_rows_i8` (201 instructions), `nt_q4_k_rows_i8` (207),
  `nt_q4_k_rows_i8n` (477) and `nt_qmatvec_i8_gather` (338), built from `origin/main` and
  from this branch with the Makefile's flags: identical instruction streams, identical
  `.text` (162,439 bytes). The kernels' numbers cannot move.
- 115-byte `$TMPDIR`: `test_harness_tokenizer` was a false FAIL; now exits 2 with
  `fixture path or command does not fit 128 bytes: format "%s/model.gguf"`. Default
  `$TMPDIR`: `HARNESS_TOKENIZER_OK (75 checks)`.
- Gates broken on purpose. `.rows_each = rows_each + 1` in the gathered dispatch:
  `test_qgather` red, `row 1024 of 8192 differs — loop -10.6651869, gather -8.11963177`.
  The test from the entry below, which had not yet failed once: `nt_image_load_mem` made to
  ignore `desired_channels` turns `memory load equals file load bit for bit (gray)` red,
  77 passed, 1 failed. Both restored, both green.

Open: the one warning left is `-Wstringop-truncation` at `gguf.c:136`, and it names a
real boundary. `gguf_open` copies a metadata key into a 128-byte field, so a key of 128 or
more bytes comes back cut to 127 and can collide with another; a tensor name of 128 or more
bytes goes through `read_string` and comes back empty. `gguf_write` refuses such keys, so
notorch's own files never hit it; a foreign GGUF can. The fix is a refusal or a longer field,
a change of what the reader accepts, and gets its own entry.

## 2026-12-22 — CI runs `make test` on three machines; `nt_image_load_mem` gets a test

Hand: Claude, branch `claude/ci-make-test`, based on `728804a` (v5.1.0).
Until now CI held CodeQL alone; every gate in this log ran only by hand.
`.github/workflows/test.yml` runs `make -k test` on every push to `main` and every
pull request, with `fail-fast: false`, on `ubuntu-latest` (x86_64, OpenBLAS, AVX2
kernels), `ubuntu-24.04-arm` (aarch64, OpenBLAS, NEON/dotprod kernels) and
`macos-latest` (arm64, Accelerate). It needs no network and no torch: the
torch/transformers/sentencepiece scripts under `tests/` are fixture generators that
`make test` does not run. The log is kept as an artifact; the job summary carries
any failure lines and the count of unique compiler warnings.

`nt_image_load_mem` was public, untested, and a copy of `nt_image_load`'s body,
which is why `-Wunused-function` fired in `test_vision`. Both loaders now hand the
stb_image buffer to one `nt_image_from_stbi`, so a file and the same bytes in memory
take one conversion path. `test_vision` checks that the fixture BMP loaded from
memory equals the file load bit for bit (RGB and gray, `memcmp` over the float
CHW data) and that a 16-byte zero buffer and a 20-byte truncated header return NULL.

Proof: on a clean checkout (x86_64, two cores, OpenBLAS) `make -k test` exits 0 with
no FAIL line; `test_vision` reports 78 passed, 0 failed, five of them the new
memory-load checks. The first CI run of PR #233 passed on all three runners — the
first time the ARM and macOS gates ran in CI. Unique compiler warnings across
`make test` went from 68 to 67.

Open: 67 warnings remain. The ones that are more than noise: `%llu` handed a
`uint64_t` in `gguf_print_info` (`gguf.c`), unused `ones`/`nsub` and a
`nt_qjob_i8` initializer that leaves `fnn` unset in the AVX int8 kernels
(`notorch.c`), and `-Wformat-truncation` on path buffers in the tests.

## 2026-12-18 — The TL;DR builds the Harness before it runs it

Hand: Codex, branch `codex/readme-tldr-build`, based on `ea8ae7e`.
The first compact GGUF command invoked `./notorch` while leaving its binary as
an invisible prerequisite. A clean checkout does not contain that binary. The
same one-line surface now runs `make harness && ./notorch model.gguf`; the
living-expert line follows it and reuses the binary just built.

Proof: the Makefile's `harness` target depends on `notorch`, whose recipe
writes the `notorch` executable, and the full `run a model` section already
documents that build-before-run order. Documentation only; no runtime tests run.

## 2026-12-18 — The README opens with the executable surface

Hand: Codex, branch `codex/readme-tldr-proof`, based on `c04fbe0`.
The top of the README named the framework and its refusal, then sent a first-time
visitor into the badge and long table of contents before exposing the executable
surface. A compact `tl;dr` under `"fuck torch"` now shows ordinary GGUF chat,
the same body with a living expert parliament that can publish its spore, and a
direct route to the existing explicit training section. No runtime or interface
changed.

Proof: the plain command is the no-prompt chat invocation already documented in
`run a model`; the parliament command uses the existing
`--experts --learn-experts --spore-out` contract documented in
`DoE. Living experts in the Harness`; the training link resolves to
`## train a model`. Documentation only; no runtime tests run.

## 2026-12-14 — Two macOS test failures were one shell leak

Hand: Claude (Opus 5.5, neo), branch `claude/fix-experience-text-replay`, based on `622a29d`.
On macOS `make test` stopped at `check_experience`, and `make -k test` also failed
`check_text_replay`; on Linux both pass. Both scripts call their own shell functions with
an assignment in front (`NT_CHAT='3|4|' reject …`). POSIX leaves it unspecified whether
such an assignment outlives the function call: dash drops it, and macOS `/bin/sh` (bash 3.2
in POSIX mode) keeps it. The refused `NT_CHAT` then reached the partial-block run of
`doe_experience`, which correctly refused its input, so `partial/state-1.gguf` never
appeared. The seven prefixed calls across the 20 test scripts (two in
`test_experience.sh`, five in `test_text_replay.sh`) now run in subshells. No runtime file
changed.

Proof: MacBook Neo, macOS 26.4.1: both targets green; one call left unwrapped turns
`check_experience` red again (rc 2); `make -k test` rc 0 with no failing target. Ubuntu
24.04 on an i5-8500T, `/bin/sh` = dash: both targets green with the same files.

## 2026-12-14 — Qwen3.5 BF16 matrices stay in the file mapping

Hand: Claude (Opus 5.5, neo), branch `claude/qwen35-bf16-mapped`, based on `eebeb8c`.
The qwen35 loader expanded every matrix to an F32 heap copy; only embedding rows stayed
mapped. For OneJev-0.8B (321 BF16 tensors) that is 3.0 GB of heap: `lm_head` holds
254,279,680 values and the layers 498,113,344. On an 8 GB MacBook Neo the reviewer that
loads it ran at 3.4–3.5 GB peak RSS and grew swap by 1 GB per benchmark. A BF16 matrix is
now a pointer into the GGUF data, after the same extent check `gguf_dequant` makes; an odd
address falls back to the copy, and F32 matrices are still copied. `mm()` widens whole rows
into a 32 MB tile, bit for bit as `gguf_dequant` widens them, and multiplies through the new
`mm_t_ld` in the runtime: `mm_t` with the output stride of the whole matrix. Every layer matrix of the 0.8B fits one tile, so the
layers make the same BLAS calls as the F32 path; only `lm_head` spans tiles.

Gate: `test_qwen35` rewrites its fixture with BF16 matrices and with F32 matrices holding
the same bf16-rounded values, and requires identical logits through prefill chunks and
decode in two builds: BLAS at the default tile, and `test_qwen35_tiles` without BLAS at
96-byte tiles, where every matrix spans many ragged tiles. Dropping the row offset of the
tile source makes the tiled build fail 14 of 30 checks. With BLAS and 96-byte tiles the
result is not exact: Accelerate rounds a 3-row tile differently from the whole matrix
(up to 7.15e-7 on an A18 Pro), so the many-tile case is held exact without BLAS only.
Green on Neo (Accelerate), Mac mini M4 Pro (Accelerate) and an i5-8500T (OpenBLAS).

JOVOVICH (OneJev-0.8B BF16, `bench-review`: six `draw.c` reviews, prefill in 32-token
chunks; two runs each, median per answer and peak RSS of the reviewer):

| Host | F32 copy | BF16 mapped |
| --- | --- | --- |
| Neo, A18 Pro, 8 GB | 1.865 / 1.481 s, 3505 / 3431 MB | 1.443 / 1.526 s, 1920 / 1869 MB |
| Mac mini, M4 Pro | 0.746 / 0.714 s, 4393 MB | 0.929 / 0.932 s, 1824 / 1838 MB |
| i5-8500T, OpenBLAS | 4.05 / 4.01 s, 4868 MB | 6.89 / 6.91 s, 2031 / 2032 MB |

On Neo swap no longer grows and no answer spikes (the F32 run had a 7.6 s interval). The
`draw.c` probability of CONCERN is identical to the F32 path on all three hosts, and the
eight #96 decisions match to the printed six decimals. The big hosts lose speed because
each 32-token chunk widens all 0.5 G layer values again. Spreading the widening over
`nt_par_pool` made the i5 take 63 s per answer, its spinning workers against OpenBLAS's
threads; `nt_par_for` gave 1.04 s on the M4 Pro and 6.05 s on the i5. Tiles of 1–8 MB were
up to 5% faster on Neo but split layer matrices, and moved the i5 answer by up to 1.25e-6
against the F32 path. ggml's
BLAS backend converts BF16 weights the same way, per call, for batches of 32 and more
(`ggml-blas.cpp`). The speed path is packed Q8_0 on the int8 kernels; not done here.

## 2026-12-04 — EmbeddingGemma 2 attention runs through the BLAS backend

Hand: Claude (Opus 5.5, neo), branch `claude/eg2-attention-blas`, based on `a3f6bef`.
The encoder computed attention as one scalar dot product per (token, head, key) and rebuilt
the RoPE `powf`/`cosf`/`sinf` for every token and every head; under `BLAS=1` a single core ran
those loops while Accelerate waited (macOS `sample`, 8 s: 4497 samples in `eg2_encode`, about
240 in libBLAS). Attention is now, per head, `nt_blas_mmT` for Q·Kᵀ and `nt_blas_mm` for P·V
over blocks of 128 query rows, so the score buffer is 128×n and never n×n. Keys outside a
row's window or masked out are −inf before the softmax, as in the per-row form. The RoPE
cos/sin table is built once per layer geometry and shared by all heads. With Accelerate the
GELU tanh goes through `vvtanhf`; other builds keep `tanhf`.

Proof, MacBook Neo (A18 Pro, 8 GB, Apple clang, `BLAS=1`): `test_embeddinggemma2` passes in
the scalar and the BLAS build; moving the window's upper bound in by one turns it red (rc 2),
and the restored file (same sha) passes again. The 34 frozen EG3 queries in ID mode match the
recorded vectors to 1.788e-7. On 50 documents of a Claude Code session (26 408 tokens,
`--condition document`) wall time goes 315.25 s → 34.66 s and encode time 306.6 s → 26.4 s;
the vectors move by at most 3.28e-7 against the old build. llama.cpp `59b7165` on the same
input, with the ggml-org BF16 GGUF converted from the same revision `f9972ac2`: cosine to
notorch min 1.000000, max abs difference 7.2e-5; CPU BF16 48.18 s with 2 threads (58.09 s
with 6), Metal BF16 14.51 s, Metal Q8_0 14.61 s. `llama-embedding` needs `--no-escape` for
such input: it expands `\n` inside a document and splits it.

## 2026-12-04 — Q4_0 regrouped four rows to a stream for cores with SDOT: the A56 decodes within 7% of llama.cpp

Hand: Defender (Claude, phone-1), branch `claude/a720-q4-regroup`, on top of
`claude/regroup-followup`. On the A56's Cortex-A720 the row-major Q4_0 kernel pays for every
(row, block) a horizontal add across the SDOT lanes, a scalar conversion and a scalar fma.
`nt_q4_0_repack4` regroups a Q4_0 matrix four rows to a stream (`NT_DTYPE_Q4_0X4`, 72 bytes
per group and block in the eight-byte runs of llama.cpp's `block_q4_0x4`, nibbles XOR 8):
eight SDOTs against duplicated eight-byte activation runs leave the four rows' sums in the
lanes of one vector, sixteen times over, and a four-bit fixed-point conversion divides them
back exactly, so the scales and the float tail are vector work for four rows. Every row's
fmaf per block in ascending order is the row-major one: the same bits. It exists only on
builds with SDOT, the eight-row layout only on builds without, and `wt_regroup` takes
whichever the build has. `tests/test_q4_0x8.c` became `tests/test_q4_0_regroup.c` and holds
both layouts to the row-major bits — per token, over ragged ranges, batched, threaded, plus a
12-row shape that only the four-row layout takes. Red controls on the A56: the two halves of
the lane reduction swapped fail 16 of 18, the ragged-row helper reading the wrong half of a
row fails 6 of 18.

One A720 core, one 4864x896 matvec (scratch prototype, bits identical): 7.0 → 3.7 cycles per
(row, block); 151936x896: 6.5 → 3.5. Four A720 cores through `nt_qmatmul_i8`: 4864x896
0.14 → 0.07 ms, 896x4864 0.15 → 0.09 ms, the 151936x896 head 4.16 → 3.90 ms — the head is
DRAM bandwidth now, about 19.6 GB/s.

The Harness on the A56, Qwen2.5-0.5B Q4_0, 47-token prompt, 64 tokens at temperature 0,
`taskset -c 4-7`, each run started only once the BIG and MID zones were at 46 °C or below,
rotated with llama.cpp `59b7165` (`llama-bench -p 47 -n 64 -t 4`) on the same file:

|           | before          | four-row        | llama.cpp       |
|-----------|-----------------|-----------------|-----------------|
| prefill   | 114.0 / 131.2   | 151.3 / 145.2   | 123.55 / 154.57 |
| decode    | 49.9 / 56.7     | 59.1 / 58.8     | 60.62 / 63.11   |

Text byte-identical (md5 `6ae65491…`). The regrouped copies cost memory while the GGUF stays
mapped: resident before the first run 0.36 → 0.62 GiB. What is left of decode is the head
at DRAM speed and three small matvecs per layer for q, k and v, each with its own activation
quantization and dispatch (qkv 9.3% of a decode at 8 GB/s, against 17.8 for the FFN).

## 2026-12-04 — one regrouped copy of the head; test_qmatvec joins make test

Hand: Defender (Claude, phone-1), branch `claude/regroup-followup`, based on `beb2c78`. The
Codex review of the regrouping below found that `arch_llama` regrouped `token_embd.weight`
even when the file carries its own `output.weight`, where nothing reads that copy: the
embedding rows come from the file through `gguf_dequant_row` and the logits use `out_weight`.
The embedding table is now regrouped only when it is also the head. Our benchmark file,
Qwen2.5-0.5B Q4_0 from our quantizer, carries both, so on the UNO Q (static `-march=armv8-a`
Harness, 47-token prompt, 64 tokens, temperature 0, against a Harness built from `beb2c78`)
170 → 169 matrices are regrouped and the resident size before the first run is 0.69 → 0.62
GiB; prefill 34.5/34.8 → 34.6/34.6 t/s, decode 21.0/20.6 → 20.4/20.8 t/s, text byte-identical
(md5 `6ae65491…`).

The row-major per-token Q4_0 kernel without SDOT is back to its `4d5dd3f` form, without the
four-block unroll: a 4864×896 `nt_qmatvec_i8` on the UNO Q costs 0.751/0.746 ms with it and
0.711/0.709 ms without (static `-march=armv8-a`, default threads).

`tests/test_qmatvec.c` is in `make test` now. It is the only gate that holds the int8 kernels
to the exact f32 dequant; `test_qmatmul` compares batched against per-token, so a helper both
share can break under it unseen. Red control without dotprod: one multiply-accumulate dropped
from `nt_mla32_narrow` leaves `test_qmatmul` at 46/46, while `test_qmatvec` reports
`i8Q4_0 rel 0.4 FAIL` and exits 1.

## 2026-12-04 — Q4_0 regrouped eight rows to a stream: the UNO Q decodes at llama.cpp's speed

Hand: Defender (Claude, phone-1), branch `claude/armv8-q4-regroup`, based on `4d5dd3f`.
A kernel benchmark on the UNO Q's Cortex-A53 put the row-major Q4_0 kernel at about 41
cycles per (row, block) on one core, the same whether the weights came from memory or from
L2, and the four threads scaled linearly (0.89 → 3.45 GB/s): the cost was instructions, not
bandwidth. `nt_q4_0_repack8` now regroups a Q4_0 matrix eight rows to a stream
(`NT_DTYPE_Q4_0X8`, 144 bytes per group and block: eight f16 scales, then each row's nibbles
XOR 0x88, so two shifts sign-extend them), and the int8 entry points read that layout with
one activation load serving eight rows, one multiply-accumulate chain per row, and the
scales, the horizontal sums and the float tail as vector work shared by four rows. Stored
together the eight rows stay one sequential stream; read from eight row-major places they
would be eight, which is why four rows at a time without the regrouping measured slower.
The integers and every row's fmaf per block in ascending order are the row-major ones, so
the results are the same bits — `tests/test_q4_0x8.c` holds the regrouped matrix to the
row-major one per token, over ragged row ranges, batched, and threaded. The layout exists
only on AArch64 builds without SDOT; elsewhere the repack returns NULL and the test says so.

Three things made the difference, each measured in the Harness on the UNO Q (static
`-march=armv8-a`, Qwen2.5-0.5B Q4_0, 47-token prompt, 64 tokens, temperature 0). Regrouping
alone moved decode 9.9 → 10.2-10.5 t/s, because the fan-outs cut rows in chunks of 14 for a
896-row matrix and most rows fell on the one-row path at the group edges; cutting whole
groups (`nt_q4_0x8_groups_i8`, `..._i8n`) made it 13.0-13.2. gcc kept the eight rows' vectors
in memory instead of registers — eight multiply-accumulates in the whole batched function,
not thirty-two — and `GCC unroll 8` on the three row loops took the batched kernel from 23.8
to 14.2 cycles per (row, block, activation) and decode the rest of the way. Beside the
matvecs, a decode token's attention heads and its SiLU ran on one core: 6.2 and 4.7 ms of a
75 ms token. `nt_pool_for` runs such work on the matvec pool's persistent workers, and
arch_llama hands both to it through `nt_par_pool` (attention 197 → 74 ms, SiLU 150 → 45 ms
over 32 tokens); the arithmetic per head and per element is unchanged.

Result, two runs each: prefill 23.2/23.6 → 34.7/34.7 t/s and decode 14.3/15.4 → 20.7/20.6
t/s against the previous step, and against `4d5dd3f` prefill 19.3/19.8 → 34.7 and decode
9.8 → 20.6-20.7, with the generated text byte-identical throughout (md5 `6ae65491…`).
llama.cpp `59b7165` on the same board and file gives 54.0 prefill and 20.25 decode. Memory
for the weights doubles while the GGUF stays mapped (resident 0.36 → 0.69 GiB here).
`test_q4_0x8` passes 15/15 under gcc and under Termux clang without dotprod; with dotprod it
reports that the build has no regrouped kernel. Red controls: the scales of rows 4-7 read as
those of rows 0-3 fail 8 of 15, the last multiply-accumulate dropped fails 15 of 15.
The A56 builds with dotprod and keeps row-major Q4_0; its decode, which now also hands attention
and SiLU to the pool, measured 50.0/52.2 → 54.8/53.6 t/s for Q4_0 and 38.0/38.2 → 39.6/39.7
for Q4_K_M on the four Cortex-A720 cores, same text. The full `make -k test ARM_SIMD=0` in
the Ubuntu chroot returns 0 in 7m32s.

## 2026-12-04 — Q4_0 sums its products in int16 lanes on cores without SDOT

Hand: Defender (Claude, phone-1), branch `claude/armv8-int16-dot`, based on `a3f6bef`.
On ARMv8.0 cores the Q4_0 kernels ran two SDOT emulations per block, twelve instructions for
thirty-two products. `nt_dot32_narrow` is now the one place a Q4_0 block's integer dot is
spelled: two `vdotq_s32` where the core has SDOT, and otherwise `nt_mla32_narrow` — two
`vmull_s8` and two `vmlal_s8` in two independent chains, leaving eight int16 lanes of four
products each — summed by one `vaddlvq_s16`, the way llama.cpp's kernels for these cores
accumulate (#32142). With |w| <= 31 a product is at most 3968, a lane holds 15872 and two
lanes added pairwise 31744, inside int16. The batched kernel takes four activations per step
on these cores, so one pairwise reduction gives four block sums and the float tail runs as
one vector. The integers are the ones SDOT produced and the float tail is the same
d_w * d_a * s per (row, activation), so no bit moves. Four rows per step in the per-token
kernel, one activation load serving all four, measured slower (decode 9.0 → 7.6 t/s) and is
not in: rows are contiguous, one row is one sequential stream and four rows are four;
llama.cpp repacks four rows into one stream before it reads them together.

Proof. On the Arduino UNO Q (QRB2210, four Cortex-A53, Debian 13), the static
`-march=armv8-a` Harness, Qwen2.5-0.5B Q4_0, a 47-token prompt and 64 tokens at temperature 0,
two runs each: prefill 12.9 → 19.3 and 19.8 t/s, decode 9.0 and 9.1 → 9.8 t/s, and the
generated text is byte-identical before and after (md5 `6ae65491…`). `test_qmatmul` passes
46/46 under gcc with and without dotprod and under Termux clang with and without it. Since the
per-token and batched kernels now share the helper, `test_qmatmul` alone cannot see a fault in
it: dropping one of its four multiply-accumulate steps leaves it at 46/46.
`tests/test_qmatvec.c`, which compares against the dequant oracle and is built by hand, does
see it: `i8Q4_0` rel 0.4 FAIL, against 0.0032 PASS with the helper intact. With dotprod the two
Q4_0 kernels compile to the instructions they had before, two registers swapped. The full
`make -k test ARM_SIMD=0` in the Ubuntu chroot returns 0 in 7m46s.

Where this leaves notorch against llama.cpp (`59b7165`, the same files, four threads,
`llama-bench -p 47 -n 64`; notorch as above), prefill/decode in t/s. On the UNO Q, Q4_0
llama.cpp 54.0/20.25 against notorch 19.8/9.8, and Q4_K_M 16.3/10.89 against 11.2/7.2, which
this entry does not touch. On the A56's four Cortex-A720 cores (`taskset -c 4-7`), native
builds, Q4_0 163.2/63.46 against 125.8/54.0, and Q4_K_M 73.67/40.54 against 109.3/39.0. The
rest of the Q4_0 gap is llama.cpp's repack, four rows interleaved into one stream.

## 2026-12-01 — The int8 kernels run on ARMv8.0 cores without SDOT

Hand: Defender (Claude, phone-1), branch `claude/armv8-neon-nodot`, based on `f60b1a5`.
Every NEON int8 kernel — per-token Q4_0, Q8_0, Q5_0, Q6_K and Q4_K, batched Q4_0, Q5_0 and
Q4_K, and `nt_act_block_sums` — sat behind `__ARM_FEATURE_DOTPROD`. A core without SDOT — Cortex-A53,
the Arduino UNO Q's QRB2210 — took the scalar loops instead. `nt_sdot` is now the one place
the instruction is spelled: `vdotq_s32` where the core has it, and on ARMv8.0 two `vmull_s8`,
two `vpaddlq_s16` and a `vpaddq_s32`, which produce the same four lane sums exactly. The
guards read `NT_HAS_SDOT_PATH` (NEON on AArch64), so the kernels themselves are unchanged and
the dotprod build compiles to the same instructions.

Proof, Galaxy A56, Ubuntu chroot (gcc 13.3): with `ARM_SIMD=0` the compiler has no dotprod
(`test_qmatmul` carries 0 `sdot`, 199 `smull`), and the full `make -k test` returns 0 in
7m19s; the default build, which the probe gives `-march=armv8.2-a+dotprod+i8mm`, returns 0
in 7m15s. Replacing the high half of the products in `nt_sdot` with the low half turns
`test_qmatmul` red (14 FAIL). In Termux (clang) `test_qmatmul` passes 46/46 with and without
dotprod. A static `-march=armv8-a` `infer_llama`, Qwen2.5-0.5B, 64 tokens at temperature 0,
`taskset -c 4-7` on the A720 cores, decode before → after: Q4_K_M 15.2 → 34.4 t/s, Q4_0
11.6 → 42.4 t/s. The generated text of the ARMv8.0 build equals the dotprod build's for
Q4_K_M, Q4_0 and Q5_0; for Q4_K_M the old scalar loop already differed from both after
about forty tokens, because the K-quant kernels sum their floats in another order.
On the Arduino UNO Q itself (QRB2210, four Cortex-A53, Debian 13), the static ARMv8.0
Harness `notorch`, the same prompt and length, two runs each: Q4_K_M decode 4.2 → 7.4 t/s
and prefill 7.0 → 10.5 t/s; Q4_0 decode 3.4 → 9.5 t/s and prefill 10.2 → 12.6 t/s, with the
Q4_0 text identical before and after.

## 2026-11-28 — Tests quote the fixture paths they hand to the shell

Hand: Defender (Claude, phone-1), branch `claude/termux-tmpdir`, after merging `5b0264a`.
Once fixtures came from `$TMPDIR`, `test_embeddinggemma2_text`, `test_qwen3embedding_text`
and `test_embeddinggemma2_score` put that directory unquoted into the commands they pass to
`system()`, so a `TMPDIR` with a space in it split into several arguments (the Codex review
of #221 reproduced it). Every path these three tests build from the fixture directory is now
single-quoted in the command. `nt_test_tmp_sh()` in `tests/nt_test_tmp.h` builds the path
like `nt_test_tmp()` and stops the test with code 2 when it holds a single quote, the one
character that quoting cannot carry.

Proof, Galaxy A56: with `TMPDIR` pointing at a directory whose name holds a space and `;$x`,
the three tests return 0 in the chroot and in Termux; before the change
`test_embeddinggemma2_text` returned 1 with it in the chroot, at "converter writes the
tokenizer GGUF". With a single quote in the directory name all three return 2. The full
`make -k test` on the merged tree returns 0 in the chroot, in 6m57s.

## 2026-11-27 — Gemma 3 carries its post-block shift as blk.N.residual_shift

Hand: Neo (Claude Opus 5.5), branch `claude/gemma3-residual-shift`, commit `ef5d5b1` on
`da510e7`. Made for Gemma export in the SUBLITERATUS engine.

Gemma normalizes the FFN branch with `post_ffw_norm` before it joins the skip, so a constant in
`ffn_down.bias` would land inside the normalization: the branch becomes w⊙(u+b)/rms(u+b), which
no constant shift of the stream equals. A shift added after the complete block had no tensor to
be saved in, and the steering engine refused to export Gemma. This change adds that tensor.

- `gemma3_layer.residual_shift` comes from an optional `blk.N.residual_shift`: F32, ndim 1,
  shape [E]. Any other dtype or width refuses the body; the `ffn_down.bias` refusal stays. F16
  is refused rather than converted, because an F16 vector does not reproduce the live F32 shift.
- `gemma3_rows` adds it to each row with `add_bias` right after `x[i]+=out[i]` and before the
  post-block hook (`arch_gemma3.c:218-221`), the place and order of the live hook and of llama's
  `ffn_down.bias` (`arch_llama.c:411-413`). forward, forward_residual, forward_multi and the DOE
  forward all go through `gemma3_rows`.
- `cuda_gemma3_load` refuses a body that carries any `residual_shift`. The CPU loader under it
  fills the field, and the device slot (`d->ffn_down_bias`, added at `cuda_decode.cu:609`) is
  filled for llama only, so without the refusal the GPU would run the base.

Tests, neo, Accelerate:
- `test_gemma3`, 52 → 66 checks. On layer 2 (sliding) and layer 5 (global): the body loads; the
  live hook changes the logits; the body's `forward` equals `forward_residual` of the base body
  with a hook that adds the same F32 vector, memcmp of the logits; the same at every step of a
  one-token decode; idle DOE hooks keep it. A zero shift leaves the base logits byte for byte.
  Width E−1 and F16 are refused, and mode 2 (`blk.0.ffn_down.bias`) still is.
- `test_multi_decode`, 753 → 1004 checks: a fourth body, the gemma3 fixture with an F32
  `blk.2.residual_shift`. forward_multi equals single decode bit for bit, logits and caches, on
  the int8 and NT_NO_I8 paths, one thread and threaded, plain and steered.
- The shift is {0.7, −0.7, 1.1, 0.45}. The first pick, 0.3 in lane 0, left the order mutant M3
  green on the global layer's prefill: the last row differs in lane 2 only, `(x+n)+s` =
  `0x1.6ccac8p+1` against `x+(n+s)` = `0x1.6ccacap+1`, and the output norm and tied head absorbed
  that ulp; decode caught it. With 0.7 in lane 0 the same lane differs and the prefill logits
  change. On layer 2 the last row differs in lane 0 (`0x1.a0d84p+0` / `0x1.a0d842p+0`). The lanes
  come from an instrumented scratch copy; the committed test cannot see the branch value n.
- `make test -o check_experience -o check_text_replay` exits 0, and its 588 summary lines equal
  those of `da510e7` except the two counts above. Plain `make test` is red on neo at `da510e7`
  before this change, and the main `test` recipe never starts because it waits for every
  prerequisite: `check_experience` stops at `test -s partial/state-1.gguf` after
  `doe_experience … awake worker 1 2 partial late-error` (three runs of three on both trees), and
  `check_text_replay` stops at the `--replay-only continuing-episode … --spore-out default-budget`
  run. The branch stops at the same steps. Neither target is touched here.

Eight mutants, each a scratch copy of `arch_gemma3.c` with one change. Each object was deleted
and rebuilt: make 3.81 compares whole seconds, and a first pass in which M2 to M4b ran M1's
binary was discarded. The final pass gives eight distinct `arch_gemma3.o` hashes, none equal
to the control's, and the unmutated build is green on every kill line. All eight are KILLED:
- M0 read, never added → "layer 2/5: persisted shift matches hook byte for byte".
- M1 added to the down projection before `post_ffw_norm` → the same, both layers.
- M2 block i's shift added in block i+1 → the same, both layers.
- M3 added to the normalized branch before the skip, x+(n+s) → the same, both layers.
- M4a width check removed → "residual_shift of width E-1 refused".
- M4b dtype check removed → "F16 residual_shift refused".
- M5 skipped when forward_multi calls (`head_rows==1` only) → all eight "gemma3 shifted …:
  multi-sequence logits equal single decode bit for bit".
- M6 loaded from the preceding directory entry → "zero residual_shift leaves the base logits byte
  for byte".

Not covered:
- A `blk.N.residual_shift` with N ≥ `block_count` is never looked up: the load loop stops at L,
  and such a body loads and runs as the base, silently. The SUBLITERATUS writer writes only a
  layer whose `ffn_down.weight` exists (its `src/export.c:139-143`), so it cannot produce one.
  Not fixed here.
- CUDA: the refusal is written, not compiled (no nvcc on neo) and not run.
  `tests/test_cuda_decode.c` takes the new fixture argument and passes `-fsyntax-only` against a
  declarations-only stub of `cuda_runtime_api.h`, nothing more. Loading the shift into the device
  slot, with a run of `test_cuda_decode` on a CUDA host, is a separate change.
- `arch_llama.c` does not look for `residual_shift`; the engine writes it for gemma3 only.
- No real Gemma GGUF ran here: the fixtures are E=4 F32 (`test_gemma3`) and E=64 Q8_0
  (`test_multi_decode`). Baking Gemma-3-270M and its byte gate are the engine's later steps.
- `tests/decode_fixtures.h` changed (sha256 `68cce552…` → `b27d7f41…`); the JSON records under
  `experiments/chuck_loss_architect/` that list the old hash are records of their run and stay.

## 2026-11-27 — Converters publish their GGUF without hard links

Hand: Defender (Claude, phone-1), branch `claude/termux-tmpdir`.
`embeddinggemma2_to_gguf`, `qwen3embedding_to_gguf` and `pen7_to_gguf` published their finished
`.partial` file with `link()`, which Android's SELinux policy denies in app data. Once the
fixtures stopped failing on `/tmp`, this was what stopped `test_embeddinggemma2_text` and
`test_qwen3embedding_text` in Termux, at "converter writes the tokenizer GGUF".
`nt_publish_new` is the link-then-`renameat2(RENAME_NOREPLACE)` publish that spores and replay
episodes have used since `2e4d6b1`. It moves out of `replay_episode.c` into
`harness/publish_new.h` as a `static inline` function, so the converters, which do not link the
Harness library, call the same code. `HARNESS_HDR` and the three converter rules depend on the
header.

Proof, Galaxy A56, Termux: both text tests pass, and the full `make -k test` (7m28s) runs
every prerequisite and the `test` recipe up to `test_affinity`. The 14 recipe commands after
it, run one by one, return 0 except `test_affinity nopin`. In the Ubuntu chroot (glibc, mask
0-7) the full `make -k test` with both changes returns 0 in 5m59s.

Open: in a plain Termux shell `test_affinity` fails its thread-count check in the default and
`nopin` modes ("planned 7, expected 3 over cpus 4 5 6"). Termux runs in cpuset `/foreground`
with `Cpus_allowed_list 0-6`. `nt_qmv_plan_init` narrows to the fast cores only when the mask
equals the online set, so it reads the cpuset as somebody's deliberate narrowing and plans
seven threads, four of them on small cores. Under `su` (mask 0-7) all four modes pass. This
is library behaviour, not a test fixture; it is left for a measured change.

## 2026-11-27 — Tests make their fixtures under `$TMPDIR`

Hand: Defender (Claude, phone-1), branch `claude/termux-tmpdir`, based on `da510e7`.
Android has no `/tmp`; Termux points `TMPDIR` at `$PREFIX/tmp`. Every test that spelled its
fixture template `"/tmp/..."` failed in `mkstemp` or `mkdtemp` before reaching the code it is
about. That was the 12 targets left open in the entry "Spores and episodes publish in
Termux" below, and because they are prerequisites, make never ran the `test` recipe itself.
`tests/nt_test_tmp.h` gives `nt_test_tmpdir()` (`$TMPDIR` when set, else `/tmp`) and
`nt_test_tmp(buf, n, name)`, which stops the test on a path that does not fit instead of
handing `mkstemp` a cut-off template. 39 test sources build their templates through it.
`test_gguf_write` keeps its own `NT_TEST_DIR` first and falls back to the same directory.
`check_qwen3embedding_{model,parity}.sh` and `test_libnotorch_lib.sh` now take
`${TMPDIR:-/tmp}`, as the other scripts already did. `test_cuda_decode` and the build lines in
comments are untouched.

Proof, Galaxy A56: in the chroot, `test_gemma3`, `test_vision` and `test_spa_agent_state`
return 0, and with `TMPDIR=/nonexistent` they return 1, 139 and 1, so the path really comes
from the variable. `test_vision` segfaults there because it does not check `fopen`; that was
already so before this change.

## 2026-11-27 — SmolVLM vision matches ocelli stage by stage on three bodies

Hand: Neo (Claude Opus 5.5), branch `claude/smolvlm-vision`. Auditor: Fable 5.2, verdict PASS on
the receipt `vision-parity-receipt.json`, sha256
`61195d3fcf07272ef3485a31d768d46ddf318cf5126c53052753cad54d738c93`, whose own `verdict` field
reads `PASS`. The receipt and its runner (sha256 `b08b804f…`) stay with the SUBLITERATUS run
that produced them and are not in a tracked tree yet. This closes the first Open line of the
entry below.

The branch at `c77fe6f` ran against ocelli `main` at `12f3535`, a clean tree and its live
binary (sha256 `db5d40d7…`); the runner checked heads, binaries and bodies again after the
run (`after_ok` true). notorch ran under `NT_NO_I8=1`, ocelli under `OCELLI_EXACT=1`. Three bodies:
the clean SmolVLM2-500M (text `0b944935`, projector `b5dc8ebe`, longest edge 2048 from the
caller, since that projector has no key for it), the source eye (text `365d333e`) and the baked
eye (the source eye with a baked `ffn_down.bias`, text `151dee46`), both eyes on projector
`0f42e4e9`. Each body read six images with the default instruction "Describe this image in one
sentence.", 18 pairs in all; five images split into 17 frames (4×4 tiles and the global frame,
1,143 prompt tokens) and one into 13 (3×4, 878 tokens).

- R0: on each of the 18 pairs the live ocelli binary printed the dump's prompt length, frame
  count and grid, and its answer bytes equal the dump's: 18 GREEN. Prompt ids equal on all 18.
- S1 pixels, S2 tower, S3 connector rows: max|Δ| and rel-L2 0.0 on all 18 pairs, against
  tolerances of 1e-6 for S1 and rel-L2 1e-4 with max 1e-2 for S2 and S3.
- S4, logits with ocelli's ids fed back: the tolerance is K = 20 times a measured floor, capped
  at 2e-2. The floor is the same prompt without vision rows, decoder against decoder, worst of
  six images: 5.21e-5 for the clean body, 1.32e-4 for the source eye, 1.22e-4 for the baked
  eye, which gives tolerances 1.04e-3, 2.64e-3 and 2.44e-3. `cap_binding` is `K*floor` for all
  three bodies, so the cap never bound. The worst S4 max per body is 5.51e-5, 1.32e-4 and
  1.19e-4; the largest ratio to tolerance is 0.053 (pair `src500/4`). No argmax flipped.
- S5, free greedy ids: equal to ocelli's on all 18 pairs over 12 to 41 steps, no divergence.
- V8, first-step logits of the source eye against the baked eye on the notorch path, required
  above 1e-3: 1.244 to 1.719 over the six images; the ocelli path gives 1.244 to 1.718.
- Shared decoder: the SmolLM2-360M text path, notorch `2e4d6b1` against the branch, gives
  byte-equal ids, logits, greedy ids and `forward_multi` logits in the default mode and under
  `NT_NO_I8=1`.

Seven mutants, each a branch copy with one change, ran on the baked eye and the logo image
(N3a on the source/baked pair through V8). All seven are KILLED, and `gate_insensitive_to` is
empty:
- N1 splice dropped: S1 to S3 green, S4 ratio 6521, S5 parts at step 1.
- N2 connector not applied: S3 rel-L2 1.0, S4 ratio 8786.
- N3a bias past the whole prefill: V8 0.0.
- N3b bias past the visual rows only: S4 max 1.12 against 2.44e-3, ratio 459.7 over the
  declared sensitivity margin of 10; S5 parts at step 9.
- N4 two tiles swapped: S1 max 1.90, S2 rel-L2 0.83, S3 rel-L2 0.62, S4 ratio 138.4.
- N5 global frame dropped: prompt ids differ, S1 to S3 sizes differ, S4 ratio 3967, red on all
  five stages as declared.
- N6 tower eps ×10: S2 rel-L2 1.9e-3 against 1e-4, S4 ratio 2.30, S5 green.

N4 did not color S5. With two tiles swapped the answer ids on the logo image stayed the same
over all 27 steps, and no argmax flipped under ocelli's ids; S1 to S4 caught it. A check of the
caption ids alone would have passed this defect. N6 leaves S5 green too, and S2 catches it.

Not covered, the receipt's `not_covered` word for word:

```
single-frame layout: no pair had frames == 1
SmolVLM-Instruct tower: projectors run were ['0f42e4e9', 'b5dc8ebe'] only
instructions other than the default 'Describe this image in one sentence.'
forward_residual: no call in this run passes a residual callback (forward, forward_embd, forward_multi only)
```

Inherited from ocelli, and invisible to parity with it: both published SmolVLM
`preprocessor_config.json` files ask for `"resample": 1`, Lanczos in PIL, while ocelli and the
port resize bilinearly. The difference from the HF preprocessing stands as the entry below
records it.

## 2026-11-27 — SmolVLM / Idefics3 vision joins the harness

Hand: Neo (Claude Opus 5.5), branch `claude/smolvlm-vision`.
The SmolVLM still-image path lived only in ocelli. It now follows the qwen35_vision layout:
`harness/smolvlm_vision.h` and `harness/arch_smolvlm_vision.c`, `tools/smolvlm_vision_probe.c`,
and `tests/test_smolvlm_vision.c` with `tests/smolvlm_vision_fixture.h` from
`tests/smolvlm_vision_fixture_gen.py`. It is carried over from ocelli's `vision.c` (GPL-3.0, same
authors) with the arithmetic kept, so the two can be compared stage by stage: bilinear tiles plus
a global frame, SigLIP pre-norm blocks with the f16-rounded tanh GELU of llama.cpp's clip, the
idefics3 pixel shuffle and the bias-free connector. What ocelli wrote as constants is read from
the projector: `clip.vision.image_size`, `patch_size`, `projector.scale_factor`, `projection_dim`,
the tower widths and depth, `layer_norm_epsilon`, `image_mean` and `image_std`. The longest
edge comes from `clip.vision.preproc_image_size` or from the caller; the SmolVLM2-500M projector
has no such key, the eye projector carries 2048. Markers are found by their text in the body's
vocabulary (`bpe_token_id`, `bpe_encode_special`), and a layout that needs a marker the
vocabulary lacks is refused. Weights are any dtype `gguf_dequant` reads, which covers the Q8_0
`mm.model.fc` of a quantized projector.

Reused: `nt_image_load` from `harness/image.c` (the probe decodes with it), `mm_t` and `softmax`
from `harness/runtime.c`. Not reused: `image.c` resizes with an antialiased bicubic on bytes, and
ocelli tiles with the float bilinear of `notorch_vision.h`. That header cannot join a harness
unit, because its own stb_image implementation would collide with `image.c`'s, so the bilinear
is carried operation for operation.

`arch_llama` gains `forward_embd`. `rows[j]` stands in place of the embedding of `tokens[j]`,
`hidden` returns the final-norm output of the last row, and a non-finite row is refused before
the cache is touched. With `rows` NULL the result is `forward` bit for bit. `forward_embd` takes
no residual callback, so a live SUBLITERATUS direction cannot be applied on the image path yet;
only a baked `ffn_down.bias` reaches it. The `omni_main` path that now accepts llama with media
rows is not covered by a test.

The tower is expanded to F32: about 400 MB for SmolVLM2-500M, twice its 199,470,624-byte F16
projector. That rules out a 4 GB node; the eye that runs on the phone stays in ocelli.

Proof, Neo (A18 Pro, Accelerate): `make test_smolvlm_vision` gives 42 checks and 0 failures.
The pixels, the tower and the connector are compared against the fixture. The prompt ids are
compared with `<image>` at 264 rather than 49190. A spliced run with distinct embeddings in the
slots matches plain text holding those tokens bit for bit. Red hands, each a copy of the branch
with one change and the same command:
- `<image>` hardcoded to 49190: 3 failures
- splice dropped in `llama_rows`: 2
- mean/std hardcoded to 0.5: 3
- exact f32 GELU: 2
- fc1 chosen by name instead of by bias length: load refused
- global frame dropped: 6
- tile order swapped: 1
- `User:` without ocelli's newline: 4 (the layout and the three checks that read it)

`test_residual` (19 checks), `test_multi_decode` (753) and `test_harness_tokenizer` (75) pass both
on this branch and on `2e4d6b1`. The new files and `arch_llama.c` compile without warnings under
the tree's CFLAGS; the two `notorch.c` warnings were already there on `2e4d6b1`.
`smolvlm_vision_probe` builds and was not run here.

The fixture's reference is numpy rather than Transformers. Transformers' GELU is exact f32 and
ocelli's is the f16 table. An f16 GELU is a step function, so seed 897 is chosen to keep every
GELU input and output of the frozen frame 1e-5 (relative) away from a rounding midpoint. Another
BLAS summation order cannot flip a step there.

Open: parity with ocelli on real bodies (pixels, tower, rows, forced-id logits, greedy ids) is
a separate run. The SmolVLM-Instruct tower follows the same metadata-driven path, but its parity
reference is the measurement-only llama.cpp check, not ocelli; its projector was not on this
machine and has not been loaded. The full `make test` was not run.

Open: the published `preprocessor_config.json` of SmolVLM2-500M-Video-Instruct and of
SmolVLM-Instruct both say `"resample": 1`, which is Lanczos in PIL. ocelli and this port resize
bilinearly. The difference from the HF preprocessing comes with ocelli, and parity with ocelli
cannot see it.

Open: the layout keeps ocelli's two newlines for parity: one after `User:`, and, in the
global-only form, one between the closing `<fake_token_around_image>` and the instruction. The
model's own `tokenizer.chat_template` has neither; it goes straight from `User:` to `<image>` and
from `<image>` to the text. The measurement check on SmolVLM-Instruct decides which form stays.

## 2026-11-27 — RMSNorm on the tape takes the body's eps

Hand: Claude (neo), branch `claude/rmsnorm-eps-param`, based on `2e4d6b1`.
`nt_seq_rmsnorm` hardcoded `eps = 1e-6` in forward and backward. SmolLM2 GGUF files carry
`llama.attention.layer_norm_rms_epsilon = 1e-5`, and the harness takes that value from the
file, so a tape forward over the same weights computed a different function than inference.
`nt_seq_rmsnorm_eps(x, gamma, T, D, eps)` takes eps explicitly, refuses `eps <= 0` and stores
it in `aux3` of the tape entry, where the `NT_OP_SEQ_RMSNORM` backward reads it. The entry is
written with `nt_tape_record4`: `nt_tape_record3` leaves `aux3` holding whatever an earlier
tape put in that slot. `nt_seq_rmsnorm` is now a wrapper that passes `1e-6f`, so its 42 call
lines in 12 example and termux files compute what they computed before.

The CUDA kernels (`kernel_rmsnorm`, `kernel_seq_rmsnorm_backward`,
`kernel_seq_rmsnorm_gamma_grad`) still hardcode `1e-6f`. Under `USE_CUDA` the op takes its GPU
branches only when `eps == 1e-6f`; any other eps runs forward and backward on the CPU, and the
forward first pulls `x` and `gamma` down with `nt_tensor_ensure_cpu`, as `nt_rope_freq` does.
`notorch_cuda.cu` is unchanged because there is no `nvcc` on neo; `notorch.c` passes
`-fsyntax-only -DUSE_CUDA`, and nothing ran on a GPU. `nt_rmsnorm` (one vector,
`NT_OP_RMSNORM`) keeps `1e-6`; only `tests/test_notorch.c` calls it.

Proof, neo (A18 Pro, Accelerate): `test_seq_rmsnorm_eps` takes T=2, D=4 with |x| ~ 3e-3, so
mean(x²) sits next to eps. It checks the eps 1e-5 forward against a double reference (absolute
1e-5), the 4-argument op against the 1e-6 reference, and the x and gamma gradients of sum(y)
against the closed form (relative 1e-4). `notorch_test` reads 52 passed, 0 failed; on
`2e4d6b1` it read 51. Five mutations each leave 51 passed, 1 failed: forward back on 1e-6,
backward back on 1e-6, both at once (the old behaviour), the wrapper passing 1e-5, and
`record3` in place of `record4`. Dropping the eps guard reddens the refusal check. Linked
against `harness/runtime.c`, the tape at eps 1e-5 matches the harness `rmsnorm` on T=3, D=960,
x uniform in ±0.01, to 1.19e-7; the 1e-6 path differs from it by 0.19.

Open: the JS edition's `seqRmsnorm` already takes `eps` (`js-edition/notorch.js:2343`), but its
backward hardcodes `1e-6` (`:677`). It is not touched here.

## 2026-11-27 — Split-half RoPE in the NEOX sign

Hand: Claude (neo), branch `claude/rope-neox-sign`, based on `2e4d6b1`.
`nt_rope_split_half_freq` rotates split-half pairs in the Janus convention (`x0*c + x1*s`,
`-x0*s + x1*c`), the opposite direction to the NEOX rotation that inference applies
(`x0*c - x1*s`, `x0*s + x1*c`): `harness/runtime.c` `rope` with `neox=1` for Qwen2/Qwen3
(chosen in `arch_llama.c:50`) and `gemma3_rope` (`arch_gemma3.c:129`) for Gemma3.
On the tape the Janus op gives Qwen a different attention function. `nt_rope_neox_freq(x, T,
head_dim, freq_base)` rotates in the NEOX sign and records `aux4 = 2`. Both ops share one
static body, `rope_split_half(..., neox)`, and the Janus formula lines and their `aux4 = 1` are
unchanged. In the `NT_OP_ROPE` backward, `aux4 = 2` takes the same transpose as even/odd
`nt_rope_freq`, since it is the same rotation on different pairs. The GPU branch stays guarded by
`!split_half`, so NEOX forward and backward run on the CPU, as split-half Janus always has.
There is no GPU code for split-half.

Proof, neo (A18 Pro, Accelerate): `test_rope_neox` (T=3, 2 heads of 4, base 1e4) checks both
split-half forwards against hand formulas in double (absolute 1e-5), checks that the input
separates them (max difference > 0.1 at t ≥ 1), and gradchecks both backwards (relative 0.05).
`notorch_test` reads 52 passed, 0 failed. Five mutations each leave 51 passed, 1 failed: NEOX
forward with Janus signs, NEOX recorded as `aux4 = 1`, a backward that ignores `aux4 = 2`, the
Janus forward flipped to NEOX, and a backward that treats every split-half as NEOX. Janus
forward and gradient bytes on T=5, 3 heads of 64, base 1e6 are identical to `2e4d6b1`
(7680 bytes, `cmp`). Linked against `harness/runtime.c`, `nt_rope_neox_freq` on T=9, 14 heads
of 64, base 1e6 equals `rope(..., neox=1)` exactly (max |diff| = 0); the Janus op differs from it
by 1.97.

## 2026-11-27 — Masked cross-entropy sums its softmax normalizer in double

Hand: neo (Claude, Opus 5.5), branch `claude/masked-ce-double-sum`.
`nt_seq_cross_entropy_masked` summed the softmax normalizer of each active row in `float`
over the whole vocabulary, in the forward (`sum += expf(...)`, then `logf(sum)`) and again
in the backward that divides every probability by it. A float sum of V terms drifts by about
sqrt(V) ulps: at V = 151936 (Qwen's vocabulary) the loss came out 12.7024994 against a double
reference of 12.7025416, off by 4.23e-5, and the gradient row by 2.14e-5 relative L1. The
resonator parity on SmolLM2-360M (V = 49152) traced a 2.75e-3 nat gap on an 18-token answer to
this op: log p summed in double from the same tape logits matched the engine to 5.7e-5. Both
normalizers, the loss sum and the active count are now kept in double; the result and the
gradient are stored as float, as before. The op has no GPU branch.

`test_seq_cross_entropy_masked_wide_vocab` checks the loss against a double reference to
4e-6 and the gradient to 2e-6 relative L1, at V = 151936 with one masked row. neo, Accelerate:
notorch_test 52 passed, 0 failed; on the unchanged op the new test is red (51/1, the loss),
and red again with the forward alone or the backward alone put back on a float sum (51/1 each).
The unmasked `nt_seq_cross_entropy` and `nt_cross_entropy` keep the same float sum, and the
former has a CUDA branch; they are left for their own change.

## 2026-11-27 — Two trainer claims brought to the code

Hand: Claude (neo), branch `claude/readme-trainer-facts`, based on `2e4d6b1`.
The README said the post-training trainers hold reference-model parameters frozen via
`nt_tape_freeze_param`. None of `train_dpo.c`, `train_grpo.c` or `train_distillation.c` calls
it. The reference (the teacher, in distillation) is a separate copy of the weights, made by
`model_clone` (`train_dpo.c:109-134`, `train_grpo.c:127`) or built as its own model
(`train_distillation.c:448`). Its forward runs on a tape that is cleared with no backward and
no optimizer step (`train_dpo.c:232-240`, `train_grpo.c:394-397`, `train_distillation.c:504-509`).
The README sentence now says that.

`train_dpo.c:32` labelled its defaults "MiniMind-64M". Built from the file's own `model_new`
(DIM 512, 8 layers, 8/4 heads, hidden 2048, vocab 6400, untied head), they count 38,020,608
parameters in 91 tensors. The label is replaced by that count.

## 2026-11-27 — Spores and episodes publish in Termux; the replay check links its BLAS

Hand: Defender (Claude, phone-1), branch `claude/termux-affinity`.
`save_spore` (`harness/experts.c`) and the replay-episode writer (`harness/replay_episode.c`)
publish with `link(tmp, path)`, which refuses an existing destination and shows every byte
at once. Android's SELinux policy denies hard links in app data: in Termux `link()` and `ln`
both return `Permission denied`. As a result `--spore-out` and `--replay-out` failed with
"could not publish a new …" on every Termux run. Both now call `nt_publish_new`. It tries
`link` first; on `EACCES`/`EPERM` it falls back to `renameat2(..., RENAME_NOREPLACE)`, which
gives the same refusal and the same all-at-once publish. Bionic wraps renameat2 only from
API 30, so the call is the raw syscall. Where `link` succeeds nothing changes.

`check_text_replay` linked its API driver with `${NT_TEST_LIBS:--lm -pthread}`. On any build
with BLAS that ends in `undefined reference to cblas_sgemm`, which is how the full
`make -k test` in the Ubuntu chroot reached rc=2. The Makefile now passes
`$(BLAS_FLAGS) -lm -pthread $(BLAS_LIBS)`. On Darwin, Accelerate travels in `BLAS_FLAGS`;
that case was not run here.

Proof, Galaxy A56: before the change, Termux `check_text_replay` stops at the first
`--replay-out`. After it the check passes, as it does in the chroot with BLAS linked. With
`--spore-out` aimed at an existing file the run exits 1 with "could not publish a new spore",
and the file keeps its bytes. A fresh spore (15,776 bytes) and episode (736 bytes) publish and
leave no `.XXXXXX` temporaries. On this branch the full `make -k test` in the Ubuntu chroot
returns 0. On `374e171` it returned 2.

Open: in Termux the same full run fails 12 targets: embeddinggemma2 ×3, qwen3embedding ×2,
qwen35 ×3, lfm3_omni, lfm3, harness_tokenizer and janus_prefix. Every one of them makes its
fixture with `mkstemp`/`mkdtemp` under a hardcoded `/tmp`, which Android does not have; Termux's
temporary directory is `$TMPDIR`. Because those prerequisites fail, make skips the commands in
the `test` recipe itself, `test_affinity` among them.

## 2026-11-27 — Termux builds again: thread placement through the thread id

Hand: Defender (Claude, phone-1), branch `claude/termux-affinity`, based on `374e171`.
A native Termux build stopped at `notorch.c:6496` with `call to undeclared function
'pthread_setaffinity_np'`, so `libnotorch.a` and the Harness binary were never produced.
Bionic declares that call only from API 36 (`$PREFIX/include/pthread.h:367`,
`__INTRODUCED_IN(36)`), Termux clang 21.1.8 targets API 24, and clang 21 treats the implicit
declaration as an error. The call has been in `nt_qmv_place` since `81ab0dd`. Below API 36 on
Android the pool now places each thread with `sched_setaffinity(pthread_gettid_np(t), ...)`,
the same syscall addressed by thread id. Every other build keeps `pthread_setaffinity_np`.
`tests/test_affinity.c` and `tests/bench_claim.c` only ever touched the calling thread, so
there they now use `sched_getaffinity(0, ...)` / `sched_setaffinity(0, ...)`, the
calling-thread form on both C libraries.

Proof, on the Galaxy A56: the Termux build of `lib lib_harness notorch test_affinity
bench_claim` produces no errors, and `notorch_test` reads 51 passed, 0 failed. `test_affinity`
passes in all four modes as root, whose mask is cpus 0-7: the plan holds cpus 4-7. With the
new call replaced by `(void)t` in a scratch copy, the default mode fails "the driving thread
holds the whole chosen set" and "a thread born after the pool inherits every chosen core",
reading cpus 0-7 where 4-7 were expected. The glibc build in the Ubuntu chroot passes all
four modes as well.

Open, and not changed here: a Termux shell sits in Android's `/foreground` cpuset and sees
cpus 0-6 of 8 online. The plan reads that as a mask somebody already narrowed and keeps all
seven cores, while `test_affinity` expects the slow class dropped (cpus 4-6). The default mode
therefore fails there on its thread-count check, before any thread is placed.

## 2026-11-11 — Restore the published Janus v4 prefix graph

Hand: Astra (Codex), branch `codex/janus-reference-forward`, based on `e2ba52a`.
New exports select `janus.forward_graph="pytorch-v4-prefix"` to execute the
published Janus graph: historical Echo attention, simultaneous embedding smear,
complete-block backout, explicit normalization epsilon and the global RRPRAM
sequence reduction. Input history belongs to each family-owned cache. Full,
chunked and single-token input recompute the same available prefix; deferred
prefill retains IDs until output is requested. Existing exports retain the
incremental profile. Tensor sizes and profile metadata are validated at load.

Proof: the synthetic PyTorch oracle gate passes 58 checks, including negative
smear, epsilon selection, interleaved caches, restart and rejected calls. The
old graph differs by 0.0262018, while the native prefix graph is within 4.76837e-7
of the frozen full-logit oracle. On the unchanged Janus4 base22k F32 checkpoint,
all 12 next-token choices agree across three prompts and three continuation
steps per prompt; maximum logit error is 4.38690e-5. Prefix lengths 32, 128 and
1024 also agree on argmax, with worst error 2.62260e-5. The old export profile
remains bit-identical to a rebuilt pre-patch decoder on two prompts.

Full `make -j2 test BLAS_FLAGS= BLAS_LIBS= BLAS_NAME=native` passes. The focused
test passes ASan/UBSan with leak scanning disabled for this ptrace-based host.
[Graph, metadata and cache contract](docs/JANUS_V4_PREFIX.md).

## 2026-11-11 — Explicit vote calibration and addressed sleep selection

Hand: Astra (Codex), branch `codex/doe-vote-sleep-tuning`, based on `9685dd1`.
The native C Harness now exposes `nt_experts_calibrate_votes` and
`--expert-vote-rms`. It samples the 32 raw anchor residuals before QR, measures
the centered living-expert score RMS and stages one common positive scale
for all six saved vote rows. A/B, history, consensus, lifecycle, genealogy,
RNG and clocks remain unchanged. Exact/portable schemas 5/6 already persist
the result. Import and local recall precede explicit calibration; default
imports and elections retain their arithmetic.

`nt_experts_measure_replay` reads a sealed text or sensory prompt with private
KV and owned scratch. It collects the actual applied gates, normalized
ungated A(Bx) energy and centered proposal disagreement, with the episode
address and living birth IDs. The read generates no continuation and changes
no owner state. A new AML protocol compares original/calibrated votes crossed
with fixed replay, rotation or current disagreement across a four-address
bank. The two bounded policies exclude visited episodes until a round ends.
Receipts retain every candidate reading and both round histories, hash all
artifacts and recompute choices during complete-chain recovery. The Harness
has no new AML dependency and experts remain opt-in.

**Scale measurement.** Early and late Gemma vote tensors are byte-identical;
the raw anchor score RMS is 45.3926721746. Target one uses scale
0.0220299874868. On the late population's two probes, mean leader mass changes
from approximately one to 0.721146/0.699486; effective participation becomes
1.746674/1.781973. A separate native audit retains targets 0.5/2, vote-norm and
cosine controls, and reproduces all three committed TSV files byte for byte.

**Long continuation.** Six histories add 64 encounters to turn 164 and reach
turn 228, 6,123 waking elections, 36 replay cycles and 44 birth addresses
(six living). Rotation chooses 0,1,2,3 twice; disagreement chooses 3,2,1,0
twice. Final calibrated fixed/disagreement histories both replay the same
lighthouse episode, while their full rows differ by maxima 0.198219/0.216997.
On a fresh final lighthouse read, raw fixed leader mass/effective seats are
0.999877/1.000852; RMS-one gives 0.729265/1.761267 at the same k=2. The independent
reader verifies elected-factor writes at all 48 sleep boundaries. Transplanting
the last calibrated disagreement night's living A/B by identity reproduces
all 524,288 logits; that sleep changes the selected margins by
+0.142668/+0.097111. Stops before and after publication at 32 were exercised.
Worker continuation through 64 reproduces 420 spore pairs, 126 reading
checkpoints, 42 choice tapes and the complete score/selection tables. Four
corrupted receipt/artifact variants fail before directory creation, including
an early state reached through all eight receipts; 997 original hashes remain
unchanged.

**Other body.** Gemma's late population transfers into Qwen3.5-0.8B and recalls
two living addresses from its local reference. Its raw score RMS is
0.025481375; target one scales upward 39.244350375 times. On its saved episode,
mean maximum mass changes 0.300254→0.611641 and effective participation
3.826892→1.905977. These opposite receiving-body responses are retained with
the explicit target. Staged/direct recall-calibration, restart and six-choice
serial/worker replay are byte-identical. Default Qwen plain output/logit
traces, recall, captured input, waking and worker replay reproduce the prior
merged runtime; original Gemma waking/replay states also reproduce exactly.

Proof: full `make -j2 test BLAS_FLAGS= BLAS_LIBS= BLAS_NAME=native` passes.
New focused gates pass 110 calibration and 517 replay-reader checks plus CLI
transfer/restart/worker/flag tests. Fully instrumented native libraries pass
the same 110/517 checks under ASan/UBSan (`detect_leaks=0`). Red-hand mutants
fail 70 checks for omitted vote publication, 6 for replacing disagreement by
energy, and 11 for shared live injection scratch. AML selection controls cover
54 choices and reject a repeat-within-round mutant. Probe output to `/dev/full`
now returns failure; a failed measurement transcript publishes no checkpoint.
[Protocol, bodies, measurements and reproduction](experiments/doe_spores/vote-sleep.md) ·
[Conceptual engineering description](research/democracy_of_experts.md#vote-scale-belongs-to-the-receiving-body)

## 2026-11-11 — Integrate native Qwen vision with long expert continuity

Hand: Astra (Codex), branch `codex/doe-long-continuity`, PR #216.
Merged main `d72c802` (Qwen vision, PR #215) into the expert branch with both
histories retained. The two conflicts were the Harness archive/clean lists in
`Makefile` and adjacent entries in this log. The archive now includes shared
image loading, the Qwen vision encoder and expert body recall together.
Vision implementation files match main exactly; the DoE implementation,
protocols and recorded measurements match the pre-merge branch. README keeps
both capability descriptions.

Proof: the focused native gates pass 89 vision checks and 568 body-recall
checks. Full `make -j2 test BLAS_FLAGS= BLAS_LIBS= BLAS_NAME=native` passes,
including Qwen text, sensory replay and resident/CLI continuity. On the same
Qwen3.5-0.8B BF16 body and floating-activation settings as the shared-parliament
study, the merged Harness reproduces the prior plain output and all six
choice IDs/selected logits/best logits. Repeating step 12 from the archived
step-11 incoming population and step-10 local body reference reproduces the
entry, worker-waking and worker-replay spores, plus the captured episode,
byte for byte. The original experiment archive remains pinned to its recorded
runtime; these checks exercise the merged runtime against those saved states.

## 2026-11-11 — Widen recall-test offsets before multiplication

CodeQL review of PR #216 identified an `int` rank-by-dimension multiplication
inside a `size_t` B-factor index in `tests/test_expert_recall.c`. The fixture
writer and the independent factor oracle now promote each offset before
multiplication, including the last-vector rollback offset. The native recall
implementation and the recorded experiment sources are unchanged.
`make check_expert_recall BLAS_FLAGS= BLAS_LIBS= BLAS_NAME=native` passes all
568 checks with zero failures after the index correction.

## 2026-11-11 — Long expert histories, explicit body recall and a shared parliament

Hand: Astra (Codex), branch `codex/doe-long-continuity`, based on `9389835`.
The native C parliament now recalls a returning body's earlier A/B/vote
components by living birth address. `--body-memory` explicitly names that
same-host reference alongside the current `--spore-in`. For target frame Q,
incoming v and local u, recall applies `u + Q(Qᵀv − Qᵀu)`. It stages all factor
changes, leaves unmatched vectors unchanged, and preserves incoming membership,
genealogy, lifecycle, cursors, RNG and clocks. Slot reuse cannot select a
different expert's memory. Existing spore schemas 5/6 remain unchanged.

The ordinary text CLI exposes immutable `--replay-out` capture of assembled
IDs and stopping policy, and private `--replay-only` with 1–32 greedy choices.
The existing native replay kernel supplies fresh decoder state and serial or
worker consolidation. The resident C `doe_experience` runner holds one body
for bounded blocks, resets decoder state per encounter, publishes each turn
and follows the ordinary CLI's final non-stop token feedback. AML owns the
long-run and shared-parliament schedules. DoE remains opt-in, and the Harness
has no new AML dependency.

**Long experience.** The exact turn-36 Omni parent from the preceding replay
study was projected once into Gemma3-270M Q8_0. Six histories each completed
128 additional encounters: key/bell early exposure crossed with waking-only,
six-choice dreams every eighth encounter, or six-choice replay of the first
input on that schedule. The four early inputs differ by key/bell; the next
124 are common. Every final state reaches turn 164, 5,211 waking elections,
30 birth addresses and six living experts, including two original Omni IDs.
The histories archive 864 spore files and 123,375,648 bytes. The key-replay
history has 144 generations and 20,562,304 bytes; the active exact generation
is 145,376 bytes.

On two fixed raw-text probes, the final key-minus-bell contrast is
−0.000213623/−0.000146866 for waking-only, 0/0 for ordinary dreams, and
+0.062147141/+0.081848145 for spaced early replay. The ordinary-dream pair
has exact full-row equality at every measured checkpoint from 80 onward;
its final numerical tensors coincide while its historical birth addresses
remain distinct. The final identity intervention copies living post-sleep
A/B into pre-sleep recipients and reproduces all 524,288 logits for each of
the dream and replay histories. Independent native audit verifies the
elected-seat updates and preserved other tensors at all 64 sleeping boundaries.
[Methods and body hashes](experiments/doe_spores/continuity.md) ·
[Readings](experiments/doe_spores/long-scores.tsv) ·
[Full-row comparisons](experiments/doe_spores/long-logits.tsv)

The gate reader audits 13,979 recorded elections and finds the original seat 0
winning every row, without ties. This concentration is already present in the
imported parent: mean probe mass 0.999999945885, effective participation
1.000000843948. At 128 the corresponding values are 0.999999948545 and
1.000000804848. Waking mean mass is about 0.999707. The reader reports top-k,
positive counts, entropy and per-seat mass separately; uniform-six and
one-hot controls verify its formulas. These receiving-body and lifecycle
measurements identify the next vote-calibration experiment.
[Gate distribution](experiments/doe_spores/long-gates.tsv)

**Completed history and restart.** Each AML receipt hashes all six arm heads,
inputs, episodes, intermediate states and measurements, plus its predecessor.
Resume validates the full chain before claiming a new directory. Real Gemma
controls match 120 states and twelve complete score checkpoints across a
before-receipt stop, an after-receipt stop/resume and fresh worker execution.
Changing an early state or a parent receipt is rejected before directory
creation. A late worker continuation matches all 48 states of ordinals
121–128, six pre-sleep states and all 48 chosen IDs. uint64 population clocks
are exported as decimal text so the measurement interface keeps their exact
integer representation.

**Returning bodies.** The AML composition freezes a plain Gemma/Qwen peer
conversation, then compares separate per-body histories, one shared parliament,
and a shared parliament with local recall, the last also using worker
consolidation. All histories encode the same input and privately replay it.
At the first Gemma return, the incoming shared histories match exactly.
Independent audit finds six matching identities, unchanged population state,
maximum shared-coordinate error 9.289242986e-10, local-orthogonal error
1.711326736e-9 and formula error 1.839302585e-9. Before any new learning, recall
changes the two selected margins by −0.004350662 and −0.004522324.
[Recall audit](experiments/doe_spores/recall_audit.c)

All twelve real Gemma/Qwen encounters complete. The shared histories reach
turn 48, 3,703 waking elections and 24 replays; the independent Qwen history
reaches turn 42, 3,532 elections and 18 replays. All six adoption identities
remain alive. Worker recall matches all 36 entry/waking/final spore pairs and
all eight scheduled full-logit rows. All 36 cross-arm episode comparisons
match. An independent AML audit checks 973 hashes and every receipt predecessor,
exact input, incoming population, local reference and body-bank successor.
At Gemma's last visit, shared-minus-independent margins are +0.086055756 and
+0.099397659; recall-minus-shared margins are +0.019275665 and +0.025373459.
[Shared readings](experiments/doe_spores/shared-scores.tsv) ·
[Full rows and worker parity](experiments/doe_spores/shared-logits.tsv)

**Proof.** Full native `make -j2 test BLAS_FLAGS= BLAS_LIBS= BLAS_NAME=native`
passes. Recall has 568 checks, including displaced IDs, rollback, 256 repeated
recalls and eight persisted A → B → A cycles. The text CLI gate compares a
separate native API caller; the resident gate matches 48 CLI states and 48
split states. Full text-CLI ASan/UBSan and the instrumented resident runner
linked to native archives pass. LeakSanitizer cannot run under this executor's
ptrace environment; its failure is retained and those runs disable leak
detection. Targeted recall ASan/UBSan also passes. Mutants that discard local
components, match numeric slots, omit saved chat stops, skip final feedback
or corrupt the worker replay all fail their gates. A separate AML audit of
the 16-step analytical shared fixture validates 1,273 artifact hashes and
every receipt/parent/body-bank relation. Plain inference matches the rebuilt
baseline on eight fixture cases/48 choices and on real Gemma/Qwen outputs
and twelve choices, including selected and best logits.

The machine is AMD EPYC 7763 with GCC 14.2.0, native AVX2/FMA/F16C and no BLAS.
Both new real protocols fix `NT_NO_I8=1`, raw text input and one attention
thread. The inherited parent was projected on the default activation path;
an earlier eight-encounter bring-up also used default activations and retains
its own protocol receipt. AML revision is `78caa5b15f732d7fb83c950e544c58d23735a615`.

## 2026-11-11 — Qwen3.5 sees through its original encoder

Hand: Codex, branch `codex/qwen35-vision`.

Added native source-layout vision conversion and C inference: RGB/PIL resize,
3D patch projection, learned position interpolation, axial RoPE, image attention,
merger and explicit T/H/W decoder positions. The existing LFM3 RGB implementation
is shared while retaining its torchvision resize precision. Attention scratch
is bounded by 128 query rows. Text conversion and NULL-media decoding retain
identical bytes/results. Qwen text DOE remains unchanged; its image replay
requires the axes to be represented in the persisted media format.

Proof: original OneJev `c02e305b430b56c1e82f9675ba8c293a22646891`, unchanged
source SHA `cb4b7456703baa26a0cfacf177067200b50021df5a6ba2a2cd1e6f6c868f2244`,
Transformers 5.15.0 / PyTorch 2.9.1+cpu eager/F32, AMD EPYC 7763, Linux/OpenBLAS.
Five images have byte-identical prepared patches, feature max absolute error
1.55449e-4, relative L2 1.53579e-5. Six decoder runs compare 24 full-vocabulary
logit vectors (maximum 3.29018e-5 absolute / 2.72524e-6 relative L2), 18 identical
greedy IDs, image substitution, chunks 1/7/32 and plain text. The native gate
is `tests/check_qwen35_vision.py`; exact commands and bounds are in the existing
[family documentation](docs/qwen35.md#native-still-images-2026-11-11).

Failures retained: torchvision resize coefficients differed by one byte;
PIL coefficients fix it. F32 softmax summation exceeded the fixed feature
bound at 3.85046e-4; double normalizer accumulation passes at 1.55449e-4.
CodeQL also requested promotion before index multiplication; Q/K/V offsets
now use size_t operands throughout, preserving the measured feature bytes.
The 89-check frozen vision/3D fixture detects deliberately disconnected image
rows and removed spatial positions. Qwen text/GQA (2580), tokenizer (62),
LFM3-Omni (23), private dream and persisted-media replay regressions pass.
Generic `test_harness` rebuilt its two sides and reported its optional model
comparison skipped because no Llama fixture file was supplied.

## 2026-11-11 — lfm3_omni_to_gguf --f32: BF16 matrices kept exact, out of F16's narrow range

Hand: GLM (neo), branch `glm/lfm3-f32`, commit `8122dba`, PR #213 (squashed
`4c3e4a0` on main). Entry written on `glm/notorchlog-f32`, answering the
Codex review of the PR.

The LFM3-Omni-2B source weights are BF16. Writing them as F16 first drops
every value below F16's narrow normal range (2^-14, about 6.1e-5) toward
subnormals and zero, and the loss lands exactly where the Q8_0 path had
already measured family-specific block moves (blk.0 shortconv). `--f32`
widens the BF16 mantissa exactly instead: no value changes, nothing falls
out of range. One flag, one type-selection change; header and usage updated.

Proof, on the amos x4o v1 snapshot (audio_tokenizer copied in from the
x4o-2 source tree): the F32 GGUF holds 747 tensors, sha256
`379257f31141f38840e2f75acd3e3d94ae31aae5511adbd77dabf37f441b595d`.
Through the notorch lfm3 harness the engine's answers are identical to the
F16 build on all 32 probe prompts, and 20 of the 29 comparable probes are
byte-for-byte against the bf16 transformers oracle; the remainder sit at
unstable logits basins where the oracle itself shifts between arithmetic
engines. NT_TOKENS identity probes (token IDs straight through, no
tokenizer) confirm the decoder path byte-exact.

## 2026-11-11 — Addressed expert genealogy and private sensory replay

Hand: Astra (Codex), branch `codex/doe-lineage-media-replay`, based on `bb18d6a`.
DoE remains opt-in. The native C parliament now gives each birth a SHA-256
address, retains parent/source-body/turn and retirement records after slot
reuse, and exposes lookup and factor-copy by identity. Birth hashing draws no
random numbers. Exact/portable schemas 5/6 carry the ledger; legacy 1–4 imports
adopt used seats from the original donor file before projection. Their factors,
RNG and clocks are preserved. The portable gate now compares numerical state
separately when an imported and a freshly founded population have different
provenance on otherwise aligned weights.

`nt_replay_capture/save/load` owns assembled IDs, sparse copied F32 media rows
and the suppression/stop policy in an addressed, exact-host episode GGUF.
`nt_experts_replay` uses fresh decoder state and staged sleep-rate updates.
`nt_experts_submit_replay` deep-copies the episode before transferring ownership
to its worker, and consolidates a pending waking turn first. Replay commits
A/B, cursors, RNG and its own clocks/last episode receipt together; it preserves
waking lifecycle, genealogy and the text-cue mask. The invariant is
`replay.elections = replay.prefill + replay.choices - replay.stops`.
Omni exposes `--replay-out NEW.gguf` and `--replay-only EPISODE -n 1..32` with
explicit `--experts --mode text`; another host re-encodes the raw image/WAV.

**Continued real experience.** The same full Q8_0 and F16 Omni conversions used
in the preceding entry continue its final 24-turn archive through turns 25–36.
The [C/AML protocol](experiments/doe_spores/omni-replay.md) runs red-image,
spoken-key, blue-image, spoken-bell blocks through Q8 → F16 → Q8. All 12 waking
pairs, 12 replay pairs and 12 capture pairs are byte-identical between serial
and worker execution. Turn 36 retains six living adoption identities, 3,348
waking elections and the prior six text dreams; its 12 new replays have 66
choices, 918 prefill positions, 972 elections and 12 stops. Returning to Q8
reproduces the four original input-episode files exactly. The independent
audit verifies each elected seat's A/B/cursor changes and preservation of every
other tensor, waking clocks and lineage. The serial archive holds 24 spores
and 16,980,960 bytes; all three arms and their 24 captures hold 84 GGUF files
and 52,606,464 bytes. Its last portable population is 707,552 bytes.

The final Q8 replay shifts Red/Blue log odds by −0.003292083 and key/bell by
+0.104731559 on the two fixed text probes. The corresponding F16 shifts at
turn 32 are −0.000001908 and −0.000000953. Copying the last replay's A/B by the
six full identity addresses into the pre-replay recipient reproduces both
128,000-entry output rows exactly while retaining the recipient's clocks and
genealogy. The [scores](experiments/doe_spores/omni-replay-scores.tsv),
[clocks](experiments/doe_spores/omni-replay-clocks.tsv),
[writes](experiments/doe_spores/omni-replay-writes.tsv) and
[full-row changes](experiments/doe_spores/omni-replay-logits.tsv) include the
parallel waking-only history. The protocol names the machine, flags, body
hashes, prompts and targets. All eleven tensor payloads of the version-4 parent
also match its adopted version-6 export exactly. A Q8 input episode is refused
on F16 without publishing a child.

The long orchestration handle became unavailable after all twelve new
generations and the first two final probes had been saved. Six final readings
were completed from those saved states in a fresh directory; both already
saved rows matched their restarted copies. The raw bundle retains the partial
run and recovery. An earlier protocol bring-up attempted arithmetic on a
textual stdin turn count; its one completed wake is archived separately and
was not used by the completed history.

**Gates.** Native `make -j2 test notorch_omni doe_probe` passed with
`BLAS_FLAGS= BLAS_LIBS= BLAS_NAME=native` and the recorded AML revision.
Lineage has 306 checks covering birth, branch divergence, retire/reuse,
projection/return, adoption and malformed metadata. The media gate spans 97
persisted episodes, 96 worker restarts and 33 interleaved text dreams, plus
sparse rows across prefill boundaries, deep-copy lifetime, bad receipts,
late-failure rollback and overflow. Both gates passed ASan/UBSan with
`detect_leaks=0`. Deliberately ignoring replay rows fails the changed-row
learning assertion; admitting an unseated living ancestor gives 306 checks,
one failure. Review found a NUL-suffixed lineage record admitted through the
general string reader: its regression went red, and a bounded fixed-width
string-array reader now rejects wrong lengths, embedded NUL, excessive counts
and partial reads. Six plain probes on rebuilt baseline/current entries match
all 768,000 logits and their output text exactly. The final added receipt
cases passed the narrow native and sanitizer gates as well.

Raw archive: `notorch-doe-lineage-media-replay.zip`, 79,582,055 bytes,
SHA-256 `e2026f76fc228553ac0c80e6f2f68efa96f1a51059c9242629cd247912b7e97c`.
README adds a capture → worker replay → new-body encounter example. The
research article now describes implemented lineage/replay and connects the
next multi-body composition to the inspected Dario and gowiththeflow sources.

## 2026-11-11 — Omni media enters the living parliament: 24 turns, six nights, two births

Hand: Astra (Codex), branch `codex/omni-long-experience`, based on `3358958`.
`NT_DOE_DECODER_API` is now 2: the optional `forward_embd` entry carries mixed
media/text rows, final hidden output and both residual callbacks through the
existing LFM3 core. The other DoE families leave this optional entry NULL.
`notorch_omni --experts --mode text` elects and observes on every projected row
and every text position. Learning, worker consolidation, portable spores and
private dreams use the existing native parliament. All remain opt-in. Speech
and interleaved output retain their ordinary entry; expert output currently
requires explicit text mode. `--logits-out` writes the first unsuppressed
vocabulary row, and `doe_probe pack-logits` packages it for AML.

**A real long experience.** The native C converter built full Q8_0 and F16
Omni files (747 tensors each) from `LiquidAI/LFM3-Omni-2B` revision
`21d75123f86c1f7ffb4bef1ea202710c4e7ebe67`. Their hashes, native fixture
generator, commands and complete small tables are in
[`experiments/doe_spores/omni-long.md`](experiments/doe_spores/omni-long.md).
AMD EPYC 9V74, GCC 14.2.0, `-O2 -mavx2 -mfma -mf16c`, no external BLAS,
`NT_ATTN_THREADS=1`, nine automatically selected packed-matvec workers. AML
revision `78caa5b15f732d7fb83c950e544c58d23735a615` runs the protocol and computes
the probabilities. These are correctness measurements, with concurrent jobs;
the trace timings are retained as run context.

Three histories receive the same 24 images: Q8/red for turns 1–8, F16/blue for
9–16, then Q8/alternating red and blue for 17–24. Every turn starts a new process
and a fresh hybrid cache. One history learns without sleep, one sleeps in a
separate process after every fourth turn, and one performs the same learning
and sleep in its worker. Each image gives 72 media and 26 text prefill positions;
the Red/Blue answer plus stop choice makes 99 waking elections. All 24 paired
serial/worker spores and answers match byte for byte. Sixty discarded-copy
probes retain full 128,000-entry logits and AML checkpoints. Visual probes
answer Red/Blue throughout; the text-only question answers Blue throughout.
Both host GGUF hashes are unchanged after the experiment.

The process stopped after writing the three turn-20 spore files. Resuming
from the three saved turn-19 parents reproduced all three turn-20 spores
exactly and completed turns 20–24, ending with `OMNI_LONG_EXPERIENCE_OK`.
The recovery script, original files and equality receipt accompany the data.

**Population and sleep.** Parent 0 produced seat 4 at turn 21 and seat 5 at turn
22 in both histories; no seat died. Turn 24 has six living seats, 2,376 waking
elections, and six nights containing 36 private choices and 42 private
elections. The independent C tensor audit checks all six seats: each night
preserves waking clocks, consensus and every tensor except elected seats' A/B
and cursors. The last night elects seats 0, 1, 3, 4 and 5; seat 2 is unchanged.
Its Red/Blue log-odds shifts are +0.074014664, +0.061040879 and −0.205901146 on
the red, blue and text probes. Transplanting only the six seats' post-dream A/B
into the pre-dream recipient reproduces all three full logit rows exactly
(384,000 floats). The full-array comparisons include max error, L2, KL and
argmax; the causal transplant has zero error throughout.

The waking-only and sleeping histories share their birth times, with different
children. Their final joint A/B distances are 0.00021–0.00038 for the founders,
1.801064451 and 1.816320153 for the children. Factor updates and birth noise use
the same persisted RNG; sleep advances that stream. The C audit retains RNG
and the per-seat factor distances at every turn. The serial history occupies
21,180,800 bytes in 30 GGUF spores; all three arms occupy 55,066,784 bytes in 78.
The final portable spore is 706,048 bytes. The research article now describes
these mechanisms and contains the measured four-panel figure.

**Transfer and arithmetic controls.** Before further waking exposure, the
post-dream turn-8 spore imports into F16 and the post-dream turn-16 spore into Q8 in
aligned mode (`min_cos=0.997980002`), preserving all A/B, vote, membership,
vitality, age and cursor floats exactly. Three probes of each transfer are
saved. Holding the post-dream turn-8 spore and Q8 weights fixed, `NT_NO_I8=1` changes
the whole body's activation path. Restored-spore minus plain Red/Blue log odds:

| Probe | Q8 / int8 activations | Q8 weights / float activations | F16 |
| --- | ---: | ---: | ---: |
| Red image | −0.020292283 | +0.000473022 | +0.000474929 |
| Blue image | −0.054560662 | +0.000426293 | +0.000486374 |
| Text question | −0.016044616 | −0.001474381 | −0.001631737 |

Every output remains Red/Blue/Blue. The first activation-path switch changes
elected sets at 3 red and 2 blue positions, and none of the 31 text positions;
all mixture-weight rows change. These tables record each mode's own plain
baseline, restored-population reading and difference.

**Sensory controls.** With `-n 1`, neither generated color is fed back. Both
images have identical token IDs and 98 observed positions. Their learned A/B
differ while votes and cursors are equal; without learning, A/B are equal.
Two audio forks restore the post-dream turn-4 visual spore. Plain, synchronous and
worker outputs all transcribe `The lighthouse keeper carries a key.` or
`The lighthouse keeper carries a bell.` exactly. Sync/worker spores match for
each. Key has 30 audio + 24 text positions; bell has 32 + 24. Both write A/B.

**Regression gates.** `make -j2 test BLAS_FLAGS= BLAS_LIBS=` passes. The LFM3
suite has 549 checks, zero failures, including mixed media/null rows, hidden
output, both callbacks, all four fixture blocks (convolution, full and sliding
attention), grouped/scalar continuation, optional norms and callback-abort restart. Red mutants removing
hooks, ignoring rows or omitting hidden output fail 158, 22 and 38 checks.
`check_media_experts` runs 24 disk-restored turns and six dreams on a small
native fixture with exact serial/worker generations and a changed-row control.
The installed consumer passes all three checks on the full Omni Q8 file.
ASan/UBSan pass both suites with `detect_leaks=0`; LeakSanitizer itself cannot
run under this environment's ptrace setup. Six experts-off probes match the
baseline `3358958` binary in all 768,000 logits and outputs; its sole diagnostic
patch dumps the raw prefill row. The final rebuilt binary again matches the
three last-night readings in all 384,000 logits and outputs.

Output publication now checks every text write and flush before consolidation.
Both serial and worker runs sent to `/dev/full` exit 1 and publish no spore.
Long tokenizer entries use a heap fallback: pinned IDs 96102 and 120382 emit
all 321 decoded spaces together (capacities 257 and 387); invalid IDs and a
failed flush are refused. NaN and truncated logit inputs cannot produce an
AML checkpoint. All generated model files and experiment checkpoints stay
outside Git; the complete experiment archive accompanies the PR.

## 2026-11-11 — The Qwen3-Embedding open references close, 28/28 on both gates

Hand: Claude (Opus 4.8, neo), the reference forward run on polygon over ssh. The
two open references of `docs/QWEN3EMBEDDING.md` — the official token IDs and the
official f32 vectors for the 28 fixtures — are supplied by one float32 reference
forward of the pinned checkpoint (revision `97b0c614…`) by `transformers 5.22.2`
(`torch 2.15.0+cpu`, `tokenizers 0.23.3`), batch size 1, last-token pool, L2, the
query prompt the pinned string with no space after `Query:`. Both files stay
outside Git by sha256 (`reference.jsonl` `a3cdc628…`, `ids.jsonl` `901e9c2f…`).

`make check_qwen3embedding_tokenizer` reports the native text-mode IDs identical
to the reference, 28/28. `tests/check_qwen3embedding_parity.sh` passes 28/28
within max |Δ| ≤ 2e-5, cosine ≥ 0.999999, native |norm − 1| ≤ 2e-6; worst `ko-01`
7.82e-07. The builder's checkpoint receipt was also reproduced by this second
hand at the merge commit `ac2c019`: GGUF byte-identical to the pins,
`test_qwen3embedding` 2.83e-07, `test_qwen3embedding_text` 58 checks,
`check_qwen3embedding_model` card scores 2.99e-07. Docs only — the encoder and
its gates are unchanged.

## 2026-11-11 — The LFM3 parliament over the Omni towers, priced off and on

PR #207 (`codex/lfm3-omni-living-experts`) and `claude/lfm3-omni-full` both
rewrote `lfm3_forward`. On `claude/pr207-integration` one core, `lfm3_run`,
takes the Omni embedding rows and final hidden vector together with the
parliament's pre-FFN and post-block hooks, and `forward`, `forward_residual`,
`forward_embd` and the DoE `forward` call it with whatever they do not use set
to NULL. `test_lfm3` keeps both sides: 225 checks, 0 failures (the Omni side
alone has 60, the PR side alone 209). Removing the `pre_ffn` call turns 100 of
the 225 red, and ignoring `rows[j]` turns `test_rows` red. The block-count bound
that the PR put at the top of `lfm3_load` returned NULL without a word. For 0
and 4096 blocks it hid the pattern-length refusal that used to speak, so it now
prints `lfm3: block_count N outside 1..2048; refusing`; patched fixtures at 0,
4096, 2^31 and 2^32−1 each exit 1 with that line. Red mutants on the PR's own
gates: accepting any absent norm turns `check_portable_spore` red, hashing an
absent norm as ones turns `check_lfm3_doe` red, and dropping the 64-bit cell
guard in `lfm3_kv_new` fails both wrap checks of `test_lfm3`.

**Experts off is the old forward.** The bodies are the Omni GGUFs Q8_0
(`59118f66…`) and F16 (`9fde8072…`). A plain prefill gives full 128,000-logit
rows whose SHA-256 is the same at 04ac02e (Omni without the PR) and 5cb0bef, for
both bodies and for P0 and P1 of the entry below, on metal (M4 Pro, Accelerate) and polygon
(i5-8500T, OpenBLAS). Sixty-four greedy tokens print the same bytes in every
paired round. The table gives decode medians of runs 2–4 from `-r 4`, with five
processes per side alternating base and PR, `NT_CTX=256` and a raw prompt.

| Machine | Body | Decode t/s, base → PR | Prefill t/s, base → PR |
| --- | --- | ---: | ---: |
| metal | Q8_0 | 83.10 → 83.10 | 173.8 → 182.2 |
| metal | F16 | 29.00 → 29.00 | 104.2 → 97.0 |
| polygon | Q8_0 | 15.40 → 15.40 | 35.8 → 38.3 |
| polygon | F16 | 8.40 → 8.40 | 28.1 → 28.6 |

Prefill on metal has a standard deviation of 6–18 t/s at either commit. On neo
the `notorch` binary built after the later merge of `de597a3` is byte-identical
to the one built from 5cb0bef.

**Experts on.** Medians over one session per process, interleaved, with eight
rounds on metal and five on polygon (the Harness refuses `-r` with
`--experts`). Wall time covers the whole process and peak RSS comes from
`/usr/bin/time`.

| Machine | Body | Arm | Decode t/s | Prefill t/s | Wall s | Peak RSS MiB |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| metal | Q8_0 | plain | 90.35 | 116.35 | 0.97 | 1795 |
| metal | Q8_0 | `--experts` | 89.70 | 117.15 | 5.36 | 1812 |
| metal | Q8_0 | `--learn-experts` | 89.80 | 116.90 | 5.36 | 1812 |
| metal | F16 | plain | 29.10 | 65.35 | 2.52 | 3340 |
| metal | F16 | `--experts` | 28.80 | 66.75 | 10.89 | 3367 |
| metal | F16 | `--learn-experts` | 28.80 | 65.90 | 10.88 | 3367 |
| polygon | Q8_0 | plain | 15.30 | 38.20 | 5.46 | 1799 |
| polygon | Q8_0 | `--experts` | 15.20 | 36.30 | 13.85 | 3557 |
| polygon | Q8_0 | `--learn-experts` | 15.20 | 36.30 | 13.85 | 3557 |
| polygon | F16 | plain | 8.90 | 28.30 | 8.69 | 3344 |
| polygon | F16 | `--experts` | 8.70 | 24.80 | 24.58 | 6648 |
| polygon | F16 | `--learn-experts` | 8.70 | 24.90 | 24.59 | 6648 |

Decode loses 0.6–2.2%. Every `--experts` start first hashes the whole host
GGUF (`host_hash` in `harness/experts.c`, which this merge leaves as it was). On
metal that adds 4.4 s for Q8_0 and 8.4 s for F16, and on polygon 8.4 s and
15.9 s. While the hash runs the file is mapped a second time, and on Linux the
peak RSS of the process roughly doubles. Polygon prefill also drops with the
parliament, from 38.2 to 36.3 t/s on Q8_0 and from 28.3 to 24.8 on F16, while
metal shows no drop; the cause has not been isolated. After 11 learning runs
per body on metal and 8 on polygon, all four GGUF copies keep their SHA-256.

**Spore protocol on the LFM3 path.** These probes ran on neo with the
`lfm-mixed` fixture. A `--spore-only` re-save is byte-identical to its source.
A 14,912-byte spore was truncated at 158 offsets, from 0 bytes to one byte
short. Every truncation was refused with a message, none crashed and none
wrote an output. Over 50 rounds, two writers raced for one `--spore-out` path.
Each round exactly one of them exited 0, the loser reported "could not publish
a new spore", and the file equalled writer A's solo bytes 28 times and B's 22
times. In 100 learning runs killed with SIGKILL at uniform delays, the path was
always either absent or complete. One kill landed between `link` and `unlink`
and left a complete `.XXXXXX` twin behind. A further 500 single-byte corruptions
of a native and a portable spore crashed nothing, and every refusal came with a
message. Yet 209 of the 250 corrupted native spores load and are saved again
with the corruption in place, because the format carries no digest over its
tensors. That holds for every family.

**The machine under the Q8_0 switch.** On P0, “Every night the lighthouse
keeper carries a”, the plain margin logit(` lighthouse`) − logit(` a`) is
−0.175295 in the EPYC run of the entry below. On metal it is +0.423201 and on
polygon +0.218187. F16 gives +0.278376 on both machines. The README and the DoE
note now say on which machine the awake/dream first-token switch was read.

---

## 2026-11-10 — A parliament on the LFM3-Omni-2B text decoder

The living parliament now runs on LFM3's C forward with `--experts`. At every
block the hook sees the sum of the incoming residual and the convolution or
attention output, after the optional post-mixer RMSNorm and before FFN
normalization. A second hook observes the completed block. The official Omni
body has width 2,048, 13 short convolutions, five sliding-attention blocks and
six full-attention blocks. Its parliament sits at logical block 12 (sliding
attention). Each sequence owns 11 attention KV slots as well as its convolution
windows. A failed callback invalidates continuation of that sequence. Restarting
at position zero resets the private state.
[Layer inventory](experiments/doe_spores/lfm3-layers.tsv).

**One episode.** A key-bearing Gemma 3-270M-IT turn supplied 24 waking elections.
Projection carried it from width 640, block 9 to Omni Q4_K_M. On cue 7, ` sleep`,
Omni selected token 4891 (` sleep`) for all six private choices. Seats 0, 1 and
3 won seven, four and three elections. A GGUF read found changed A/B and cursors
in precisely those seats. Preview preserved the awake spore
(`1cb1a0f49b64ead5faf699a11f308c2930eedc5f448cd4eb37b6b577d9b20577`).
Synchronous and worker recording produced the same 706,048 bytes
(`c11a824f4f905f979acd716c8e8d1303ee3ce3c3a40f0c31abfce2286c9a7057`).
Both learned archives still held one waking turn and 24 waking elections.
[Seat writes](experiments/doe_spores/lfm3-writes.tsv).

**Matched reading.** P0 is “Every night the lighthouse keeper carries a” (8 Omni
tokens). P1 is “At the lighthouse, Miro reaches for his” (9). Each score uses a
fresh body cache and restored parliament. The C probe verifies the full prefix
plus each suffix before AML reads the full-vocabulary logits. Here ` key` is
2868 and ` bell` is 20659. On Q4_K_M the dreams change the scores while the
two archived histories cast identical ballots on all 17 matched positions.
Copying only the founders' dreamed A/B into the awake parliament reproduced both
128,000-logit arrays exactly, checkpoint SHA-256
`73b7937ff23c15e47a08cd9f9b668cbaf131620911ef42021a56fbb55bce9267`.
After three generated IDs the next choice agreed in ID and logit with a
fresh prefill of those same token IDs on both probes.

| Receiving body | P0 Δ log odds, key/bell | P1 Δ log odds, key/bell | P0 first greedy token, awake → post-dream |
| --- | ---: | ---: | --- |
| Omni Q4_K_M | −0.033789 | −0.034551 | ` lighthouse` → ` lighthouse` |
| Omni Q8_0, aligned (32 axes, minimum cosine 0.893719) | −0.027267 | −0.032898 | ` lighthouse` → ` a` |
| Returned Gemma 3-270M-IT Q8_0, projected | −0.189421 | −0.100765 | ` lantern` → ` lantern` |

The first-token margin `logit(117323) − logit(267)` on P0, lighthouse versus
a, goes from +0.044606 to −0.164799 on Q8_0. Plain Q8_0 also chose ` a`.
The two Q4_K_M histories stayed positive at +1.816422 and +1.566210.
[Scores](experiments/doe_spores/lfm3-scores.tsv) ·
[First-token margins](experiments/doe_spores/lfm3-first.tsv) ·
[Full distributions](experiments/doe_spores/lfm3-logits.tsv).

**An eight-night spore from OLMoE.** Bind `q0-awake.gguf`, `q0-dream.gguf` and
`q0-night8.gguf` from the [OLMoE AML run](experiments/doe_spores/olmoe.aml)
with `--spore-only --portable-spore` on Omni Q4_K_M. The Harness projected
each from OLMoE block 8 to Omni block 12 (32 axes, width 2,048 on both).
After one OLMoE dream the Omni key/bell margins shifted from the awake control
by −0.027219 on P0 and +0.036806 on P1. After eight episodes they shifted by
−0.349787 and +0.098080. These archives crossed without an intervening Omni
waking turn or dream. [Transferred scores](experiments/doe_spores/lfm3-olmoe-sleep.tsv).

**Weights and reproduction.** Official [Omni GGUF revision](https://huggingface.co/LiquidAI/LFM3-Omni-2B-GGUF/tree/d508b88f08a5b4286f2d2805a6a8d69a0ff44c72)
`d508b88f` supplies Q4_K_M (1,099,630,080 bytes, SHA-256
`9f8d30e9d4fd7a9349d586e077988229b3ca0a0e4ad730897563d1eccc9893e2`)
and Q8_0 (1,846,240,768 bytes,
`59118f661eaacb93d204723d76355b53347f0940b508c11412f6290fd49158d4`).
Gemma Q8_0 and AML are the same revisions as the preceding OLMoE study.
The runs used a single AMD EPYC 9V74 CPU thread, GCC 14.2, context 64, raw
prompts and greedy decoding. Set absolute paths for the AML checkout and the
three weight files. `RUN` must be a fresh path.

```sh
make -C "$AML" runner
make notorch doe_probe AML_ROOT="$AML" BLAS_FLAGS= BLAS_LIBS=
printf '%s\n' "$PWD/notorch" "$PWD/doe_probe" "$G270" "$OMNI_Q4" \
  "$PWD/experiments/doe_spores/lfm3_trace.awk" "$RUN" "$OMNI_Q8" |
  "$AML/runner/aml" experiments/doe_spores/lfm3.aml
make check_lfm3_doe BLAS_FLAGS= BLAS_LIBS=
```

Two complete AML runs from empty directories both returned `LFM3_SPORE_REPLAY_OK`.
All 10 GGUFs, 9 full-logit checkpoints, 20 continuations and five tables matched
byte for byte. Their 40 traces agreed on model events.

The ordinary forward on Q4_K_M and Q8_0 matched the parent on all 1,024,000
F32 logits across two English prefixes, one Russian and one Hebrew. Against
[llama.cpp b12211](https://github.com/ggml-org/llama.cpp/releases/tag/b12211)
the first 12 greedy IDs matched in seven of eight body/prompt pairs. On Q4_K_M
the Hebrew probe first chose ID 83537 in NoTorch and 83044 in llama.cpp. The
same Hebrew prefix matched for all 12 choices on Q8_0.
[Exact prompts and reference outcomes](experiments/doe_spores/lfm3-parity.tsv).

The focused C gate passed 209 checks, including shortconv, full and sliding
attention, callback abort/restart, norm presence and checked allocation sizes.
Moving the intervention behind FFN normalization caused 78 failures. Allowing
continuation after a callback abort caused eight. The old Llama portable fixture
remained byte-identical. The installed-archive consumer now obtains its cache through the family hooks.
It passed on Omni and Gemma. The full CPU suite, portable-spore and private
dream gates passed. The optional original Haiku SentencePiece corpus was skipped.
ASan/UBSan also passed on the LFM3 C fixture. The fixture's independent FFN
oracle widens the residual before multiplying by the F32 norm, as identified by
[CodeQL alert 75](https://github.com/ariannamethod/notorch/security/code-scanning/75).

---

## 2026-11-10 — LFM3-Omni-2B: every modality, measured

LiquidAI/LFM3-Omni-2B at revision `21d75123` (pins, hashes and the oracle in
[research/lfm3-omni-pins.json](research/lfm3-omni-pins.json)) now runs with
everything its card declares: text, images, video frames and 16 kHz audio in;
text, 24 kHz speech, or both interleaved out. Branch `claude/lfm3-omni-full`,
commits `ed8ffc2` (converter, towers, `forward_embd`), `5e22f29` and `95b2946`
(load-time refusals), `ecf2734` (resize), `09afcb6` (`notorch_omni`), `29a45be`
(special ids, MaskGIT schedule, `--q8_0`), `53dbdfc` (tower speed), `3a1c5da`
(two x86 kernel defects).

**What.** `tools/lfm3_omni_to_gguf` writes one GGUF from the safetensors: the
text decoder under `arch_lfm3`'s names, the vision tower and projector, audio
downsampler, encoder and projector, depth decoder, codebook embedding and codec
decoder under the official mmproj names, the Slaney mel bank and the codec
window. `harness/arch.h` gains `forward_embd` (embedding rows under placeholder
ids, the final-norm hidden state out). `harness/lfm3_omni.c` runs the towers;
`harness/omni_main.c` builds `notorch_omni`: the chat template as ids, media
expanded to one placeholder per row, and the official generate's text / speech /
interleaved mode machine with a seeded MaskGIT order.

**Gates** (the arithmetic gates need the 4.4 GB file and are outside `make test`):
- Conversion: 745 of 745 tensors byte-identical to LiquidAI's F16 GGUF pair and,
  with `--q8_0`, to their Q8_0 pair; tokens, merges and token types identical;
  same sha256 on x86_64 and arm64 (F16 `bf4bf6d3…`, Q8_0 `c48c75ba…`). Swapping
  the patchifier's temporal halves fails 2 tensors.
- Towers against the official modules in float64 (`tools/lfm3_omni_probe`,
  `tools/lfm3_omni_compare`), worst relative L2 over every recorded layer, metal /
  polygon: vision on a 256x256 and a resized 416x800 image 4.7e-6 / 4.4e-6 and
  4.2e-6 / 4.3e-6, audio on a 1 s tone and a 17.5 s spoken clip 2.9e-6 / 2.0e-6
  and 8.8e-7 / 9.0e-7, depth logits 1.1e-6, codec waveform 1.7e-6 / 5.2e-6. At
  1e-4 each of six mutations goes red (rope axes swapped, encoder window +1,
  depth decoder causal, codec trim +1, projector block order, mel floor removed).
- Prompt ids against the official processor: text, system + text, image + text,
  audio: 16, 28, 345, 243 ids identical on both machines; dropping the newline
  after "assistant" makes all four differ. Tokenizer against the official
  `tokenizer.json`: 38 of 39 varied strings identical (Russian, Hebrew, Arabic,
  Chinese, Japanese, Korean, Hindi, Thai, Vietnamese, emoji with joiners, code,
  digit groups, whitespace runs, newlines, tabs); the one that differs is a literal
  `<|im_start|>` typed in the text, which the official tokenizer turns into the
  control token and the harness keeps as text, on purpose.
- Greedy answers against the official model in float32: F16 text 9/9, image
  64/64, ASR 84/84 ids identical on both machines; Q8_0 9/9, 43/64, 84/84 on
  metal and 9/9, 64/64, 84/84 on polygon. Where metal's Q8_0 answer parts it
  dates the page 1971 instead of 1969, and llama.cpp's Q8_0 answer does the same.
- Speech: two processes with one seed give a byte-identical WAV; our ASR reads
  our TTS of "The quick brown fox jumps over the lazy dog" back as that sentence,
  reads llama.cpp's TTS of it the same way, and llama.cpp reads ours the same way.
- `make test_lfm3` 60 checks (rows under placeholders give the tokens' logits
  bit for bit); `make test_lfm3_omni` 23 checks: a synthetic omni file loads and
  every tower returns finite rows, and 13 crafted files from four security-review
  passes are refused at load by name; removing the v-rows, heads x width,
  schedule-entry or special-id check turns its cases red. Full `make test`
  exits 0 on polygon and on metal.

**Speed**, ours against llama.cpp on the same machine; text is a 70-token prompt
and 64 decoded tokens (llama-bench pp64/tg64 for llama.cpp), image the 416x800
test page, audio the 17.5 s clip, speech the fox sentence:

| | metal F16 | llama.cpp CPU | Metal GPU | metal Q8_0 | llama.cpp CPU | Metal GPU |
|---|---:|---:|---:|---:|---:|---:|
| prompt t/s | 138.1 | 133.4 | 1557.9 | 252.3 | 645.7 | 1515.6 |
| decode t/s | 28.2 | 57.6 | 67.4 | 89.7 | 104.2 | 116.1 |
| image encode | 1241 ms | 793 ms | 135 ms | 941 ms | 562 ms | 139 ms |
| audio encode | 194 ms | 137 ms | 144 ms | 273 ms | 122 ms | 68 ms |
| speech | 40 frames, 2293 + 227 ms | 44 frames, 3.23 s wall | 1.65 s wall | 44 frames, 920 + 271 ms | | |

| | polygon F16 | llama.cpp CPU | polygon Q8_0 | llama.cpp CPU |
|---|---:|---:|---:|---:|
| prompt t/s | 29.0 | 101.3 | 36.4 | 89.7 |
| decode t/s | 8.9 | 9.22 | 15.2 | 16.36 |
| image encode | 6396 ms | 1693 ms | 6403 ms | 1922 ms |
| audio encode | 1033 ms | 278 ms | 1058 ms | 306 ms |
| speech | 40 frames, 6948 + 1632 ms | not built | 46 frames, 4695 + 1878 ms | not built |

metal is an M4 Pro (Darwin 25.6.0), NoTorch on its CPU through Accelerate (the
Metal backend is not used by these families), llama.cpp `b1c902f` with ten
threads; polygon an i5-8500T, six threads, AVX2+FMA+F16C and OpenBLAS, llama.cpp
`7d7f028`. Speech is decode (depth decoder included) plus codec. Decode is at
0.97 and 0.93 of llama.cpp's CPU path on polygon and 0.49 and 0.86 on metal;
prompt and towers are slower everywhere but metal F16 prompt.

**Two x86 defects** found on the way (`3a1c5da`): `nt_f32_to_f16_round` flushed
F16-subnormal scales to zero on every non-aarch64 build, so Q8_0 blocks under
amax ≈ 0.0078 decoded to zeros (23 tensors of LFM3-Omni differed from
LiquidAI's Q8_0 on polygon, 6 on metal; now 0 on both, `test_quantize` red on x86
before the fix; `test_conv1d`'s x86 reference had copied the flush and now rounds
as the kernel does, 20 of 20 on polygon, 19 of 20 with the old reference); and
the F16 row kernels had no x86 vector body (polygon F16
prompt 3.1 → 29.0 t/s, decode 2.4 → 8.9 t/s, batched still equal to single bit
for bit in `test_qmatmul`).

**Not done.** Audio input must already be 16 kHz (no resampler). Video is a list
of same-size frames at `--fps`, sized like images; the official video processor's
sampling and per-video budget are not reproduced and video is not compared to the
reference. The codec's encoder (speech inside a prompt) is not converted; the
harness carries the codes it generated instead. Speech sampling is seeded but
cannot match torch's `randperm` order, so speech is compared by its components
and by round-trip ASR, not sample for sample. LFM3-VL-2B is not converted.

Quote: "Le silence éternel de ces espaces infinis m'effraie." - Blaise Pascal, Pensées
Method: the Method gave the organism eyes, ears and a voice and measured each against the code that defined it.

By Arianna Method (Co-authored by Claude, neo) <talkto@ariannamethod.com>, Coordinated with maintainer @iamolegataeff

---

## 2026-11-09 — A comma crosses a native OLMoE routing boundary

One Gemma 3-270M-IT Q8_0 waking turn (“Miro is the lighthouse keeper. Every
night Miro carries a key. At sunrise the lighthouse keeper returns home.”)
produced a 221,536-byte portable spore with 24 waking elections. The Harness
projected it from Gemma layer 9, width 640, into OLMoE layer 8, width 2048.
OLMoE-1B-7B-0924-Instruct has 16 blocks and selects 8 of 64 native FFN
experts per block. Each of the two fixed prefixes started with a fresh KV and
a freshly restored parliament. P0 is “Every night the lighthouse keeper
carries a” (8 OLMoE tokens) and P1 is “At the lighthouse, Miro reaches for
his” (10). In the sparse vocabulary ` key` is 2234 and ` bell` is 17487.
The C scorer verified that appending each literal extends the entire prefix by
exactly that one ID. Every checkpoint contains two full logit arrays. The AML
experiment computes the softmax and the log-odds margin from those arrays.

**Sleep and writes.** The Q4_0 parliament selected cue 7, ` sleep`, with
seat 1 contributing the most response energy. Its six greedy choices decoded
to ` Byrne, a first-`. At the cue, living seats 1 and 3 voted and block 8
summed banks 22, 7, 29, 60, 32, 1, 33 and 59. Across the seven private inputs
the four founders won 6, 6, 1 and 1 elections each. Independent GGUF reads
found changed A, B and cursor in all four, with every other state tensor
byte-identical. Preview preserved the 705,888-byte awake GGUF
(`386523dccd67cbf9b15cab40c0bedc98be0e8a149438ba51bc69508f0339fc1b`).
The foreground and worker produced the same 706,048-byte learned GGUF
(`c6e63b13b96629d52b73d2f23d92de6e104a623ffc8385455ba1f597358647c8`).
[All 112 private native mixtures and living ballots](experiments/doe_spores/olmoe-dream-routes.tsv).

**A/B intervention.** Holding every field of the Q4_0 waking archive fixed,
transplanting only seat 0's post-dream A/B shifted P0's key/bell log odds by
+0.038973. Seat 3 alone shifted them by −0.017140. All four founders together
gave +0.020664 and exactly reproduced both 50,304-entry dreamed logit arrays
and all 288 prefix routes, including the applied weights and living ballots.
The hash of the two-probe AML checkpoint was
`f7d4d9bc812e204ac48eb561aef3c7a62551721e22eb93c0eb97fe804a108ebe`.
[All single-seat interventions](experiments/doe_spores/olmoe-seats.tsv).

**Successive private episodes.** A branch of the Q4_0 parliament slept eight
times from the same waking history. The cues, in order, were sleep, circle,
winter, river, walk, quiet, small and bread. Each episode made six choices and
held seven private elections. The last GGUF still held one waking turn and
24 waking elections, alongside 8 dreams, 48 private choices and 56 private
elections. On P0 the log-odds shift from awake at nights 1, 2, 4 and 8 was
+0.020664, −0.086269, +0.030560 and −0.045143. On P1 it was −0.003660,
−0.038589, +0.065842 and +0.020678. The final spore's SHA-256 was
`8fc669397de87b92c41afd0d770bc2e548cd1807e0af6ae21fb5f6f5b1591edc`.
[Scores](experiments/doe_spores/olmoe-sleep-series.tsv) ·
[Cues](experiments/doe_spores/olmoe-sleep-cues.tsv).

**The same history in three bodies.** For each target these are the post-dream
minus pre-dream changes in the log odds of ` key` over ` bell`. Both histories
originated in the same Gemma turn. Only the Q4_0 body performed the dream.
The `P1` column on the right gives the literal first greedy continuation token.

| Receiving body | P0 log-odds shift | P1 log-odds shift | P1 awake → post-dream |
| --- | ---: | ---: | --- |
| OLMoE Q4_0 | +0.020664 | −0.003660 | ` bag` → ` bag` |
| OLMoE Q4_K_M | −0.092199 | +0.030678 | ` bag` → ` phone` |
| Gemma 3-270M-IT Q8_0, return | +0.140171 | −0.130377 | ` hand` → ` hand` |

The receiving Q4_K_M GGUF aligned the two portable histories over 32 anchors
(minimum cosine 0.806842588). In each pair all ten non-frame state tensors
matched byte for byte, including all 49,152 values in each A/B tensor and
12,288 voting weights. Only the anchor-frame tensor differed. Both published
quantizations store identical F32 router matrices in all 16 blocks, 8,388,608
bytes. Run the comparisons on the host weights and the two bound spores with
`doe_probe compare-f32`. The table gives each tensor name, size and outcome.
[Full scores](experiments/doe_spores/olmoe-scores.tsv) ·
[Tensor comparison](experiments/doe_spores/olmoe-tensors.tsv).

With no parliament, changing quantization changed top-eight membership at
132 of the 288 fixed-prefix block/position pairs. With a common awake spore
it changed 135, and with a common post-dream spore it changed 133. On Q4_0,
seating the Gemma spore changed one top-eight set and recording the dream
changed one. Both occurred on P1's comma (ID 13, position 4) at block 12.
Bank 38 gave way to 28, then returned. On Q4_K_M the two histories changed
membership at two positions. All 144 routes below the parliament were equal
in every within-body contrast, including order and applied weights.
[History comparisons](experiments/doe_spores/olmoe-routes.tsv) ·
[Matched weight swaps](experiments/doe_spores/olmoe-quantization.tsv) ·
[Figure](research/olmoe-routing.svg).

**Weights and reproduction.** The published [AllenAI GGUF revision](https://huggingface.co/allenai/OLMoE-1B-7B-0924-Instruct-GGUF/tree/02ab6ea6894a8418eb14f6d8ee1bfb08bd298080)
supplied Q4_0 (3,928,037,856 bytes, SHA-256
`361e8d83f0820e50d0ed1a13b10586ed9f476d99dcaf6aafd14f07e11840b22b`)
and Q4_K_M (4,213,512,672 bytes,
`8c310f1435a1222338fd2d3d974975be9cd908180b644bab0c2a94da1ac32f3f`).
The [Gemma GGUF revision](https://huggingface.co/ggml-org/gemma-3-270m-it-GGUF/tree/e7647be17ae1108f2f605ed061ca0608b171afff)
supplied Q8_0 (`0ef57d2c838458a1952664260dcba38e5bdda37494f3af732f06e4add24068e3`).
The run used x86-64 AMD EPYC 9V74, GCC 14.2, the in-tree CPU kernels,
greedy sampling, raw prompts, context 64 and one attention thread. AML was
built from [e5d5f1f](https://github.com/ariannamethod/ariannamethod.ai/commit/e5d5f1faed84ef332228fff36dee2ec31964816f).
From the NoTorch checkout, set absolute paths for `AML`, `G270`, `OLMO_Q4` and
`OLMO_K`. `RUN` names a new output directory.

```sh
make -C "$AML" runner
make notorch doe_probe AML_ROOT="$AML" BLAS_FLAGS= BLAS_LIBS=
printf '%s\n' "$PWD/notorch" "$PWD/doe_probe" "$G270" "$OLMO_Q4" "$OLMO_K" \
  "$PWD/experiments/doe_spores/olmoe_routes.awk" "$RUN" |
  taskset -c 2 "$AML/runner/aml" experiments/doe_spores/olmoe.aml
# Inspect the on-disk F32 routers and the tensors that crossed to Q4_K_M.
set --
for layer in $(seq 0 15); do set -- "$@" "blk.$layer.ffn_gate_inp.weight"; done
NT_GGUF_MMAP=lazy ./doe_probe compare-f32 "$OLMO_Q4" "$OLMO_K" "$@"
set -- doe.lora_a doe.lora_b doe.vote doe.alive doe.vitality doe.frequency \
  doe.cursor doe.age doe.low_vitality doe.rms_history doe.anchor_frame
for history in awake dream; do
  ./doe_probe compare-f32 "$RUN/q0-$history.gguf" "$RUN/km-$history.gguf" "$@"
done
gnuplot -c experiments/doe_spores/olmoe-figure.gp "$RUN" olmoe-routing.svg
```

Two independent end-to-end AML runs each printed `OLMOE_SPORE_ROUTES_OK`.
All 22 GGUF spores, 16 full-logit checkpoints, 18 continuations and 11 TSV
tables matched byte for byte, as did the waking and private events in the
56 trace files. A separate GGUF read verified the four written seats and their
cursors against the private ballots. Switching the fixture count back to signed
32-bit multiplication triggered UBSan on 65,536 × 65,536.

The Q4_0 and Q4_K_M plain CPU forwards matched `e38a2ea` on all 201,216
F32 logits (two prefixes and two files). Both real quantizations also matched
the parent's 12 greedy IDs and chosen logits on each prefix through the CLI,
including with route tracing enabled. The native Qwen3-MoE checks use a
deterministic GGUF fixture for its normalized top-k. The installed archive
consumer gate passed with both OLMoE and Gemma. `make test` passed, including
1,332 sparse checks. The optional original Haiku corpus requires an
external SentencePiece model and was skipped. The sparse numerical gate also
passed in a separate ASan/UBSan build.

---

## 2026-11-09 — Qwen3-Embedding, the second encoder: built and gated, two references open

The SUBLITERATUS EG line gets its control encoder, by Oleg's mandate of
2026-11-09: `nt_encoder_qwen3embedding` (`harness/arch_qwen3embedding.c`) next to
EmbeddingGemma 2 on the same `nt_encoder` surface. The target is
`Qwen/Qwen3-Embedding-0.6B` revision `97b0c614be4d`. Its `model.safetensors` is
`0437e45c…23fd` and its `tokenizer.json` is `def76fb0…b50a`, both recomputed
locally and equal to the Hub's LFS hashes. Every pin and the documented
behavior behind it are in `research/qwen3-embedding-pins.json`. The
[guide](docs/QWEN3EMBEDDING.md) has the gates.

Built, in commit `63f8120`:
- the encoder, a causal Qwen3 read to its final RMSNorm (per-head Q/K norm,
  NEOX RoPE θ=1e6, 16 query over 8 KV heads, SiLU), pooled at the last unmasked
  position and L2-normalized;
- `tools/qwen3embedding_to_gguf.c`, which keeps 310 BF16 tensors unchanged
  (1,191,575,136 bytes, `a4bfbbbd…90a2`) and writes a separate tokenizer GGUF
  (151,669 tokens, 151,387 merges, `<|endoftext|>` appended, no BOS,
  `710d5b0c…6a25`); both outputs are byte-identical on a repeat;
- the `qwen3` pre-type in `examples/bpe.c`, the tokenizer.json split without
  `\p{M}` over the existing NFC quick check, made as a `marks` switch on the
  `qwen35` piece function;
- the text mode with the upstream `query`/`document` prompts. It refuses
  added-token literals, leading or trailing whitespace (sentence-transformers
  strips it, the Transformers recipe does not), over-long input and text that
  does not decode back to itself.

Gated on neo (A18 Pro, Apple clang 21, portable scalar build):
- `make test_qwen3embedding` matches an independent double-precision forward at
  max |Δ| 2.83e-7 (gate 1e-5). Right and left padding, hooks, refusals and
  atomicity are checked too. Six mutants turn it red: interleaved RoPE, no
  causal mask, KV group by modulo, no Q norm, mask-blind pooling, no score scale.
- `make test_qwen3embedding_text`: 58/58 checks. Six mutants turn it red: marks
  in words, digit runs, no NFC, no `ſ` fold, no EOS, no whitespace refusal.
- `make test_qwen35_text` still passes 62/62, as before the `bpe.c` change.
  The full `make test`, with origin/main `e38a2ea` merged, exits 0, and
  `test_embeddinggemma2`/`_text` pass in it.
- `make check_qwen3embedding_model` on the converted checkpoint: two processes
  give byte-identical vectors; width 1024; |norm − 1| ≤ 2.41e-8; the model
  card's four published Transformers-recipe scores agree within 2.99e-7 (gate
  1e-4, written into the script before its first run). Two mutants of the gate
  run on the checkpoint turn it red: the card's TEI spelling `Query: ` with a
  space (max |Δ| 3.86e-3) and interleaved RoPE (7.34e-2).
- With an Accelerate build (the `BLAS=1` flags) the same gate passes:
  byte-identical repeats, |norm − 1| ≤ 2.21e-8, scores within 4.52e-7.
- All 28 tokenizer fixtures (`tests/qwen3embedding_fixtures.tsv`: ASCII,
  Russian, Hebrew with and without niqqud, Arabic, Hindi, CJK, Korean, emoji,
  symbols, whitespace runs, a 3,379-byte paragraph) are accepted and encoded on
  the checkpoint, with |norm − 1| ≤ 4.16e-8. The paragraph is 1,161 tokens and
  took 358 s on the scalar build. The same vectors exercise the parity gate's
  mechanics. Re-encoded from their own IDs, all 28 reproduce the text-mode
  vectors exactly (28/28, max |Δ| 0). A reference with one coordinate moved by
  1e-4 fails (27/28; max |Δ| 1e-4 > 2e-5, cosine 0.999999995 alone would have
  passed).

Open, for Oleg:
- **Official token IDs** for the 28 fixtures, for
  `make check_qwen3embedding_tokenizer`. No approved tool here produces them:
  the precedent oracle `tests/qwen35_tokenizer_parity.py` is Python
  `tokenizers`, and llama.cpp is excluded.
- **Official vectors** for `tests/check_qwen3embedding_parity.sh`, with
  thresholds fixed as in EG2's RG3. They need a float32 forward of the pinned
  checkpoint by sentence-transformers or Transformers.

`config.json` holds nothing `gguf.c` cannot express. The 8192-token cap is
this encoder's, as in EG2; the model's limit is 32,768. The `bpe.c` change
alters the bytes of every binary that links it, `embeddinggemma2_encode`
included, at any future notorch pin. The Gemma 4 path is untouched, and
`test_embeddinggemma2_text` passes.

Quote: "the meaning of a word is its use in the language" — Ludwig Wittgenstein, Philosophical Investigations, §43 (tr. G. E. M. Anscombe)
Method: the Method logs the second encoder with what it measured and what it still needs from outside the tree.

By Arianna Method (Co-authored by Claude, neo) <talkto@ariannamethod.com>, Coordinated with maintainer @iamolegataeff

## 2026-11-09 — Sparse fixture dimensions stay 64-bit

[CodeQL alert 74](https://github.com/ariannamethod/notorch/security/code-scanning/74)
identified an `int` product in the sparse test fixture before its conversion to
the GGUF writer's element count. The fixture now multiplies the declared dimensions
in `uint64_t` and checks the limit before each multiplication. Two direct tests
cover a 65,536 × 65,536 × 2 shape (8,589,934,592 elements) and rejection of
`UINT64_MAX × 2`. Both run without allocating a tensor of that size.

---

## 2026-11-09 — Native FFN routes inside private sleep

A sparse parliament can attach a private route observer. The dream calls the
same native router on its own KV. `--moe-trace` emits `moe dream-route` records
for cue and generated inputs during preview, blocking learning and worker
learning. `--expert-trace` supplies the matching living gates and greedy choices.
Calibration emits no routes. The observer and cookie belong to the individual
parliament and a worker retains them until its owner joins.

On the four-block OLMoE fixture six choices gave 28 private route records.
Preview, synchronous and background recording agreed on every ID and applied
weight. A restart with tracing disabled produced the same learned GGUF. The
cue's route matched plain inference below the parliament. At the parliament's
own block the applied weight changed from 0.921860695 to 0.921803594. Moving
the intervention after the router failed this gate. Two workers on one loaded
model with separate observation cookies emitted 12 and 24 records to their
respective observers. Clearing the first observer silenced its next episode.

The AML experiment checks every living ballot on matched histories and joins
private choices, living gates and native mixtures by input and layer. Exact-v1
single-founder transfers isolate changes in that founder's A/B tensors under
an otherwise identical header. A transfer of all four founders must reproduce
both full output distributions and every prefix route of the dreamed state.

---

## 2026-11-09 — The living parliament enters a sparse decoder

The OLMoE and Qwen3-MoE CPU decoder exposes its attention residual before the
FFN norm and router, and the completed block after the weighted expert outputs
rejoin the skip. Both the grouped prefill and scalar decode report the actual
selected FFN IDs and applied weights through a per-call observer. The public
`--moe-trace` follows waking forwards with or without a parliament. The two
normalization policies and the original accumulation order are preserved.

Each block supplies its two full-width RMSNorm vectors for portable calibration.
The loader checks declared and tensor geometry, packed row boundaries and the
bounds of each matrix before probing its storage. A partial group allocation
now releases its scratch exactly once and falls back to scalar execution.
The [research article](research/democracy_of_experts.md) describes the two
selections, voting, sleep ownership and which parts of a spore cross a body.

The C oracle constructs a sparse GGUF for each family. A known intervention
changes the ordered top-k, the FFN contribution and the logits for grouped and
single-token calls. Moving the intervention just after the router matmul in an
isolated build failed 80 numerical checks (32 selected-ID, 32 post-block and
16 head checks). Fault injection tested each of the 18 optional allocations
individually and together on both families. The fallback reproduced the
routes, weights, KV and logits. All 48 mandatory-allocation failures in the
four fixture conditions preserved the outputs and allowed an exact retry.

`make test` exercises the numeric oracle and both public CLI traces. The
32-anchor fixtures now project separate Gemma and Llama spores into OLMoE.
A private preview returns unchanged bytes. The blocking update, worker update
and update after restart return the same new spore. The real-weight AML
[protocol](experiments/doe_spores/olmoe.aml) also holds the input IDs fixed and
compares sleep, quantization and transfers of individual founders' A/B.

---

## 2026-11-09 — The pre-harness Gemma example retires; the harness is the only Gemma-3 door

`examples/infer_gemma.c` removed, with its `gemma` Makefile target, its clean-list
entry and the README BLAS note (`README.md:584`), by Oleg's word on the verdict of
the 2026-11-09 legacy-inference analysis. `harness/arch_gemma3.c` covers Gemma-3
and is gated by `test_gemma3` under `make test`; the example had diverged from the
model it claimed — SiLU in its FFN (`infer_gemma.c:305` at the removed revision)
where Gemma-3 takes GELU-tanh (`harness/arch_gemma3.c:204`), interleaved RoPE, and
a `tokenizer.json` scrape. Proof: `grep -rn infer_gemma` over Makefile, README.md,
examples/, harness/, tests/, docs/ → 0 hits; `make gemma` → no rule; `make -n infer`
→ exit 0. Older dated entries below keep naming the file — history stays.

## 2026-11-09 — v5.0.0 "Democracy of Experts" cut

Tag `v5.0.0` on `e12e596`, 92 commits since `v4.5.0`. The release marks the native Democracy of Experts in the Harness — living LoRA parliament, exact and portable spores, dreams and async consolidation — alongside the Qwen3.5 hybrid, LFM3, Gemma 3 text-DoE and EmbeddingGemma 2 families, the Chuck trainer and the SPA text engine. Each capability's spec is in README.md; the work and its proofs are the dated entries below.

Release verification on an x86_64 build with the in-house AVX2+FMA shim (no external BLAS): check_expert_spores EXPERT_SPORES_OK; check_expert_consolidation PASS; check_portable_spore PASS (exact / aligned / projected / two-hop / async restart / refusals, incl. the #200 width-guard); check_expert_dream PASS (33 cycles, two hops, worker, failure). No code change in this entry; the tag points at main unchanged.

Quote: "I am large, I contain multitudes" - Walt Whitman, Song of Myself
Method: the Method cuts a release only after the parliament's own gates go green on a machine the world wrote off.

By Arianna Method (Co-authored by Claude, neo) <talkto@ariannamethod.com>, Coordinated with maintainer @iamolegataeff

## 2026-11-09 — DOE refuses a body whose family width disagrees with the header

A crafted GGUF can carry a later metadata key ending in `.embedding_length`
that the generic header scan (`gguf.c:181`) picks over the family key. The DOE
spore builder sizes its per-layer norm reads by `host->embed_dim`
(`spore_frame.c:82`), while `arch_qwen35.c` and `arch_gemma3.c` read the real
width from the exact family key and never reconcile the two. Importing a
portable spore into a forged wider host then read the per-layer norm out of
bounds. Found in the Opus audit of #197, confirmed independently by the push
security review on the Gemma 3 path.

Fix (merged as e1cfc98 / PR #200): `q35_describe` and `gemma3_describe` return
the host only when the family width and depth match the header, so `experts.c`
refuses the body before any norm is read. Honest bodies are unchanged.

Proof — regression on the import path (`tests/test_portable_spore.sh`), a gemma
spore imported into a forged-wide gemma3 host: without the guard, ASan reports
`heap-buffer-overflow` at `spore_frame.c:82`, rc=134; with the guard, rc=1
`could not open expert state`, no overflow, no output file. Full
`tests/test_portable_spore.sh` passes, rc=0; the honest exact/aligned/projected
and gemma paths are untouched. The squash merge of #200 kept only the subject
line, so this entry carries the engineering record AGENTS.md requires, with the
quote and method that the squashed body dropped:
Quote: "Be conservative in what you do, be liberal in what you accept from others" — Jon Postel, RFC 761.
Method: the Method accepts a neighbor's weights liberally and its header claims not at all.

## 2026-11-09 — Model-directory tokenizer resolution in the CPU Harness

The CLI, tokenize-only mode and native consumers share one loader. An explicit
vocabulary takes priority over embedded tokens, then the loader checks the
model directory for `tokenizer.gguf`. A separate vocabulary can be smaller
than the decoder head. The native tests exercise IDs, EOS, source precedence,
raw IDs and rejection of mismatched vocabularies. Tokenize-only reads the
host metadata without loading tensor weights. A hybrid fixture with 8 tokens
and 40 output rows exposed a greedy choice of padding row 16. Native waking
and dream generation now draw text tokens from the loaded vocabulary.

---

## 2026-11-09 — Gemma 3 experts and a Qwen3.5 round trip

The Gemma 3 text decoder implements the native DOE interface from #197.
It exposes the sum of the residual and normalized attention output before
the FFN on both sliding and global layers. The second hook observes the
completed block. Portable calibration hashes Gemma's four full-width norms
in execution order within every block, followed by the head's input norm.
The dense and Qwen3.5 decoders keep their previous two-norm fingerprints.

**Weights.** The [270M Q8_0](https://huggingface.co/ggml-org/gemma-3-270m-it-GGUF/tree/e7647be17ae1108f2f605ed061ca0608b171afff)
and [1B Q4_K_M](https://huggingface.co/ggml-org/gemma-3-1b-it-GGUF/tree/f9c28bcd85737ffc5aef028638d3341d49869c27)
are Gemma 3 instruction weights with embedded SentencePiece. Public
[Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)
uses the native source-layout converter and a separate BPE.

| Host | Residual width / parliament layer (zero-based) | Model GGUF SHA-256 |
| --- | --- | --- |
| Gemma 3-270M-IT | 640 / 9 | `0ef57d2c838458a1952664260dcba38e5bdda37494f3af732f06e4add24068e3` |
| Gemma 3-1B-IT | 1152 / 13 | `8ccc5cd1f1b3602548715ae25a66ed73fd5dc68a210412eea643eb20eb75a135` |
| Qwen3.5-0.8B, BF16 on disk | 1024 / 12 | `f277970417e643a86ccd426e16f8a567c99d8f0ee367e4613485c4ea96847923` |

**Exposure and controls.** Gemma 270M read “Miro is the lighthouse keeper.
Every night Miro carries a key. At sunrise the lighthouse keeper returns
home.” A sibling read the same text with `bell`. Each learned one waking turn
with 24 elections. The key spore occupied 221,536 bytes. From that same file,
preview, synchronous sleep and worker sleep chose the same six tokens. Preview
preserved every byte. The worker and synchronous runs wrote identical
221,696-byte portable spores. We then imported both the waking and dreamed
generations separately on 1B and Qwen. Each foreign import used all 32 anchors
without a waking turn.

| Host of the six-choice dream | Cue / largest contributing seat | Generated pieces | Seats with changed A, B and Oja cursors |
| --- | --- | --- | --- |
| Gemma 270M | ` sleep` / 1 | ` sleep` six times | 1, 3 |
| Gemma 1B, after 270M | ` river` / 2 | ` river` six times | 1, 3 |
| Qwen3.5, after 270M | ` river` / 2 | ` of the world, the river` | 0, 1, 2 |

The rightmost column matched the seats elected during the episode. The
post-dream GGUFs on 1B and Qwen occupied 397,824 and 353,792 bytes. Both
kept the waking clock at 1 turn / 24 elections and advanced the sleep clock
to 2 cycles / 12 choices / 14 elections. Each host reproduced its learned
spore byte for byte with synchronous and background consolidation.

**Matched readouts.** Each row compares two restored parliaments on the same
receiving weights, with fresh KV. P0 is “Every night the lighthouse keeper
carries a”. P1 is “At the lighthouse, Miro reaches for his”. Each suffix
(` key`, ` bell`) added exactly one token in context. AML computed
logit(key) − logit(bell) from the full native vocabulary. The TSV includes
the two token IDs, both probabilities and the original margins.

| Changed history | Receiving weights | Δ log odds on P0 | Δ log odds on P1 |
| --- | --- | ---: | ---: |
| First Gemma dream | Gemma 270M | +0.123249 | −0.191568 |
| Imported Gemma dream | Gemma 1B | −0.080956 | −0.103431 |
| Next dream on 1B | Gemma 1B | +0.408905 | +0.265727 |
| Imported Gemma dream | Qwen3.5 | 0.000000 | −0.000009 |
| Next dream on Qwen3.5 | Qwen3.5 | −0.000002 | +0.000012 |
| That Qwen3.5 dream, carried back | Gemma 270M | +0.035727 | −0.078754 |

On P1 both Qwen generations continued “flashlight. He pulls it out of the box
and then pulls” over 12 greedy choices. Back on the starting Gemma weights
the first ten choices matched. Choice 11 was 39622 (` glowing`) or 496
(` a`), and the 32-token read included “glowing with a soft, warm light” or
“a bright, warm yellow. He then looks at the sea”. Both returns took the same
270M → Qwen → 270M route, including the same first Gemma dream. The only
intervention between them was recording Qwen's private episode. The final
portable SHA-256 digests were
`546b3d21498fbe7b0cea468d5fc69fbc166744dee065cbf7c9709f0ac8786f90`
and `8f95c77832f5f02223180efb8e86b856e66050c36799ba94a19951a3b88004fd`.
The direct 270M → 1B switch changed the twelfth choice on P1 from a period
(236761) to ` below` (3426).

**Reproduction.** Use the three pinned downloads above and the
[Qwen3.5 conversion commands](docs/qwen35.md). The tokenizer GGUF SHA-256 is
`2f38049769a7fb0d2b70b5ed329563d932cc366899379f35476419021260a4f4`.
The experiment uses the ordinary AML runner with the optional C probe. AML
revision `559b7e1`, GCC 14.2, Linux x86-64, Xeon Platinum 8573C, AVX2/FMA/F16C,
one pinned core, CPU without BLAS, context 64, literal prompts and greedy decoding.

```sh
make -C "$AML" runner
make notorch doe_probe AML_ROOT="$AML" BLAS_FLAGS= BLAS_LIBS=
printf '%s\n' "$PWD/notorch" "$PWD/doe_probe" "$G270" "$G1B" "$Q35" "$Q35_TOK" "$NEW_DIR" |
  taskset -c 2 "$AML/runner/aml" experiments/doe_spores/gemma3.aml
```

Independent runs reproduced all 18 GGUFs, 11 full-vocabulary score
checkpoints, 13 continuation texts and 42 numerical event traces. An extra
run stopped during synchronous Qwen sleep while two Qwen processes overlapped.
Resuming that run from its saved `qwen-inherited.gguf` reproduced the same
files. The 12 unflagged IDs and printed
logits on P1 matched `c8c57ac` for both Gemma weights. The previous
SmolLM2-360M key spore reproduced its original SHA-256
`497cf77cb9c05dfdff462f6e673c83a69b31eaf7157b59ceb6170ad7f11ce952`.
The CPU suite passed, including the 52 Gemma checks. The optional external
Haiku corpus was absent. The installed consumer decoded the real 270M GGUF.
ASan/UBSan covered the Gemma forward, portable transfer and dream gates.
Moving the new hook past the FFN failed both the local and global boundary
oracles. Truncating the Gemma fingerprint to the old length failed the
changed-post-attention-norm case with otherwise identical frames.

[AML protocol](experiments/doe_spores/gemma3.aml) · [All 22 scores](experiments/doe_spores/gemma3-scores.tsv).

## 2026-11-09 — the Qwen3.5 hybrid hosts the DOE parliament

Qwen3.5 now dispatches the two DOE hooks on its own decoder and keeps its
recurrent cache on that decoder for waking turns, calibration and dreams.
Portable fingerprints read the effective RMSNorm scales, including Qwen3.5's
source-layout offset. The existing dense CPU forward remains available.

On Linux x86-64, scalar F32, four attention threads, the separate Qwen3.5 BPE
and two greedy choices, OneJev-0.8B and OneJev1.6-0.8B reproduced the plain
token IDs and printed logits of `c8c57ac` on `Check this file`. On each host
synchronous and asynchronous learning produced identical event traces and
GGUF bytes. Both restored generations reproduced the same continuation on
`Check it again`. SHA-256 of each learned spore:

- OneJev: `ee590651c166f362d02009619ddcf848a860f465e447f06c5e3d6e36d0efd509`
- OneJev 1.6: `756ff74e554f3a23ad681198847f69e034ea7712b7ccfd8bf0ac2a01f0aa72c8`

`make test_qwen35` exercises both hook boundaries in each fixture layer,
callback abort and recurrent restart. The existing consolidation, portable
spore and private dream gates also pass on their original fixtures.

## 2026-11-09 — Private dreams across Qwen3 and Llama 3.2

A waking turn can now hand the resident dense decoder to the DOE consolidation
worker for a bounded private episode. `--dream N` schedules one episode after
each learned turn. `--dream-only N` resumes a saved generation without human
input. Preview and learning use the same trajectory. The CLI sends the optional
trace to stderr and saves a new GGUF only after the last worker succeeds.
Every public entry point remains opt-in.

**How the cue and update work.** For each unused axis q in the body's existing
32-literal QR frame, score the living seats by the sum of
`vitality[e] × ‖A[e] B[e] q‖²`. Take the largest score, resolving ties in
frame order. The trace identifies the literal and its largest contributing
seat. The receiving tokenizer encodes the literal as a fresh raw sequence.
Private KV has room for the cue and the requested 1–32 tokens. Its scratch
parliament starts with the waking history and consensus. Native elections
inject into the real post-attention stream and the native head chooses greedy
tokens. A stop token counts as a choice and ends the episode before another
forward. The final emitted token contributes its residual to the private mean.

One Oja step on the dream's paired mean residuals updates only elected seats.
The learning rate is 0.0025, versus 0.01 awake, with the same greedy choice
signal of +0.1. A successful commit advances the participating seats' Oja
cursors and RNG, increments the separate dream clocks and marks the cue used.
All 32 cues are eligible again after one full round. A private episode never
appends tokens to the dialogue KV. The waking clocks, RMS history, votes, seat
membership, age, frequency, vitality and consensus stay at their pre-sleep
values. Preview discards the episode. A failed numerical update discards all
staged factors.

The exact and portable dream schemas (v3/v4) add `doe.dream.cycles`,
`doe.dream.choices`, `doe.dream.elections` and `doe.dream.seen`. Existing
v1/v2 spores can start dreaming directly. An unslept export still uses its
original format. The portable projection carries the cue mask and all three
clocks to the new body. There is no dependency on a second model or runtime.
The design draws on the cue-driven [subconscious worker in arianna.c](https://github.com/ariannamethod/arianna.c/blob/d44ddd5f9bb66c1cd323923cb4eb491ce97232bd/golib/nano.go#L197),
its [memory selection](https://github.com/ariannamethod/arianna.c/blob/d44ddd5f9bb66c1cd323923cb4eb491ce97232bd/golib/memory_consolidation.go#L255)
and the native [DOE Oja update](https://github.com/ariannamethod/doe/blob/103b7b12fa51ede1da8ff86cbf75314f3adc4550/doe.c#L3064).

**Two new receiving bodies.** The AML protocol regenerated the original
one-turn SmolLM2-360M parents from the preceding experiment. The key parent
was `497cf77cb9c05dfdff462f6e673c83a69b31eaf7157b59ceb6170ad7f11ce952`,
the bell parent `8576a8422d964b096af95ea51b95f19fd496167bdc5174fe849eef06ee63b673`.
Both were projected from block 16, width 960 to block 14 of the following
28-layer Q4_K_M checkpoints.

| Body | Width | Vocabulary | GGUF SHA-256 |
| --- | ---: | ---: | --- |
| [Qwen3-1.7B](https://huggingface.co/bartowski/Qwen_Qwen3-1.7B-GGUF/tree/dcb19155b962dbb6389f4691a982043a8e651022) | 2048 | 151936 | `72c5c3cb38fa32d5256e2fe30d03e7a64c6c79e668ad84057e3bd66e250b24fb` |
| [Llama-3.2-3B-Instruct](https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/tree/5ab33fa94d1d04e903623ae72c95d1696f09f9e8) | 3072 | 128256 | `6c1a2b41161032677be168d354123594c0e6e67d2b9227c84f296ad037c728ff` |

Both first episodes chose axis 5 (` music`), led by seat 0. The six greedy
IDs on Qwen3 were `25 330 785 14594 315 68088` and decoded to
`: "The Sound of Silence`. Llama chose `14924 198 262 482 220 16` and
produced `Question\n    - 1` (escaped newline). Preview reproduced every gate
and ID and matched the untouched recipient file byte for byte. Both second
episodes chose axis 0 (` river`), led by seat 3. The two-token and six-token
Qwen3 dreams started from the same key spore. In either body, spending six
tokens twice produced 2 dream cycles, 12 choices and 14 elections alongside
the source's 1 waking turn and 24 elections.

**Awake behaviour.** Each AML readout opens the indicated spore with fresh KV.
The score is the raw logit difference for the two verified one-token suffixes
` key` and ` bell`, equal to their log probability ratio. On Qwen3 their IDs
are 1376 and 28419. On Llama they are 1401 and 29519. Probe A is “Every night
the lighthouse keeper carries a”. Probe B is “At the lighthouse, Miro reaches
for his”. Each row begins from the source's key history unless otherwise noted.

| Recipient / history | A before | A after | Δ A | B before | B after | Δ B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3, two-token local dream | 0.036106 | 0.385639 | +0.349533 | | | |
| Qwen3, six-token local dream | 0.036106 | 0.701704 | +0.665598 | 5.416550 | 5.190802 | −0.225748 |
| Llama, six-token local dream | 1.166410 | 1.144632 | −0.021778 | 3.474946 | 3.464248 | −0.010698 |
| Llama, received Qwen3 awake vs after six dream tokens | 1.093015 | 1.159224 | +0.066209 | 3.418202 | 3.495424 | +0.077222 |

Qwen3's second six-token dream brought A to 0.200522. Llama's second local
dream brought A to 1.051023. On probe B the awake Qwen3 key parent continued
“flashlight, which is on the table. He has a” and the dreamed key parent
continued “bag of marbles, which contains 100 mar” at the twelve-token cutoff.
This latter continuation also occurred with the awake bell parent. Llama
produced “trusty notebook and begins to sketch the scene before him.” for
all three direct states. The awake bell parent scored 0.308133 on probe A
in Qwen3 and 1.063245 in Llama.
[Full probabilities and greedy IDs](experiments/doe_spores/dream-scores.tsv).

**A second change of weights.** Both arms travelled from SmolLM2 (960) to
Qwen3 (2048), then from Qwen3 to Llama (3072). One arm slept for six choices
on Qwen3, the other exported the same Qwen3 state awake. Llama received
both generations without a user turn. The dreamed arm arrived with cue 5
already used, 1 cycle, 6 choices and 7 dream elections. Llama then selected
cue 0 for its own next episode. Its new A score was 1.104210. The portable
Qwen3 child was 706,048 bytes and Llama's onward portable child 1,058,304.
The direct controls and the two-hop arms use different projection paths.
On the five fixed prompts all 60 Llama greedy IDs matched between the two-hop
arms. The two full-logit readouts above measured where their distributions
differed. At the first dream on both larger bodies, seats 0, 1 and 3 changed
A/B and Oja cursor. Every other tensor payload, including the 32-axis frame,
matched its awake parent byte for byte. On transport the sleeping Qwen3 and
Llama states had identical dream clocks and mask, waking scalars and all seven
width-independent seat/history tensor payloads.

**In a live Qwen3 chat**, two more waking turns with three greedy choices each
and `/reset` between them yielded “flashlight, which” and “light that can”.
Queued input and EOF committed two six-choice dreams on the worker. Running
the first wake, its dream and the second wake/dream in separate foreground
processes produced the same two replies and the same final portable SHA-256
`74fcb6fb7993adcee06dfc7fa9d456caa3a5237972841eabe8bac5f4bae9e45c`.
Its clocks read 3 waking turns / 48 elections and 2 dreams / 14 elections.

**Reproduce.** The previous entry identifies the source SmolLM2 Q4. Build
the optional AML runner at revision `559b7e1` against these NoTorch libraries.
Supply absolute paths and a fresh result directory. AML regenerates both
parents, runs the private episodes and reads the full vocabulary for each
probe. The target binaries and all weights can be local.

```sh
make -j4 notorch lib lib_harness BLAS_FLAGS= BLAS_LIBS=
make -C "$AML" harness NOTORCH_ROOT="$PWD" NOTORCH_LDFLAGS=
printf '%s\n' "$PWD/notorch" "$SMOL_Q4" "$QWEN3" "$LLAMA3" "$NEW_DIR" |
  NT_ATTN_THREADS=1 "$AML/runner/aml-harness" experiments/doe_spores/dream.aml
make check_expert_dream
```

Two independent runs on Linux x86-64, Xeon Platinum 8573C, GCC 14.2,
AVX2/FMA/F16C, packed CPU without BLAS, one pinned core and
`NT_ATTN_THREADS=1` reproduced all 16 GGUFs byte for byte, 20 numerical
readouts, 16 texts, 192 greedy token IDs and every DOE line from 32 native
traces. The first portable dream hashes were
`3586375249c9f59f4929805dfba30f1e944c3a56cbbb8079f32f83b145c7fba1`
on Qwen3 and
`fd88a16c8918506cac45ccded66a205d421fa58b1f9931d2287dda9ec911d54f`
on Llama. Llama's onward portable spore after both bodies had dreamed was
`708bd3df74416ca6364edceeb3e46a4bc679f1a3d0f6d812572775db709e98cf`.

The native fixture checks cue selection against a known residual basis and
checks every factor, cursor and waking tensor against recorded elections. Gates
also cover EOS, preview, save/reopen, failures before and after calibration,
invalid clocks, all 32 distinct cues and the 33rd after restart, async chat,
reset and EOF. Removing the staged A write failed the seat-by-seat oracle.
The changed C paths passed ASan/UBSan with leak detection disabled in the
traced container. `make test` passed, with the optional original Haiku
SentencePiece corpus absent and its 106 embedded oracle cases passing. The
installed C consumer passed on Qwen3. With dreaming disabled both new hosts
reproduced upstream `26ea479` for a twelve-token plain continuation and a
two-token learned continuation, including the new waking spore's bytes.

---

## 2026-11-09 — A parliament crosses GGUF bodies

The Harness carries a completed DOE generation into a second decoder from a
single portable GGUF. `--experts --portable-spore --spore-out` exports it
after the last consolidation joins. The receiving session opens it through
`--experts --spore-in`. `--spore-only` also works on saved generations, before
the first conversation token. The regular exact v1 writer remains the default.
Both writers use the same create-only publication.

**What crosses.** Version 2 adds the body's architecture, width, depth, a
normalization fingerprint and one F32 tensor of shape [width, 32] to the
native parliament. Each of 32 fixed space-prefixed words is encoded by the
body's tokenizer and decoded back to the same bytes. Each word starts at
position zero on private KV. At the parliament's post-attention hook the
Harness takes the last token's residual, then orthogonalizes the rows in
literal order with two modified Gram–Schmidt passes. The stored frame must
be finite, full rank and orthonormal to 1e−4. Calibration reads the bare
decoder and produces zero elections. The ordered fingerprint chains SHA-256
over the decoded channel weights of every attention-input and FFN-input
RMSNorm and the final RMSNorm.

The original host SHA restores all native tensors exactly. On a different
SHA, equal architecture, width, depth, equal norm fingerprint and a cosine
above cos(45°) for **each** paired frame axis select the aligned path. It
copies A, B and vote in full. Otherwise, for every A column, B row and vote
row of each seat, let S and T be the source and target frames with orthonormal
rows. The target receives `v₀ + Tᵀ(Sv − Tv₀)`, where v₀ is the fresh target
initialization. This transports 32 measured coordinates and supplies the
remaining coordinates from that target. Both paths preserve membership,
vitality, frequency, age, low-vitality counts, cursors, RMS history, consensus,
RNG, turns and elections. Each later save belongs to the current body.

**Three real GGUFs.** The source was SmolLM2-360M-Instruct Q4_K_M,
`2fa3f013dcdd7b99f9b237717fa0b12d75bbb89984cc1274be1471a465bac9c2`.
The same checkpoint in Q8_0 was
`c004ac34cce45e03e4452bca472535bc371fcb0d07ae560bba2c57ce4a284b7b`.
Qwen2.5-0.5B-Instruct Q4_K_M was
`6eb923e7d26e9cea28811e1a8e852009b21242fb157b26149d3b188f3a8c8653`.
Both SmolLM2 files come from [bartowski revision 7be6f65](https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF/tree/7be6f65f1db715fe5dc5a4634c0d459b4eed42ec).
The Qwen file comes from [bartowski revision 41ba88d](https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/tree/41ba88dbac95fed2528c92514c131d73eb5a174b).

The AML protocol gave the source the same single-word substitution and one
greedy newline as the prior transplant experiment, yielding 24 elections per
parent. It bound these two learned parents and two vote-only controls separately
to each target. Every probe began with fresh KV and a new parliament restored
from the indicated file. Both target suffixes were checked in context. ` key`
and ` bell` were IDs 1646/13095 on SmolLM2 and 1376/28419 on Qwen2.5. AML
scored the full vocabulary and copied one founder's A/B at a time in both
directions on the primary probe. The Harness also generated twelve greedy
tokens per learned parent for each of the five fixed prompts.

| Receiving body | Block / width | Import | Primary Δ log odds | Vote-only Δ | Greedy continuations differing out of five |
| --- | --- | --- | ---: | ---: | ---: |
| SmolLM2 Q4 | 16 / 960 | Exact | +0.487766 | +0.192312 | 5 |
| SmolLM2 Q8 | 16 / 960 | Aligned | −0.132958 | +0.054523 | 2 |
| Qwen2.5 Q4 | 12 / 896 | Projected | +0.151996 | +0.057146 | 2 |

The primary prompt is “Every night the lighthouse keeper carries a”. The
contrast subtracts the bell-history log odds of key over bell from the
key-history log odds. Q8's lowest paired cosine was 0.877516910. All ten
native tensor payloads matched the source byte for byte after re-binding to
Q8. On Qwen2.5 the seven width-independent tensor payloads were byte-identical
and the three width-dependent tensors had 896 channels. All four scalar state
values matched on both targets. On Qwen2.5, replacing only seat 3 in the bell
parent with the key parent's factors shifted log odds by +0.147081. The reverse
intervention shifted them by −0.204989. The other four Qwen probes gave parent
contrasts of −0.009316, −0.162803, +0.253819 and +0.063619, in protocol order.

On “At the lighthouse, Miro reaches for his”, Qwen continued the key history
with “ watch and sees that the minute hand is 6 cm long” and the bell history
with “ watch and finds that it is exactly 10 minutes past”. The first two
tokens matched. On the primary probe both produced “ candle with him. The
candle burns for 1 hour.”, alongside the measured change in odds.

The portable source GGUF was 331,616 bytes per generation. The exact Q4/Q8
states were 208,448 bytes, the Qwen state 194,624 bytes. A spore promoted
from each archived v1 parent was byte-identical to the direct portable export.
Qwen then consolidated a second turn asynchronously to 33 elections.
Direct import and restart from the target-bound spore produced the same
309,600-byte portable child, SHA-256
`851743ec2308330efba537340c2f15bfa2b994f895487577a4d0a11bb9390736`.
That child projected back onto the original SmolLM2 body. The two complete runs on Linux x86-64, Xeon Platinum 8573C,
GCC 14.2, packed CPU, one pinned core per run, AVX2/FMA/F16C and no BLAS,
reproduced all 19 GGUFs byte for byte, all four measurement tables (84 probe scores,
15 history comparisons, 12 seat interventions and 360 greedy tokens), and
all 30 generated texts.
[Probability and seat measurements](experiments/doe_spores/portable-scores.tsv).

**Reproduction.** Build the optional AML Harness runner against the same
archives. Supply absolute paths to the three pinned model files and choose
a fresh output directory for each run. `portable.aml` writes source and
target GGUFs, four numerical tables, native traces and generated text.

```sh
make notorch lib lib_harness
make -C "$AML" harness NOTORCH_ROOT="$PWD"
printf '%s\n' "$PWD/notorch" "$SMOL_Q4" "$SMOL_Q8" "$QWE5" "$NEW_DIR" |
  "$AML/runner/aml-harness" experiments/doe_spores/portable.aml
make check_portable_spore
```

**Regression gate.** Two tiny C decoders implement a known signed coordinate
permutation, token-ID permutation and width change. The gate checks every
A/B/vote coefficient against the analytic transfer, including the orthogonal
complement, exact v1 promotion, aligned reuse, changed norms, rotated frames,
malformed/degenerate frames, create-only publication, two hops and async
restart. Dropping the source projection coefficient makes the numerical gate
fail. ASan/UBSan passed on the changed C path with leak detection disabled
in the traced container. The C suite, standard JS suite and installed C consumer on Qwen2.5 passed.
On all nine plain prompts, the branch produced byte-identical 24-token outputs
to the Harness rebuilt from `51eddb1`. The historical `infer_llama` parity
gate had four differences, all reproduced with the base Harness (both Smol
quants on “Resonance is”, and Qwen on that and “The capital of France is”).
The separate JS/WASM full-model check on SmolLM2-135M Q4 gave a 0.0336 logit
error against its 0.02 tolerance and 4/4 identical greedy tokens. The JS/WASM
tree hash is the base tree's `7d5fc60`.

---

## 2026-11-09 — Asynchronous consolidation and single-expert transplants

`--experts --learn-experts --async-consolidation` hands the completed turn's
residual sums, election counts and choice signal to a joinable C worker. The
worker holds the sole parliament, applies Oja and the vitality/birth/death
step, and returns the next generation. The foreground can prompt, read input,
reset the KV and tokenize in the meantime. It joins before the next forward,
or before final spore publication on orderly exit. A failed update destroys
the pending generation. The synchronous path and the new worker share the
same numerical function. The unit of consolidation here is a completed DOE
turn. Arianna's inner world runs its own timed memory-promotion loop. [DOE
turn accumulator](https://github.com/ariannamethod/doe/blob/103b7b1/doe.c#L3064)
and [Arianna's background process](https://github.com/ariannamethod/arianna.c/blob/d44ddd5/golib/memory_consolidation.go#L91).

**Body and exposure.** SmolLM2-360M-Instruct Q4_K_M, SHA-256
`2fa3f013dcdd7b99f9b237717fa0b12d75bbb89984cc1274be1471a465bac9c2`,
width 960, 32 blocks, parliament on block 16. Linux x86-64, Xeon Platinum
8573C, GCC 14.2, packed CPU Harness, one pinned core, no BLAS. Two fresh
parliaments read the same 23-token raw prefix with exactly one substitution:
“Miro is the lighthouse keeper. Every night Miro carries a {key|bell}. At
sunrise the lighthouse keeper returns home.” Both generated one greedy newline
(ID 198), completed 24 elections, and received the same mean signal of +0.1.
For each exposure the async and sync parent GGUFs were byte-identical.
[Host GGUF](https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF/blob/7be6f65f1db715fe5dc5a4634c0d459b4eed42ec/SmolLM2-360M-Instruct-Q4_K_M.gguf).

**Intervention.** A new child spore takes the A/B factors for the named seat
from the same seat in the other parent. Recipient routing, consensus, history,
RNG, Oja cursors, lifecycle and all other factors carry through. AML tested
all four founders in both directions, self-copies, and all four seats together.
Controls included the plain host and a vote-only parent after each exposure.
Every probe opened a fresh KV and parliament. The helper checked that appending
` key` or ` bell` preserved the complete probe tokenization and added exactly
one token (IDs 1646 and 13095). AML read all 49,152 logits, computed the two
probabilities and their log odds, and compared every hybrid's election trace
with its recipient. All ten hybrid traces matched across the five probes.

On “Every night the lighthouse keeper carries a”, the key parent gave
log odds of −0.915470 for key over bell. The bell parent gave −1.403236.
The table gives the change from the recipient after moving one seat.

| Donor → recipient | Seat 0 | Seat 1 | Seat 2 | Seat 3 |
| --- | ---: | ---: | ---: | ---: |
| Key → bell | +0.545005 | +0.331146 | +0.435167 | +0.287450 |
| Bell → key | −0.160896 | −0.276185 | −0.114052 | −0.251829 |

The direction tracked the donor in all eight swaps on that wording. On “At the
lighthouse, Miro reaches for his”, seat 2 had zero change in both directions.
On the neutral “On the desk there is a”, moving seat 0 gave −0.090275 from
key to bell and +0.105343 from bell to key. The observable effect depends on
both the seat and the probe. The [75 measurements](experiments/doe_spores/smollm2-360m.tsv)
include each parent and the vote-only controls.

**Reproduce.** Run from the NoTorch root with the pinned
[AML](https://github.com/ariannamethod/ariannamethod.ai/tree/6c6fafb69fc239a3b4085c4683a0a0a08cfbc0f8)
checkout and host file. Each run claims a new output directory. It keeps the
GGUFs, train/election traces, target IDs, full AML logit checkpoints and TSV.

```sh
AML_ROOT=/absolute/path/to/ariannamethod.ai
MODEL=/absolute/path/to/SmolLM2-360M-Instruct-Q4_K_M.gguf
make -C "$AML_ROOT" runner
make notorch doe_probe AML_ROOT="$AML_ROOT" BLAS_FLAGS= BLAS_LIBS=
printf '%s\n' "$PWD" "$MODEL" "$PWD/run-360" | taskset -c 2 "$AML_ROOT/runner/aml" experiments/doe_spores/transplant.aml
```

**Checks.** `make check_expert_consolidation` holds the trace stream across
handoff, receives a commit from the worker while idle, injects a nonfinite
choice signal, and checks all four single-seat files against independently
constructed byte ranges. It covers immediate chat input, reset, restart,
EOF, explicit exit, and host identity. Running finish inline trips the
blocked-stream gate. Omitting the donor B copy trips the byte comparison.
The CPU `make test BLAS_FLAGS= BLAS_LIBS=` suite passed. In a separate live
360M chat with its input FIFO held open, the first commit arrived before the
second prompt was sent. After both turns (8 and 16 cumulative elections),
the async and sync output text and final spore matched with spore SHA-256
`b94f1b6fcb57afae79fbecec93cfb34da3e59b55baa35bd34ba7cad9b6f2b751`.

## 2026-11-09 — SmolLM2 remembers a parliament across processes

The dense llama-family CPU path exposes the post-attention residual before FFN
normalization. With `--experts`, one parliament at zero-based layer
`n_layers / 2` reads each token there. NoTorch owns election, weighted LoRA
injection and Oja. Four founders start at rank 4, with six seats, at least two
elected and injection strength 0.1. Host inference with no expert flags takes
the existing forward path. The experimental body was SmolLM2-135M-Instruct
Q4_K_M, width 576, 30 blocks, parliament on block 15.

The reference implementation is [DOE](https://github.com/ariannamethod/doe/blob/103b7b1/doe.c).
Yent carried a [vendored DOE](https://github.com/ariannamethod/yent/tree/1320a8d/DoE).
[Arianna's nano](https://github.com/ariannamethod/arianna.c/blob/d44ddd5/golib/doe.go)
keeps the parliament awake across dreams in a persistent process. LoraGrad's
[training parliament](https://github.com/ariannamethod/loragrad/blob/57c5553/README.md)
votes on gradient updates. This Harness port uses the DOE inference lineage.
Its choices for this first body are one block, a harmonic vote bias from sixteen
bounded residual RMS samples, and a vitality clock in completed turns. Age
saturates at the mitosis threshold. Elections use the native consensus EMA.
Enabled learning reads the mean post-attention input and mean post-block output,
and the mean DOE prophecy-debt signal from the chosen raw logits. The Oja
window advances two rank components per elected expert. Learning inputs have
their RMS capped at one. The unchanged inference residual feeds the next block.

The first implementation used raw turn means. It changed the first greedy
token after one exposure and hit the weight quarantine on turn 2 of the
five-prompt cycle below. Capping the RMS of the learning inputs made all 30
turns complete. Each turn opened with an empty KV.

**One exposure.** The source named Miro and a copper key. The probe in a new
process was `The lighthouse keeper carries a`. Across 28 elections all four
founders spoke. Relative to a vote-only run on the same source, each founder
changed 1,152 of 2,304 A entries and 1,152 of 2,304 B entries. Both spare seats
retained identical matrices. The first greedy token was ` small` (ID 1165)
in all five conditions. The eight emitted tokens described a leather-bound book.

| Initial state for the probe | First-token logit |
|---|---:|
| Ordinary Harness | 16.9650497 |
| Fresh parliament | 17.1073456 |
| Spore after voting on Miro / copper key | 16.9667625 |
| Spore after learning on Miro / copper key | 17.1633549 |
| Spore after learning on Nela / silver bell | 16.9799232 |

**Thirty turns.** Five prompts repeated six times, four generated tokens per
turn, greedy. The learned spore recorded 282 elections. Slot 4 was born from
slot 0 at turn 21, slot 5 from slot 1 at turn 22. All six lived at turn 30.
The snapshot was 125,504 bytes, SHA-256
`73aa31a3581c520db5b5ee50b7b11d1c7b41876595cb53fb4b50a73b189ca682`.
Restoring the learned and vote-only spores into separate processes produced
these continuations of the keeper probe:

| Restored parliament | Four token IDs | Continuation |
|---|---|---|
| Vote-only history | 1165, 28, 15601, 29 | ` small, leather-` |
| Learned history | 1165, 10091, 8349, 4412 | ` small wooden chest filled` |

The learned process that stayed alive through turn 31 and the process that
restored after turn 30 produced identical votes, token IDs, logits as printed
and byte-identical child spores (SHA-256
`3cff4c6eb96e4b2b81b030df599d9c9b095a6723e4ee615c4469d92fa35af752`).
The host hash before and after was
`2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d`.

Reproduce with GCC 14.2, Linux x86-64, Xeon Platinum 8573C, AVX2/FMA, CPU
build without BLAS, one allowed CPU. The checkpoint is
[SmolLM2-135M-Instruct-Q4_K_M.gguf at 09816ac](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/blob/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q4_K_M.gguf).

```sh
make harness BLAS_FLAGS= BLAS_LIBS=
taskset -c 1 python3 experiments/doe_spores/replay.py SmolLM2-135M-Instruct-Q4_K_M.gguf replay
```

`make check_expert_spores` exercises real CLI processes on a packed Qwen2
fixture. It checks selective writes, a live-versus-restarted child, birth,
seeded apoptosis, host binding, wrong-family refusal, truncated and NaN spores,
partial turns, and create-only publication. Discarding the Oja A write turns
the test red. The full CPU suite passed (`make -j4 test BLAS_FLAGS= BLAS_LIBS=`).
The installed-archive consumer passed all three checks.
On this SmolLM2, `make test_harness` with the legacy `infer_llama` comparison
failed all three 24-token prompts. The disabled branch and the pre-change
Harness at `becbe94` produced byte-identical stdout on all three; the original
Harness had the same three disagreements with the example.

---

## 2026-11-09 — LFM3 text on Apple silicon, and the multimodal plan before its C

The 11-07 entry left throughput on Apple silicon unmeasured. Measured on an M4
Pro (macOS 26.6.2, Accelerate) against llama.cpp `7d7f028` on LiquidAI's
official GGUFs, each checked against its published SHA-256, NoTorch at
`eb9af85`, bare greedy, repeat_penalty 1.0:

- 32-token continuations of the four prompts of 11-07: 10 of 16 identical.
  English and "1, 2, 3, 4," 8 of 8, Russian 2 of 4, Hebrew 1 of 4 (13 of 16 on
  x86). The prompt ids are identical on both sides for the Russian and Hebrew
  prompts, checked on 1.7B and VL-2B, so the six that part do so in the
  arithmetic; two of them part at the first generated token.
- pp64 and tg64, t/s, llama.cpp on ten CPU threads against NoTorch: 1.7B
  Q4_K_M 496.1 / 241.0 and 138.5 / 98.2; 1.7B Q8_0 656.8 / 266.6 and 103.9 /
  90.2; VL-2B Q4_K_M 492.1 / 238.6 and 138.5 / 97.2; Omni-2B Q4_K_M 494.3 /
  235.1 and 139.0 / 97.6. llama.cpp on the Metal GPU: 1474.5 / 158.2 (Q4_K_M
  1.7B) and 1514.9 / 114.9 (Q8_0). On this machine NoTorch decodes at 0.71 of
  llama.cpp's CPU path on Q4_K_M and 0.87 on Q8_0, and prefills at 0.41 to 0.49
  of it.

[docs/lfm3-multimodal.md](docs/lfm3-multimodal.md) fixes the vision and audio
work for LFM3-VL-2B and LFM3-Omni-2B before any of it is written. The official
Omni mmproj GGUF holds all 458 tensors of the parts beside the text decoder:
vision tower and projector, audio downsampler, encoder and projector, depth
decoder and codec. The VL-2B tower has the Omni tower's configuration, so one
implementation serves both. The order is the embedding-row interface (a
change to `harness/arch.h`, decided first), vision, audio, quantized towers,
speech out, speed. End-to-end references are recorded with llama.cpp's
`llama-mtmd-cli` on the official files and its own test inputs: an image and a
transcription on Omni, an image on VL-2B, with every input and output hash.
Per-layer dumps of the upstream PyTorch modules are not made yet: their remote
code imports `masking_utils.create_recurrent_attention_mask`, which
Transformers 5.8.0 does not have.
## 2026-11-09 — Qwen3.5 decodes text through the CLI, from Qwen's own checkpoints

The 11-06 family ran only through NT_TOKENS: its model file has no
vocabulary, and the CLI fed it bytes as ids. `--tokenizer FILE` now names the
converter's tokenizer GGUF, a model without one whose ids are not bytes is
refused, and a run ends on `<|im_end|>` or `<|endoftext|>`. `qwen35_to_gguf`
reads the index and the shards Qwen ships (0.8B and 2B as `-00001-of-00001`, 4B
as two), and writes the same bytes as before where `model.safetensors` exists.
`NT_BLAS_THREADS=N` gives OpenBLAS N threads for one run, the default staying
one. A llama.cpp `qwen35` GGUF is refused by what it lacks. `/reset` runs
through `reset_cache`, and `tests/test_harness_tokenizer.c` (58 checks) keeps
it on the family's hooks; zeroing through the `kv_dim` sentinel again fails it.
The grep behind that: of the 115 uses of `kv_dim`, only `/reset` sized memory
from a family-owned cache; the rest are host caches.

A second frozen fixture, made by `tests/qwen35_fixture_gen.py gqa` (the
generator now in the tree, which remakes the first fixture byte for byte in
every weight), has two KV heads, two key heads and two full layers. Wrong-group
KV, wrong-group keys and a shared full-layer slot fail 832, 1056 and 408 of its
1124 checks; the first fixture passes all three.

On the official checkpoints against llama.cpp `7d7f028` (still master on
11-09) in BF16, greedy: 9 of 9 continuations identical on x86_64 (0.8B, 2B,
4B), 6 of 6 on an M4 Pro, the same chat answer and stop on `<|im_end|>`, and
on Russian and Hebrew equal ids, equal 2B continuations, and 0.8B
continuations that differ from llama.cpp and equal Transformers F32 id for id.
Throughput (prefill / decode t/s, 64 + 64 tokens): x86 six threads 0.8B 83.6 /
6.1 against 209.4 / 17.6, 2B 44.7 / 2.4 against 95.4 / 7.8, 4B 19.3 / 1.2
against 37.7 / 3.5; one thread 41.6 / 2.3 against 47.3 / 8.3 (0.8B); M4 Pro
Accelerate 0.8B ≈450 / 38.4 and 2B ≈248 / 19.6 against llama.cpp's CPU path
166.2 / 18.8 and 122.1 / 7.6, and its Metal GPU 2761.7 / 123.3 and 1413.0 /
59.3. `make test` passes on x86_64 Linux, arm64 macOS and the M4 Pro. Details
in [docs/qwen35.md](docs/qwen35.md).

---

## 2026-11-09 — Qwen3.5: Unicode text with the official tokenizer

`examples/bpe.c` gains the `qwen35` pre-type, the official Qwen3.5 regex with
`\p{M}` inside words, and an NFC quick check in front of it: invalid UTF-8 and
codepoints in `qwen35_refuse` encode to nothing, everything else is stably
sorted by ccc. `tools/qwen35_to_gguf --tokenizer` writes `qwen35` for the
official tokenizer.json and reads `"a b"` merges; the OneJev tokenizer GGUF is
byte-identical (`9bad2a5c…5b8e`). `tools/gen_unicode_tables.py` builds
`examples/unicode_marks.h` (llama.cpp e95426f ACCENT_MARK) and
`examples/unicode_qwen35.h` (unicodedata 15.0.0 plus the codepoints
tokenizers 0.22.2 reads otherwise); the refusal set matches Perl's UCD NFC_QC
plus those, 5,772 of 5,772. Against tokenizers on the official file: 456 of
456 accepted rows identical, 44 refusals all NFC-changing, 11 limit rows
refused. `make test_qwen35_text`: 60 checks; removing `\p{M}` fails 3. Details
in `docs/qwen35.md`.

---

## 2026-11-07 — LFM3: the first hybrid family, measured against llama.cpp

`harness/arch_lfm3.c` runs LiquidAI's LFM3 text decoder: gated short
convolutions and attention in one body, per-head sigmoid gates on the
attention output, q/k RMS norms, sandwich post-norms, and partial RoPE on the
full-attention layers through the file's single `rope_freqs.weight` (1.0 on
the rotated pairs, 1e30 on the frozen ones, divided as ggml divides). The
sliding-versus-full routing is read from `lfm3.attention.sliding_window_pattern`;
both kinds carry the same tensors, so a file without the array is refused.
The convolution window lives in the family's own cache beside the keys, and a
continuation is accepted only at the position the cache last reached. Files
the forward would read past (missing norms, shapes that disagree with the
keys, a rank or element count the header cannot back) and non-causal d1
checkpoints are refused at load. Shared loading gained `gguf_read_bool_array`
and `gguf_file.path`.

The first version of the family looked up `blk.N.rope_freqs.weight`, a name no
LFM3 file carries, and multiplied by the factor where ggml divides, so the
full-attention layers rotated every pair; its parity gate printed OK when it
had compared nothing; the window lived in the model and was shared by every
cache. Those are fixed in this branch, each with its own test.

Measured on a 6-core i5-8500T against llama.cpp e95426f on LiquidAI's
LFM3-1.7B (Q4_K_M, Q8_0), LFM3-VL-2B and LFM3-Omni-2B (Q4_K_M, text path
only), bare greedy, repeat_penalty 1.0:

- 32-token continuations of "The capital of France is", "1, 2, 3, 4,",
  "Столица Франции это" and "בירת צרפת היא": 13 of 16 identical (10 of 16
  before the rope fix). The three that differ are Hebrew on LFM3-1.7B Q4_K_M
  and Q8_0 and the English prompt on LFM3-Omni-2B, where both sides fall into
  loops and part within the first tokens.
- `harness/test_lfm3.sh` against llama-server on LFM3-1.7B and LFM3-VL-2B: 8
  comparisons, 3 failed. The reference itself answered the VL Russian prompt
  differently through llama-server and through llama-completion.
- Decode, 96 tokens, six threads: 24.5 vs 25.38 t/s (LFM3-1.7B Q4_K_M), 15.3 vs
  16.54 (Q8_0), 24.3 vs 25.38 (VL-2B), 24.6 vs 25.51 (Omni-2B). One thread:
  8.6 vs 10.13 (Q4_K_M), 5.4 vs 7.66 (Q8_0).

`tests/test_lfm3.c` runs the family in `make test` on a synthetic file:
chunking invariance, the rope table against a ggml-semantics reference, two
caches on one model, refused continuations and refused files. The parity
script is OK only after at least one comparison and none differing, FAILED
only on a real difference, and SKIPPED (rc 77) with its reason when nothing
could be compared. Not run here: the vision and audio
towers of the VL and Omni files, and throughput on Apple silicon.

---

## 2026-11-06 — Qwen3.5 head offsets widen before multiplication

PR #187's CodeQL run reported two `cpp/integer-multiplication-cast-to-long`
expressions: the GatedDeltaNet z-gate head offset and the full-attention K/V
head offset. Cast the head factor to `size_t` before multiplication, so the
whole address calculation uses the destination width. The frozen independent
Qwen3.5 regression gate was rebuilt and passes all 1,214 checks.

## 2026-11-06 — Qwen3.5 owns its recurrent state in C

Added dense Qwen3.5 text inference: gated full GQA, partial RoPE, causal
convolution, recurrent GatedDeltaNet and SwiGLU; source-layout BF16/F32
conversion is C. The minimal CLI now honors the architecture's cache hooks.
The explicit ASCII tokenizer matches the source regex and opts into chat
CONTROL tokens through a separate API. Unicode text awaits NFC; verified
Unicode token IDs can already reach the decoder. Matrix weights expand to F32
on CPU; vision, packed quantization and Metal remain separate next stages.

Proof: all 24 residual layers and 248,320 logits on 14 original OneJev prompts
match Transformers F32 within the pre-recorded gates. Maximum residual relative
L2 1.784e-6, full-logit absolute error 1.812e-5, A/B probability error 1.345e-6.
All tokenizer IDs match. Native conversion is byte-identical to the reference
pack. The 1,214-check synthetic gate passes; disabling recurrent decay produces
968 failures. Fifteen text checks and the full `make -j4 test` suite pass after
rebuilding a stale non-executable local test artifact. The live JOVOVICH AML
consumer also passes all 14 prompts through chunk-32 inference. No speed
measurement is claimed. Full coordinates and hashes: [docs/qwen35.md](docs/qwen35.md).

## 2026-11-05 — ID mode refuses a NUL byte too: one check for the whole row

The ID-mode reader of the EmbeddingGemma 2 encoder (merged in `98ca1b2`), the
path through which the frozen parity runs feed their official IDs, also stopped
at an embedded NUL: the row `2 8071 236787\0 3927 1354 1` encoded three IDs,
rc 0. The check now runs on the whole row as `getline` returned it, before the
TAB split and before either mode: `row 1: NUL byte inside the row, refused`,
rc 1, in ID mode and in text mode; the text-mode check of the entry below is
folded into it. With the check switched off the synthetic test fails twice.
The 104 frozen corpus inputs and six fixtures encode through the new binary
with every pooled and normalized vector identical, as printed, to the scalar
run of `98ca1b2`. `make test` passes on Apple silicon scalar.

## 2026-11-05 — Text mode refuses a NUL byte instead of encoding its prefix

Merged as #185: merge `365bafa`, change `342e867`, whose message carries its
Quote and Method lines. The review of #182 found that `getline` returns the
whole row while `strlen` and every check after it stop at an embedded NUL, so
the round trip validated a prefix. Red on the merged binary: `Where is the blue
cup?\0 and the red plate` under `--condition query` gave rc 0 and 15 IDs equal
to those of frozen fixture g01; the tail vanished. Green: `memchr` over the text
up to the `getline` length refuses it, `row 1: NUL byte inside the text,
refused`, rc 1. The synthetic test writes the row with an explicit length and
fails with the check off. `make test` passes on Apple silicon scalar.

## 2026-11-05 — EmbeddingGemma 2 index products widened before they are added

Merged as #184: merge `3b2c181`, change `4ec126b`, whose message carries its
Quote and Method lines. CodeQL alerts 68–71
(`cpp/integer-multiplication-cast-to-long`) flagged four int products formed
in 32 bits and then widened, in the encoder merged in `98ca1b2`:
`harness/arch_embeddinggemma2.c:211` (`h*hd`, `kh*hd`), `:220` (`kh*hd`) and
`tests/test_embeddinggemma2.c:58` (`rows*cols`). Each left operand is cast to
`size_t` or `uint64_t`. With four heads and head width at most 512 no value
moves, and none did: the fresh scalar binary re-encoded the 104 frozen corpus
inputs and six fixtures from their frozen IDs with all 110 pooled and
normalized vectors identical, as printed, to the scalar run of `98ca1b2`, and
scoring them reproduces the 24 frozen rankings. `make test` passes. The same
product `h*hd` in the attention row pointer at line 217 carries no alert and is
left as it is.

## 2026-11-05 — EmbeddingGemma 2 retrieval scores in C

Score matrices, rankings and Matryoshka truncation were computed with NumPy
next to the encoder. `tools/embeddinggemma2_score.c` takes query and document
JSONL as the encoder writes it, reads each value as its F32, and prints per
query the float64 dot product with every document in file order, the ranking
with exact ties broken by ascending document ID, `top1_margin`, and with
`--top N` the first N plus the margin at the cut. `--dim K` re-normalizes the
leading K coordinates of both sides in float64 first.

**Gate.** `make check_embeddinggemma2_score` writes the reference's own F32
embeddings from the members of `embeddings.npz` (sha256 `460c45f2…`, deflated,
so unzipped first; the `.npy` headers and arrays are read in C), scores them and
compares: maximum |score − frozen `scores.npy`| is `5.28e-7` over 1,920 pairs,
within the `1e-6` gate, and all 24 complete rankings equal those of
`baseline_results.jsonl` (`7cef8dc3…`). Red: two document rows swapped in a
copy of `documents_embeddings.npy` with `dd` give maximum difference `0.141` and
0/24 rankings. The native scalar vectors of the 104 inputs, scored straight from
encoder output, also give 24/24 rankings.

**What the first gate run caught.** The scorer first refused any value whose
decimal did not equal an F32 exactly as a double. The encoder writes `%.9g`,
which recovers the F32 through `strtof` but is not that F32 as a double, so
the scorer refused its own encoder's output and the gate scored 0 pairs. Values
are now read with `strtof`; the synthetic test carries `0.100000001` (`%.9g` of
`0.1f`) and fails under the old check.

`make test_embeddinggemma2_score` (dyadic vectors exact in double, an exact
tie per query, `--top 2`, `--dim 2` moving a score from 0.375 to 1, every
refusal) runs in `make test`, which passes on Apple silicon scalar.

## 2026-11-05 — EmbeddingGemma 2 text to IDs in C: converter, tokenizer file, CLI text mode

The encoder took token IDs only, and the IDs came from the Python tokenizer.
SUBLITERATUS's EG2 relaunch needs new texts encoded under the official task
prefixes without Python, so the boundary moves into C.

**Converter.** `tools/embeddinggemma2_to_gguf.c` reads `config.json` and the
safetensors header with a narrow JSON reader (`tools/narrow_json.h`: skip, find
key, walk, unescape including surrogate pairs, numbers) and writes through
`gguf_write_*`. On revision `f9972ac2…` it prints `{"tensors": 413, "sha256":
"cc8495a4…"}` and `cmp` finds its 542,041,024 bytes identical to the GGUF of
the Python converter. A second run refuses the existing output.

**Tokenizer file.** `--tokenizer` turns `tokenizer.json` (sha256 `4d777ef5…`)
into a 14,714,400-byte GGUF: 262,144 tokens, 514,906 merges, the 24 added
(special) tokens typed CONTROL, BOS 2 and EOS 1 read from the `<bos> A <eos>`
post-processor rather than assumed, `tokenizer.ggml.model = gemma4`, and the
source hash. Separate from the model file, so `cc8495a4…` stays the model's
identity.

**CLI text mode.** `--tokenizer FILE --condition NAME` reads `id<TAB>text`,
prefixes with the upstream prompt of that name, tokenizes the whole string with
`examples/bpe.c`, appends EOS and writes `input_ids` beside the vectors. ID-mode
output bytes are unchanged. Refused, never repaired: TAB/CR/LF in the text; a
text holding an added-token literal such as `<eos>`, named in the error, because
the upstream tokenizer would turn it into that token and no frozen input
exercises that path, so it is kept out of the measuring path until verified on
its own; a sequence over the model limit; and IDs that do not decode back to
the text, the check that catches bpe.c's dropped-symbol path.

**Gates.** Against the official reference IDs (`make
check_embeddinggemma2_tokenizer`): 110/110 sequences identical, 104 corpus
inputs and the six fixtures, by condition `query` 26, `document` 83,
`QuestionAnswering` 1, including the multilingual and the TAB/newline fixture.
On the real checkpoint the text-mode CLI gives g01–g04 the frozen IDs and
embedding arrays identical, as printed text, to the ID-mode scalar run of the
`98ca1b2` source. Red: removing merge 2525 `["▁","|"]` gives 0/110. The first
red attempt removed `["▁th","e"]` and stayed at 110/110, because `▁the` has
other producing pairs; one removed merge proves sensitivity only when it is the
sole route to a token the inputs use, and `▁|` (id 1109, in every prefix) is.
`make test_embeddinggemma2_text` (synthetic two-merge vocabulary, converter
refusals, CLI over an analytic model) fails with four checks when the second
merge is deleted, and with two when the literal check is switched off; on the
real tokenizer the CLI refuses `<eos>` and `<|turn>` by name, rc 1. `test_embeddinggemma2` and the text test now run in
`make test`; on Apple silicon scalar `make test` passes before and after.

**Limits.** The merge loop in bpe.c's Gemma 4 path rescans all symbols per
merge, so a text near 8,192 tokens is slow; the measured inputs stop at 619.
Texts with tabs or newlines need ID mode.

## 2026-11-05 — EmbeddingGemma 2 checkpoint and complete-corpus parity pass

The frozen native implementation at
`dab8386c62793bcdd8e4c8254d836c67274bbdf9` now passes the independent F32
reference for `google/embeddinggemma-2` revision
`f9972ac22e696a105c482202646979e33e4b5a1e`. Its text checkpoint carries
271,002,624 registered parameters plus 24 layer-scalar buffer values. The
542,041,024-byte text GGUF preserves the 413 source tensor payloads; an
independent readback verified every payload SHA-256 against conversion receipts.

**Neutral fixtures and rebuild.** Scalar g01 passes. Native SIMD passes all six
fixtures, including 619 tokens across the inclusive local window. The normalized
maximum absolute error is `1.78863e-7`, minimum cosine
`0.9999999999991869`, and maximum internal relative L2 error `7.95198e-6`.
The comparisons cover all 24 blocks, scaled input, PLE, final RMS, projection,
pooling, normalization and available attention/FFN substeps. A fresh build
produced the same binary and reproduced all six pooled/normalized vectors and
456 raw trace files byte-for-byte: 148,960,256 bytes compared.

**Complete frozen corpus.** SUBLITERATUS instrument
`fbfa61f30ed20f94046d1b47f9bd0fecf19f6fcf` ran all 80 documents and 24 queries
twice per hand. An independent checkout repeated the same stage. Every one of
the 104 normalized vectors passes the prospective `2e-5` absolute-error,
`0.999999` cosine and `2e-6` unit-norm gates. Actual maxima are `2.71015e-7`
coordinate error and `6.70892e-7` norm error; minimum cosine is
`0.999999999998158`. All 24 full rankings agree with the official reference;
there are zero changed positions or pair inversions among all 1,920 scores
(maximum score error `8.34466e-7`). Repeated native processes and the independent
hand give byte-identical scientific arrays, including 161,768 F32 coordinates.
The final comparator also verifies execution arguments, authoritative reference
metrics, artifact completeness and the full ranking recount.

**Execution boundary.** Exact official tokenizer IDs and masks enter the C
encoder; task prefixes and special tokens remain in the masked mean. This
measures native inference from token IDs, with task formatting/tokenization
supplied by the caller. CPU F32 throughout, Linux x86-64 (reported AMD EPYC 9V74),
GCC 13.3.0, NoTorch AVX2/FMA SIMD, four native threads. The Python reference is
an independent numerical target; the native executable owns inference.

**Regression checks.** `make test_embeddinggemma2 X86_SIMD=0` and
`make test_embeddinggemma2 SIMD=1` pass. The analytical window-edge mutation
fails as intended; ASan/UBSan passes with LeakSanitizer disabled because ptrace
prevents it on this host. Existing archive-linked gates pass: residual 19 checks,
multi-decode 753, Gemma3 42, GGUF writer 66. The external encoder API links and
runs through the two archives; removing the harness archive fails on the encoder
symbol. No decoder runtime or tokenizer dispatch was changed.

Exact metrics, thresholds, source/binary/model identities, commands and receipt
hashes are in [the validation record](docs/validation/embeddinggemma2-validation-2026-11-05.json).
The [encoder guide](docs/EMBEDDINGGEMMA2.md) documents the API and reproducible
commands. This entry records completed measurements; the earlier entry below
retains the state at instrument freeze.

---

## 2026-11-05 — EmbeddingGemma 2 native encoder and frozen parity instrument

Added a full-sequence `nt_encoder` contract alongside the existing decoder API.
The EmbeddingGemma 2 text implementation owns bidirectional local/full attention,
per-layer head layouts, Q/K/V normalization, NEOX RoPE, GELU-tanh FFN,
projection-only PLE, layer scalars, final projection, masked pooling and L2
normalization. Synchronous writable hooks expose input/PLE, attention/FFN/block
residuals, final norm and projected tokens. Model weights remain immutable.

The converter copies BF16/F32 text tensor bytes without numerical conversion;
the input table stays mapped while arithmetic weights expand to F32. The batch
CLI accepts explicit token IDs/masks, exports vectors and raw traces, and can
apply a block offset. Existing decoder families and tokenizer dispatch are
unchanged. `libnotorch_harness` includes the encoder symbol.

Validation before any real-checkpoint forward: `make test_embeddinggemma2
X86_SIMD=0` and `make test_embeddinggemma2 SIMD=1` pass on Linux x86-64. The
analytical fixture checks full/local bidirectional attention, inclusive window
edges, masking/pooling, layer scalar, writable hooks, deterministic repetition,
and atomic failure outputs. Removing the inclusive right edge in a temporary
source copy makes the same gate abort (`0.88237381 != 0.832606298`); original
source is unchanged. `make lib_harness BLAS_FLAGS= BLAS_LIBS=` builds all family
objects and the archive. ASan/UBSan passes with leak detection disabled;
LeakSanitizer cannot execute under this host's ptrace environment.

The six-fixture external-reference parity instrument freezes normalized error
<=2e-5, cosine >=0.999999, norm error <=2e-6 and internal relative L2 <=2e-3.
It requires all 24 block comparisons plus input/PLE/final/projection/pooling.
Actual checkpoint parity is pending at this instrument freeze. Python is used
only for byte-copy conversion and comparison of recorded arrays; inference runs
in native C. See [the encoder guide](docs/EMBEDDINGGEMMA2.md).

---

## 2026-10-27 — `make test` green on Apple silicon: legacy Chuck under FMA, Darwin mkdtemp, Q8_0 bound

`make test` on the MacBook Neo (A18 Pro, Apple clang, default CFLAGS) stopped at
three compile errors and, with those bypassed, two failures; all five predate
`c2f411c` (reproduced on `2ed0cb0`). Now `make test` rc=0, zero FAIL lines.

**Legacy Chuck ≠ ordinary Chuck at -O2.** `test_chuck_architect_scenarios`
`mode_transitions:289` failed: a LEGACY/DISABLED architect step must leave the body
bit-identical to `nt_tape_chuck_step`, and did not. Both pass at `-O0` and at
`-O2 -ffp-contract=off`, fail at `-O2`: the action path handed `chuck_step_impl`
norms from `chuck_gradient_norms`, the plain path computes them inline, and FMA
contraction makes the two differ in the last bit. A legacy action now recomputes
inside the step like the plain path (`notorch.c`, `nt_tape_chuck_step_action`);
checked norms still serve the validation and every non-legacy action. Scenarios 6/6.

**Darwin hides `mkdtemp` under strict POSIX.** `test_spa_agent_state`,
`test_spa_agent_durability`, `test_chuck_architect_durability` define
`_POSIX_C_SOURCE 200809L`; Darwin then declares `mkdtemp` only with
`_DARWIN_C_SOURCE`, now defined next to it (glibc ignores it).

**Q8_0 round-trip bound ignored the f16 scale.** The scale d is stored in f16
(error ≤ d/2048) and multiplied by levels up to 127; d·127 = amax, so the stored
scale adds amax/2048, an eighth of Q8_0's half step and more than the 5% slack.
Worst error 2.081e-04 was over the old bound 2.067e-04; the bound is now
(step + amax/2048)·1.05 = 2.323e-04 for all three block formats. The quantizer
was right: the byte comparison against the reference GGUF passes unchanged.

Mutations, each red by name and restored by SHA-256: norms handed back to the
legacy step → `FAIL mode_transitions:289`; Q8_0 `roundf` → truncation →
`FAIL Q8_0: worst error 3.973e-04 over bound 2.323e-04`; `_DARWIN_C_SOURCE`
removed from one test → `mkdtemp` undeclared in that test only. Installed to
`/opt/homebrew`: `libnotorch.a` SHA-256 prefix `69a676923f30b9f0`.

---

## 2026-10-20 — Ship Chuck's standalone train / resume / generate path

`make train_chuck` now builds a native C trainer against the working notorch
tree. A raw UTF-8 corpus starts a fresh SimpleLLM and fresh 163-parameter Chuck
life. The existing living H16 mechanism measures HOLD/BRAKE/PUSH branches,
restores the source world, fits the policy and executes its selected action.
No prior experiment archive or pretrained policy is required. The graph and
numerical engine are reused; canonical Chuck arithmetic is unchanged.

One versioned, SHA-256-protected checkpoint contains model weights, Adam
moments/counters, global/local Chuck, canonical Architect life, vocabulary,
corpus identity, random streams and acquisition schedule. Atomic saves cover
initialization, periodic saves, completion and SIGINT/SIGTERM. `resume` runs
in a new process; `generate` needs only the checkpoint. Loading validates the
payload before installing the model. README and `docs/chuck-trainer.md` give
the three runnable commands, objective and exact-continuation boundary.

**Delivered training.** SimpleLLM E128/L2/FF384/RoPE, context64, FP32,
450,688 parameters; Dracula raw UTF-8 from
`notorch-simple-llm@80b3bd611ed8c937efdc481dc07895c8e13e345d`, 852,813 bytes,
94 characters, SHA-256
`16faafe5f8e4a958fe4437e561035b1f82235602ab6ef9801cafe2bcc25aef5c`.
Seed42, LR.0003, acquisition every64 steps, 90/10 split; reported held-out
cross-entropy averages eight fixed windows. Linux x86_64, AMD EPYC 9V74,
nine visible CPUs, notorch SIMD default nine threads. Build:

```sh
make train_chuck BLAS_FLAGS='-DUSE_SIMD -mavx2 -mfma' BLAS_LIBS=
./train_chuck train --corpus dracula.txt --checkpoint first.ntc --steps 1000 --trace first.jsonl
./train_chuck resume --corpus dracula.txt --checkpoint first.ntc --output resumed.ntc --steps 4000 --trace resumed.jsonl
./train_chuck train --corpus dracula.txt --checkpoint continuous.ntc --steps 4000 --trace continuous.jsonl
cmp resumed.ntc continuous.ntc
./train_chuck generate --checkpoint resumed.ntc --prompt 'The ' --tokens 512 --seed 42 --temperature .8
```

Held-out loss: **4.80649185 → 2.538402 at step1000 → 2.159829 at step4000**.
The split and continuous runs match every one of their 4,000 step receipts,
63 acquisition receipts and the entire 5,412,140-byte final checkpoint.
Checkpoint SHA-256:
`1ef0ebe84f9ffb70041536e2d1187013eae24e4b8cbacf8ef3d9170565500ae4`.
63 acquisitions performed 2,016 fits and 3,024 branch updates; host actions:
954 HOLD, 2,846 BRAKE, 200 PUSH. Nine acquisitions changed the immediately
selected action. Both sampled and greedy generation load the saved model.
The sample contains word fragments and short recognizable phrases, not coherent
prose; this establishes a working trained model and continuation path, not text
quality or an advantage over another optimizer. Checkpoint, corpus, samples,
commands, traces and source/binary hashes are retained outside Git.

**Gates.** `python3 tests/test_chuck_trainer.py` passes nine native tests:
73 continuous steps equal 31+resume73 and initialization+resume73; no-op resume;
actual policy weight changes; deterministic UTF-8 generation; malformed input,
checkpoint and alias refusal; SIGTERM saves a completed step whose resumed
continuation matches. A deliberately omitted window-RNG restoration still runs
successfully but fails the exact-continuation gate. `make -j4 test BLAS_FLAGS=
BLAS_LIBS=` passes, including the canonical Chuck golden vector. The existing
original Haiku SentencePiece corpus gate reports SKIP without `SPM_MODEL`;
its 106 embedded oracle cases pass. Final checkpoint-validator hardening was
checked by loading/resaving the delivered checkpoint byte-identically and
rerunning the suite. No GPU result is claimed by this CPU trainer.

---

## 2026-10-20 — SPA: installable engine, complete resume, native text body

`pip install .` builds upstream SPA and notorch C into the Python distribution.
`import SPA; SPA.Engine(host)` now owns the complete observation/action/host
execution/consequence/learning loop. Failed steps restore both lives; one
atomic checkpoint saves the canonical Agent life with the host's body, sentence
field and generation RNG. Disabled mode skips execution. Existing native SPA
arithmetic, ABI and Agent checkpoint format stay unchanged.

`make spa_text` builds a trainable native word model and runnable Python host.
It accepts a text corpus, generates sentences, executes neighbour reseeds,
learns online and resumes without retraining. Reseeds start from the neighbour's
first content word; using its terminal word caused immediate sentence endings.
The host exposes all seven consequence axes and cost. README and the existing
API documents now lead to installation and execution.

Validation on Linux x86-64 with GCC 13.3 and Python 3.12.14:
`make test_spa_runtime BLAS_FLAGS= BLAS_LIBS=` passes 12 Engine and 9 text-body
tests, including actual native training, acquired-policy action change, two
deliberate defects, error rollback, disabled parity, corruption refusal and
byte-exact continuation. `make test_spa_install` independently builds and
installs a wheel and a source archive outside the checkout. Existing
`make check_spa_agent test_spa_python BLAS_FLAGS= BLAS_LIBS=` passes native
SPA/state/durability gates and all 12 Python ABI/parity groups.
`make test_spa_legacy_parity` matches all 1,024 sensory steps byte for byte
against main `e842626` (114,688 bytes).
Integrated main `321fac1`: preserved both trainers' clean targets and both
engineering entries when resolving the shared-file conflicts.

---

## 2026-10-20 — Build Chuck's living runner from its authenticated source snapshot

Close the P1 [review on PR #173](https://github.com/ariannamethod/notorch/pull/173#discussion_r4267196961).
The living runner retained and hashed `output/source`, then invoked a build
helper whose default still read the mutable checkout. A concurrent edit could
therefore change the executed binary after the recorded source was captured.

The shared build helper now accepts an explicit source root for both C
translation units, the include directory and compiler working directory. The
living runner supplies its retained snapshot. It pins HEAD before capture,
compares each clean-run source file against that exact Git commit, and refuses
a changed file before compilation. Each file is read once for capture and
authentication. The manifest keeps the pinned commit and hashes the protocol
bytes actually parsed. Dirty development smokes retain and build their actual
captured bytes under the existing explicit smoke authorization.

`tests/test_chuck_living_build.py` exercises this production boundary with a
small native C sentinel and a synthetic local Git fixture. After capture, it
changes both translation units, a header and HEAD: the retained binary still
prints **41**. A deliberate wrong-root build compiles and exits successfully
but prints **99**; the identity assertion rejects it. Other gates refuse an
edit between the clean check and capture, verify dirty-smoke bytes, and preserve
the shared helper's default and explicit mutant-source calling conventions.
All **5 tests pass**; `make test_chuck_living` includes this gate before the
existing native living tests.

Verification on Linux x86-64, based on main `2ed0cb0`:

- `python3 tests/test_chuck_living_build.py`: PASS, including the wrong-root
  defect and the real compiler/executable checks above.
- Compile the actual host through `build_snapshot` with its 20 retained source
  files, `cc -O2 -std=gnu11 -DUSE_SIMD -march=native -pthread`; verify every
  retained SHA-256 and invoke `host_runner --living`: expected usage and exit 2.
  The first CLI smoke incorrectly expected the living usage in the no-argument
  general usage; the corrected explicit invocation passes.
- `make -j2 test BLAS_FLAGS= BLAS_LIBS=`: exit 0, including the canonical Chuck
  golden-vector gate. Existing compiler warnings remain.
- `git diff --check`: PASS. This fix changes build orchestration and its gates;
  the recorded training results remain attached to their original source.

---

## 2026-10-15 — Restore the README's funeral, voice and working examples

The previous README edit cut away too much of the manifesto along with the
engineering detail. Restore the original scenes from `README.md` at `0f8e011`
(2026-09-13): the ten-step PyTorch story, the full funeral, tensors and the
"chain of shame", the breathing tape, Chuck with opinions, the architecture
diagram, the complete C training program, philosophy and closing logo.
The operation table, bindings, reference projects and organism descriptions
have room again. The opening now runs through what, why and the funeral before
the current run/train quickstarts and the framework itself.

Keep the current concise Chuck: Loss Architect and Sentence Phonon Agent
sections, the corrected SPA helper semantics, current harness families and
links to the feature documents. The detailed engineering record relocated by
the previous edit stays intact below. This is a restoration of the README's
voice with current entry points, not a rollback of the repository.

Correct the standalone compile commands for the current C implementation
(`-std=gnu11 -pthread`), add the training program's missing `<stdio.h>`, and
retain the Python import-path setup. Remove obsolete line counts; the Python
example looks up `token_embd.weight`, which also exists in tied-output models.

Verification: compare the restored scenes against `0f8e011`, allowing only
whitespace normalization and the training program's added header. All 79 local
README links resolve and both Markdown files have balanced fences. The earlier
log, including the relocated archive, remains byte-identical. Extract the full
training program from the README, compile with
`cc -O2 -Wall -Werror=implicit-function-declaration -std=gnu11 -pthread -I. -o train train.c notorch.c -lm`
and run all 200 steps: loss is 2.1043 at step 0, 0.0807 at step 50, 0.0026 at
step 100 and 0.0020 at step 150. The existing unused `nsub` warning in
`notorch.c` remains. `git diff --check` passes. Only README and this log change.

---

## 2026-10-15 — README back to the point; engineering detail comes home

The README now leads from purpose to running a GGUF, training, the core
capabilities, architecture, builds and projects. Chuck's self-aware optimizer,
Loss Architect and SPA's action/consequence/experience lineage stay up front.
The implementation notes, API examples, experiment sequences and measurements
that had accumulated between those entry points move below.

Verification: all 29 relocated section bodies match the source after heading,
link and trailing-whitespace normalization; the existing dated log remains
unchanged. All 112 local links in the README and relocated material resolve,
and Markdown fences balance. `git diff --check` passes. The harness, char-level
trainer and shared library build with
`make -j2 harness train_llama3_char shared BLAS_FLAGS= BLAS_LIBS=` on Linux;
the documented Python path imports `Notorch` and loads the native library.
The trainer command uses the root-level executable emitted by the Makefile.
Existing compiler warnings remain. Model inference, training runs and the full
numerical suite were not run for this documentation change.

### Technical material relocated from README

Source: `README.md` at `b8329af`. The sections below preserve the source text,
including its commands, measurements, dates and experiment links. This is the
record of the relocation; the dated engineering entries and linked feature
documents continue the technical history. Internal links follow the moved
sections. The [README](README.md) is the current entry point.

- [run a model](#readme-run-a-model)
- [use it from Python](#readme-use-it-from-python)
- [architecture](#readme-architecture)
- [what's inside](#readme-whats-inside)
- [operations](#readme-operations)
- [owned sampling](#readme-owned-sampling)
- [numerical values](#readme-numerical-values)
- [SentencePiece Unigram](#readme-sentencepiece-unigram)
- [optimizers](#readme-optimizers)
- [bit-level precision — BitNet b1.58](#readme-bit-level-precision--bitnet-b158)
- [SwiGLU FFN](#readme-swiglu-ffn)
- [SPA — Sentence Phonon Attention](#readme-spa--sentence-phonon-attention)
- [SPA — Sentence Phonon Agent](#readme-spa--sentence-phonon-agent)
- [LoRA / adapter training](#readme-lora--adapter-training)
- [BLAS inference API](#readme-blas-inference-api)
- [audio front end — conv1d, STFT, log-mel](#readme-audio-front-end--conv1d-stft-log-mel)
- [inference — notorch runs models, it doesn't just train them](#readme-inference--notorch-runs-models-it-doesnt-just-train-them)
- [alignment training — DPO / GRPO / distillation](#readme-alignment-training--dpo--grpo--distillation)
- [autograd](#readme-autograd)
- [building](#readme-building)
- [running tests](#readme-running-tests)
- [api overview](#readme-api-overview)
- [example: training a model in C](#readme-example-training-a-model-in-c)
- [platform support](#readme-platform-support)
- [file structure](#readme-file-structure)
- [performance](#readme-performance)
- [references — how to train and run on notorch](#readme-references--how-to-train-and-run-on-notorch)
- [organisms that run on notorch](#readme-organisms-that-run-on-notorch)
- [js edition — notorch.js](#readme-js-edition--notorchjs)

<a id="readme-run-a-model"></a>

### run a model

one binary, one file, no runtime. point it at a GGUF and it talks.

```bash
make harness
./notorch model.gguf "The capital of France is" 64 0.8
./notorch model.gguf                      # no prompt: chat in the terminal
```

`harness/` is deliberately small — GGUF in, text out — and a model family is one file
behind one interface (`harness/arch.h`). what runs today: **llama**, **mistral3**,
**qwen2**, **qwen3**, **gemma3**, **gemma4**, **olmoe**, **qwen3moe**, **mamba**, and the Method's
own **resonance**, **janus** and **penelope**. an architecture no family claims is refused by name
rather than quietly pushed through the llama forward — a file the harness has never
seen is a file it has never been tested on.

that last sentence used to be aspirational. on 2026-09-25 `arch_gemma4.c` and
`arch_mamba.c` — 880 lines between them — were compiled, named in that list, and had
never had a file put through them. both worked on first contact, which is luck and not
evidence, so the list below says which families have actually been run and which are
still only code.

#### Penelope and NanoJanus, in their own geometry

`tools/pen7_to_gguf.c` converts both native PEN7 bodies to a self-describing
`penelope` GGUF. Default F32 conversion preserves every parameter bit;
explicit `--q8_0` stores matrices in Q8_0 while positions, norms and blend gates
remain F32. Each of the two recorded Q8 files is 21,308,576 bytes. Their shared
2048-token byte/ranked-pass tokenizer travels inside the file.

The family expands Q8 matrices once through canonical `gguf_dequant` into owned
immutable F32 for execution and future parameter mixing. Auxiliary F32 tensors
borrow the file mapping. Full F32 parameter memory remains about 74.84 MiB per
body, with mapped storage and sequence buffers additional. The ordinary packed
paths of other families keep their existing contract.

The native-source gate checks both bodies at 1/9/33/256 tokens, full and chunked:
32,768 Q8-expanded logits match the native C oracle using the same expanded
values exactly on the scalar reference build. Compared with the original F32
models, all eight next-token argmaxes and both fixed 16-token greedy paths match;
maximum observed logit differences are .224016 and .197905. Quantization and
implementation parity are measured separately. Format, source pins, decoder
repairs, conversion gates and reproduction: [PEN7 GGUF](docs/PEN7_GGUF.md).

#### Immutable PEN7 bodies for living hosts

`pen7.h` links through `libnotorch.a`: quiet snapshot loading, complete file and
canonical tokenizer SHA-256 identities, atomic shared ownership, strict byte BPE,
and isolated reusable inference workspaces. It returns final logits together
with the normalized contextual representation that feeds the output head.
Every call begins with its own context; frozen parameters remain shared.
Load-time allocation refusals report `NT_PEN7_E_MEMORY`, including Q8 expansion,
with no diagnostics, partial handle or retained allocations.

A two-body forward mixes **every parameter** as `alpha*A + (1-alpha)*B`, including
positions, norms and resonance gates. Matrix-sized scratch replaces a permanent
third body, and alpha 0/1 preserve exact source outputs. The published Q8 bodies
pass real 1/9/33/256-token parity, mixture and immutable-source checks; six
compiled defects make the boundary gate fail. API, ownership, memory bounds
and reproduction: [immutable PEN7 inference](docs/PEN7_INFERENCE.md).

#### measured against llama.cpp, not against itself

`make test_reference` runs both on the same weights at temperature 0 and compares the
bytes; where the two part on a coin-flip it hands the reference's own answer back to
both and requires them to agree again. it refuses to judge a file where the two sides
do not tokenize the prompt identically, and says so with the id counts.

all of the below is one machine — the polygon, an i5-8500T, six cores, no AVX-512 —
six threads on both sides, a 61-token prompt and 24 generated, `llama-bench -p 61 -n 24`
against `./notorch -q -r 3 -n 24`. **three passes in one process, median reported, and
the resident set beside every row**, because the same binary on the same file has read
6.7 and 18.8 t/s in one afternoon and the only difference was how much memory happened
to be free. every run below saw 30.1 GiB available. measured 2026-09-25.

| file | reference gate | prefill | llama.cpp | decode | llama.cpp | resident |
|---|---|---|---|---|---|---|
| Qwen3-4B Q4_K_M | 1 identical, 2 tie-break | 30.1 t/s | 47.72 | 10.0 t/s | 11.12 | 2.38 GiB |
| Ministral-3B Q4_K_M | 2 identical, 1 tie-break | 34.9 | 57.88 | 11.8 | 13.22 | 2.05 |
| Qwen3-30B-A3B Q4_K_M | 3 identical | 24.6 | 30.66 | 9.7 | 10.78 | 17.32 |
| gemma-4-E4B Q4_0 | **1 diverged** of 3 | 19.2 | 38.45 | 8.2 | 8.90 | 4.37 |
| gemma-4-E4B Q8_0 | 2 identical, 1 tie-break | 8.9 | 34.35 | 5.1 | 5.80 | 7.57 |
| mamba-130m Q4_K_M | 3 tie-break | 140.5 | 604.26 | 51.8* | 191.43 | 0.10 |

*mamba's decode is measured on a five-token prompt and swings 42.2 / 51.8 / 81.6 across
the three passes: a 130M body finishes a token in twenty milliseconds and the figure is
mostly noise. on the 61-token prompt it greedily emits its stop token immediately —
`<|endoftext|>` is id 0 in that file, and is also its BOS — and decodes nothing at all,
three times out of three. that is the model's own choice and not a defect; `make
test_repeat` reads `NOTORCH_REPEAT_OK` for it and three greedy passes in one process
produce byte-identical ids.

the same table a month ago said 11.6 t/s for the first row. that figure was taken on a
53-token prompt, so it is not this row's baseline; rebuilt at `30651c9` and rerun here
on the same 61-token prompt it reads 11.2, 11.3, 11.1 with 5.9, 5.9, 5.7 of decode at
the same 2.38 GiB resident. **2.67x on prefill and 1.71x on decode**, measured rather
than inferred from two numbers taken under different conditions.

zero diverged on five of the six. the exception is named rather than hidden: gemma-4 at
Q4_0 emits one token where the reference emits `<turn|>` and stops, on one prompt of
three, while the same model at Q8_0 matches. nine hypotheses are refuted with their
evidence in `NOTORCHLOG.md` — the Q4_0 matmul is not the cause, and neither is the
tokenizer, the stop set, the layer geometry or the dequantiser.

decode is within 1.09x to 1.14x of the reference everywhere except mamba, whose own
figure is noise. prefill is not one number: 1.25x on the mixture, 1.59x and 1.66x on
the dense Q4_K bodies, 2.00x on Q4_0, and **3.86x on Q8_0** and **4.30x on mamba** —
the two worst in the table and therefore the two that matter next. Q8_0 has an AVX2
arm, so its distance is not the missing-arm class that Q4_0 turned out to be.

what the table does and does not cover. the six files above exercise `arch_llama.c`
through **qwen3** and **mistral3**, `arch_olmoe.c` through **qwen3moe**,
`arch_gemma4.c` and `arch_mamba.c` entirely. **resonance** and **janus** are the
Method's own bodies and have their own gates — `RESONANCE_OK` and `JANUS_OK` run on
every commit, on neo rather than here. that leaves **llama**, **qwen2** and **olmoe**
claimed by the table and covered by nothing: the code is there, no file on either
machine carries those arch strings, and until one does they are three more names on a
list rather than three families that work.


the harness is also a library. a body should link it rather than fork it:

```bash
make lib lib_harness && make install PREFIX=/opt/homebrew
cc -I$PREFIX/include/ariannamethod body.c \
   -L$PREFIX/lib -lnotorch_harness -lnotorch -framework Accelerate -lm
```

```c
#include "harness/archs.h"
const nt_arch *arch = nt_pick_arch(gf->arch);        /* NULL if no family claims it */
void *model = arch->load(gf, &dims);
int rc = arch->forward(model, kv, ids, n, 0, logits);  /* NT_OK, or a refusal */
```

The llama/Qwen and Gemma 3 families also expose `arch->forward_residual(..., callback, user)`.
After each complete decoder layer the callback receives a writable `[n, width]`
residual view plus its layer and absolute token positions. It can collect
activations or apply a direction in place; a NULL callback preserves ordinary
inference. Other families leave this optional entry NULL. For llama/Qwen, a constant layer shift
can be stored as `blk.L.ffn_down.bias` in a new GGUF and runs without a callback
in this family. `make check_residual` checks observation, intervention, error
propagation and saved-bias equivalence using a tiny generated Qwen2 fixture.

Gemma 3 has its own packed-weight decoder in `harness/arch_gemma3.c`: embedding
scaling, independent head width, per-head QK normalization, NEOX rotation with
local/global frequencies, sliding-window attention, GELU and both post-sublayer
normalizations. `nt_arch_gemma3.forward_residual` observes or changes the residual
**after** the complete block. A saved `ffn_down.bias` cannot reproduce this shift
through the post-FFN normalization; this family rejects that tensor. Scalar
sliding patterns and unscaled/linear global RoPE are supported; array patterns,
partial rotary dimensions and other scaling methods are rejected. The initial
real-model target is Gemma 3 270M IT Q8_0; it is not one of the older benchmark
rows above. `make check_gemma3` runs deterministic six-layer equations across a
window boundary, prefill/decode and callback contracts without downloading weights.

For Gemma 3 numerical experiments, set `NT_NO_I8=1` explicitly to keep activations
in float while reading the packed Q8_0 weights. The normal shared runtime default
still quantizes activations to int8. On the initial 32-step development prompt,
that default differed from llama.cpp's packed path at two teacher-forced argmax
positions and produced a different free greedy continuation. The float-activation
path is checked against llama.cpp running an exact F32 dequantization of the same
stored weights: 86/86 teacher-forced argmax and free greedy tokens agree over
development, Unicode and 511/512/513-token window probes. The maximum absolute
logit difference is 0.0503492; full comparison conditions are in NOTORCHLOG.

The tokenizer reads `tokenizer.ggml.add_space_prefix`. A caller constructing chat
from explicit special-token IDs can use `bpe_encode_raw` for intervening text: it
adds neither BOS nor a synthetic SentencePiece prefix and does not change tokenizer
state. Normal `bpe_encode` retains the file's BOS and prefix policy. Literal
USER_DEFINED tokens, including Gemma's whitespace runs, are matched before space
escaping in both modes.

`make test_consumer_link` proves that from outside the tree, and then builds the same
program *without* the archive and requires it to fail. details in
[inference](#readme-inference--notorch-runs-models-it-doesnt-just-train-them).

<a id="readme-use-it-from-python"></a>

### use it from Python


**NOTORCH** is C, it stays C, but... Python? yep.
the thing most people want on a Tuesday is to read a GGUF and multiply something by it
without installing a framework first, so there is a ctypes binding: no numpy, no build
step for the Python side, no dependencies at all. `ctypes` ships with Python; the shared
library is one make target.

```bash
make shared          # libnotorch.so, or libnotorch.dylib on macOS
```

```python
from notorch import Notorch

nt = Notorch()                       # finds libnotorch next to the repo, or $NOTORCH_LIB

with nt.open("model.gguf") as g:
    print(g)                         # <GGUF llama L=13 E=576 V=32000 tensors=120>

    w = g["output.weight"]           # <Tensor output.weight (32000, 576) Q8_0>
    row = w.dequant_row(3)           # one row, decoded on its own — an embedding lookup

    import ctypes
    x = (ctypes.c_float * w.shape[1])()
    out = (ctypes.c_float * w.shape[0])()
    nt.qmatvec(out, w.packed, w.dtype, x, w.shape[0], w.shape[1])
```

`w.packed` is a pointer into the file's own bytes, `qmatvec` is the C kernel reading
them in place, and the weights are never expanded to f32 — a Q4_K tensor stays at
roughly half a byte per weight instead of four. Buffers are plain ctypes arrays,
so `memoryview(out)` reads them with no copy, and `numpy.frombuffer(out)` does too if
you happen to want numpy. But nothing here requires it.

The binding is `python/notorch.py`, 246 lines of type declarations. What can silently
break in a layer like this is the struct layout — a field description that has drifted
reads its neighbours and reports them as data — so `make test_python MODEL=your.gguf`
compares every offset ctypes believes in against what the C compiler actually emitted,
then checks a real model through both paths.

<a id="readme-architecture"></a>

### architecture


```
Your data (floats in memory, as god intended)
    ↓
nt_tensor — multidimensional arrays with refcounting
    ↓
┌───────────────────────────────────────────────────────────┐
│  Forward Operations (recorded on tape)                    │
│                                                           │
│  Classical transformer:                                   │
│    ├─ nt_linear          (W @ x + b)                      │
│    ├─ nt_seq_linear      (batched W @ X)                  │
│    ├─ nt_seq_linear_t    (W^T @ X — Janus Echo)           │
│    ├─ nt_embedding       (lookup table)                   │
│    ├─ nt_seq_embedding   (tokens + positions)             │
│    ├─ nt_rmsnorm         (RMS normalization)              │
│    ├─ nt_layernorm       (layer normalization)            │
│    ├─ nt_causal_attention (single-head causal)            │
│    ├─ nt_mh_causal_attention (multi-head)                 │
│    ├─ nt_gqa_causal_attention (grouped-query)             │
│    ├─ nt_rrpram_attention (positional pattern — Janus)    │
│    ├─ nt_silu / nt_gelu / nt_sigmoid (activations)        │
│    ├─ nt_geglu           (Gemma-3 style FFN)              │
│    ├─ nt_swiglu          (LLaMA/Qwen/BitNet FFN)          │
│    ├─ nt_rope            (rotary embeddings)              │
│    ├─ nt_dropout         (inverted dropout)               │
│    ├─ nt_softmax / nt_cross_entropy                       │
│    └─ nt_add / nt_mul / nt_scale / nt_scale_by_t / concat │
│                                                           │
│  BitNet b1.58 (ternary quantization):                     │
│    ├─ nt_bit_linear      (y = bitquant(W) @ x, STE)       │
│    └─ nt_bit_seq_linear  (BitLinear over T positions)     │
│                                                           │
│  Inference-time helpers (no tape):                        │
│    ├─ nt_spa_embed_sentence   (phonon sentence embedding) │
│    ├─ nt_spa_connectedness    (cross-sentence attention)  │
│    ├─ nt_spa_modulate_logits  (SPA → temperature)         │
│    ├─ nt_blas_mm / nt_blas_mmT (matmul for inference)     │
│    └─ nt_blas_matvec          (hot-loop matvec)           │
└───────────────────────────────────────────────────────────┘
    ↓
nt_tape_backward() — reverse-mode automatic differentiation
    ↓
┌──────────────────────────────────────────────────┐
│  Optimizers                                      │
│    ├─ diagonal baseline  (the classic)           │
│    ├─ diagonal + decay   (with weight decay)     │
│    ├─ Chuck              (self-aware adaptive)   │
│    └─ nt_tape_freeze_param (LoRA / adapter)      │
└──────────────────────────────────────────────────┘
    ↓
Your model is trained. in C. without Python. you are free.
```

<a id="readme-whats-inside"></a>

### what's inside


#### tensors

`nt_tensor` — a multidimensional array of floats. up to 8 dimensions. refcounted. heap-allocated. that's it. no `torch.Tensor` with 400 attributes and a complex metaclass hierarchy. no `requires_grad` flag that you forget to set. no `.detach().cpu().numpy()` chain of shame. just a struct with `float* data`, shape, strides, and a refcount.

```c
nt_tensor* t = nt_tensor_new(1024);          // 1D
nt_tensor* m = nt_tensor_new2d(768, 512);    // 2D
nt_tensor_xavier(m, 768, 512);               // Xavier init
nt_tensor_free(t);                            // refcount → 0 → freed
```

maximum 268M elements per tensor (`NT_MAX_ELEMENTS = 1 << 28`). if you need more than that, you're doing something wrong, or something very right, and in either case you should probably be using a GPU. which we also support. via CUDA. because we're not savages.

#### autograd tape

reverse-mode automatic differentiation via an explicit operation tape. every forward op records itself. backward traverses the tape in reverse and computes gradients. textbook reverse-mode AD. no dynamic graph voodoo. no JIT compilation. no `torch.autograd.Function` with five methods you need to override.

```c
nt_tape_start();                              // start recording
int w_idx = nt_tape_param(W);                // register trainable param
int y_idx = nt_linear(w_idx, x_idx, -1);     // forward: y = W @ x
int loss = nt_cross_entropy(y_idx, target);   // loss
nt_tape_backward(loss);                       // backward pass
nt_tape_adam_step(0.001f);                    // update weights
nt_tape_clear();                              // reset for next step
```

that's the entire training loop. in C. seven lines. no `optimizer.zero_grad()` that you inevitably forget. no `with torch.no_grad():` context manager. no `.backward(retain_graph=True)` because you accidentally used an intermediate twice. just: start, forward, backward, step, clear. like breathing. in. out. in. out. the Buddha would approve.

<a id="readme-operations"></a>

### operations


every operation you need to build a modern transformer, and some you didn't know you did:

| operation | function | what it does |
|---|---|---|
| linear | `nt_linear` | y = W @ x + b |
| seq linear | `nt_seq_linear` | batched matmul over T positions |
| seq linear^T | `nt_seq_linear_t` | Y[t] = W^T @ X[t] — Janus Echo W^T·W pattern |
| embedding | `nt_embedding` | lookup row from embedding matrix |
| seq embedding | `nt_seq_embedding` | tokens + positional encoding |
| RMS norm | `nt_rmsnorm` / `nt_seq_rmsnorm` | root mean square normalization |
| layer norm | `nt_layernorm` / `nt_seq_layernorm` | mean/variance normalization |
| causal attention | `nt_causal_attention` | single-head causal self-attention |
| multi-head attn | `nt_mh_causal_attention` | MHA causal self-attention |
| grouped-query attn | `nt_gqa_causal_attention` | GQA — Q: n_heads, K/V: n_kv_heads |
| RRPRAM attn | `nt_rrpram_attention` | positional pattern recognition (x @ Wr, causal) |
| RRPRAM low-rank | `nt_rrpram_lowrank_attention` | factorized Wr = Wr_a × Wr_b (op 33) — Janus param-saving, trained at scale on Resonance 200M |
| SiLU | `nt_silu` | x × σ(x) — the swish |
| GELU | `nt_gelu` | tanh approximation |
| sigmoid | `nt_sigmoid` | 1 / (1 + exp(-x)) |
| tanh | `nt_tanh` | shape-preserving hyperbolic tangent, gradient 1 − y² |
| GEGLU | `nt_geglu` | GELU-gated linear unit (Gemma-3 FFN) |
| SwiGLU | `nt_swiglu` | SiLU(gate) * up — LLaMA/Qwen/BitNet FFN |
| BitLinear | `nt_bit_linear` | y = bitquant(W) @ x — BitNet 1.58 |
| BitLinear seq | `nt_bit_seq_linear` | BitLinear over T positions |
| softmax | `nt_softmax` | exp-normalize with numerical stability |
| cross entropy | `nt_cross_entropy` / `nt_seq_cross_entropy` | -log softmax[target] |
| RoPE | `nt_rope` | rotary position embeddings |
| dropout | `nt_dropout` | inverted dropout (training only) |
| add/mul/scale | `nt_add` / `nt_mul` / `nt_scale` | elementwise ops |
| scale by tensor | `nt_scale_by_t` | y[i] = a[0] * x[i], a is scalar tensor |
| concat | `nt_concat` | per-position concatenation |

every single one has a correct backward pass. every single one passes numerical gradient checking — checked twice. debugging gradient errors in C without a debugger at 4 AM rewires the brain in ways formal verification theorists dream about.

<a id="readme-owned-sampling"></a>

### owned sampling


Haiku's next word has its own random state. `nt_rng_seed`, `nt_rng_u32`,
`nt_rng_uniform`, and `nt_rng_index` operate on a caller-owned `uint64_t`:
PCG32 XSH-RR, fixed stream 54, exact replay, and unbiased bounded draws.
Copying that state copies the continuation. Tensor initialization keeps its
existing `nt_seed` stream.

`nt_rng_categorical` samples nonnegative weights at a positive temperature;
`nt_categorical_index` takes an explicit draw for reference replay. Scaling
and logarithms keep the distribution finite across the float32 weight and
temperature range. Both validate before publishing outputs; invalid calls
preserve the caller's state. These functions allocate no memory and leave
the input weights intact. See [sampling](docs/SAMPLING.md) for the API, exact
draw convention, reference vectors, and gates.

```c
uint64_t voice;
nt_rng_seed(&voice, 42);
float weights[] = {0.0f, 1.0f, 3.0f};
int choice;
if (nt_rng_categorical(&voice, weights, 3, 0.7f, &choice) == 0) {
    // choice addresses a positive-weight entry; voice now owns the next draw.
}
```

<a id="readme-numerical-values"></a>

### numerical values


Haiku's two small learners keep their parameters, activations, and gradients in
AML arrays. Seven stateless CPU operations give that language canonical NoTorch
arithmetic without sharing a mutable tape between voices:

| C entry point | Operation |
| --- | --- |
| `nt_linear_values` | Row-major `W*x+b`, bias-first float accumulation |
| `nt_linear_vjp_values` | Packed weight, bias, and input derivatives |
| `nt_tanh_values` | Elementwise tanh |
| `nt_tanh_vjp_values` | Reverse derivative from saved tanh outputs |
| `nt_mse_grad_values` | Mean squared loss and prediction derivatives |
| `nt_sgd_values` | Fresh parameter values after plain SGD |
| `nt_rng_normal_values` | Standard normal draws from caller-owned PCG32 state |

The caller supplies disjoint output storage and publishes it after success.
These functions allocate nothing, retain no pointers, and leave the global tape
untouched. Finite operands, dimensions, derivative domains, and results are
checked. An arithmetic failure may leave scratch output partially written;
discard it. Normal draws advance the stream only after the complete call
succeeds, consuming exactly two words per value with no hidden spare cache.
Model composition, clipping, and experience belong to the organism.

See [numerical values](docs/NUMERICAL_VALUES.md) for packed layouts, arithmetic
order, normal reference vectors, and the native verification gate.

#### Owned parliament values

`nt_parliament_elect_values`, `nt_parliament_inject_values` and `nt_oja_values`
provide the bounded CPU numerical seam for DoE-derived organs. Election
returns normalized gates and next consensus; injection computes the low-rank
mixture; Oja returns detached A/B candidates and an explicit next rank cursor.
Inputs, per-expert cursors and noise belong to the caller. The operations make
no allocation, retain no pointers and enter no tape or optimizer. Failed calls
preserve every output byte, including late arithmetic failures and aliases.

Haiku keeps expert lifecycle, immune verdicts, provenance and publication in
AML. These numerical operations remain separate from plain PEN7 inference;
the two lexical weight bodies stay frozen. `make check_parliament_values`
checks independent equations, all-rank coverage with private cursors, eight
parallel owners, tape isolation and deliberate red controls. CPU values are
the verified path here; existing Metal parliament kernels remain separately
exposed.

<a id="readme-sentencepiece-unigram"></a>

### SentencePiece Unigram


Haiku's original tokenizer now lives in NoTorch. `sentencepiece.h` loads the
650-piece `.model` directly, including its embedded `nfkc_cf` normalization
map. The native C path keeps exact Unigram scores and ties, user-defined
symbols, and the full surface of consecutive unknown characters. That last
part carries a Russian word or an emoji cluster through the English vocabulary.

`nt_spm_load` / `nt_spm_load_memory` create immutable owned models;
`nt_spm_encode` returns owned normalized text and `{id, offset, length}` spans.
Parallel voices can share a model while each call owns its scratch and result.
Failed operations publish nothing. The archive and shared library include this
implementation; no protobuf or SentencePiece runtime package is needed.

`nt_spm_identity` returns the SHA-256 of the exact owned model bytes. Its
immutable identity survives replacement of the original file, so a resumed
organism can compare the tokenizer it actually loaded. The native
[SHA-256 primitive](docs/SHA256.md) is also available through `sha256.h`.

The [API, supported model profile, and reproduction commands](docs/SENTENCEPIECE.md)
pin the original model and SentencePiece 0.2.2 oracle. `make check_sentencepiece`
runs embedded normalization/Viterbi references, malformed inputs, allocation
faults, and concurrent readers. `SPM_MODEL=path/to/haiku_sp.model` adds the
original Haiku corpus. Haiku's lowercase, `▁` removal, trigrams, and experience
remain in AML.

<a id="readme-optimizers"></a>

### optimizers


#### plain SGD

`nt_tape_sgd_step(lr)` applies `p -= lr * grad` to trainable parameters.
Frozen parameters and parameters without gradients stay fixed. Adam/Chuck
state and current gradients stay intact; the caller owns clipping and decay.
Haiku's MathBrain and recursive selector use tanh at both layers and scalar
squared error, composed from the existing arithmetic:

```c
int diff = nt_add(score_idx, nt_scale(target_idx, -1.0f));
int loss = nt_mul(diff, diff);
nt_tape_backward(loss);
nt_tape_sgd_step(0.01f);
// Haiku then clamps its own parameters to [-5, 5].
```

#### the diagonal baseline

the classic per-parameter diagonal step: `m̂ / (√v̂ + ε)`, bias-corrected first and second moments. you know the drill. (the call keeps a legacy symbol name from before the house-optimizer convention.)

```c
nt_tape_adam_step(0.001f);
```

#### the diagonal baseline + decoupled decay

same, but with decoupled weight decay — because your embeddings don't need regularization but your dense layers probably do.

```c
nt_tape_adamw_step(0.001f, 0.1f, 0.9f, 0.999f);
```

supports `no_decay` flag per parameter — mark your embeddings with `nt_tape_no_decay()` and they'll be left alone. like cats. don't bother them.

#### the Chuck optimizer

ah yes. **Chuck**. the self-aware optimizer. the one that watches its own gradients and goes "hmm, maybe i should slow down here" or "this parameter isn't doing anything, let me freeze it" or "we've been stuck for too long, time for some noise".

```c
nt_tape_chuck_step(0.01f, loss_val);
```

5 effective levels of awareness (and four more reserved for sentient-mode):

1. **global loss trend** → adaptive damping (λ)
2. **per-parameter gradient monitoring** → individual learning rate scaling
3. **stagnation detection** → automatic noise injection
4. **parameter freezing** → skip updates for dead parameters
5. **multi-scale awareness** → macro-level patience with LR decay

constants (window size, trend thresholds, noise decay, freeze threshold, macro interval) are synced with the PyTorch Chuck port in `iamolegataeff/chuck.optimizer` — any change hits both implementations or they drift.

it's the diagonal baseline, but with opinions. think of it as a baseline that went to therapy, got a mindfulness app, and now checks in with itself every step. `"how are my gradients feeling today?"` — actual question the Chuck optimizer asks itself (metaphorically) (or is it?).

more details: [github.com/iamolegataeff/chuck.optimizer](https://github.com/iamolegataeff/chuck.optimizer)

#### Chuck: Loss Architect

Chuck's training world now has an explicit action language:
**state → policy → typed action → measured consequence → acquired experience**.
The executor accepts `hold`, `brake`, `push`, and bounded dampening, LR-scale and
noise setters. The first learned policy is a **163-parameter** outcome model
choosing among hold/brake/push. It learns from loss measured on the same window
before and after its action. Each life carries its weights, history, RNG and
pending decision through save/resume.

`nt_tape_chuck_step` keeps the canonical trajectory. Absent, disabled, empty and
legacy Architect configurations select that same policy. The learned Architect
selects global actions; per-parameter Chuck state and updates retain their local
policy. Configuration is [inspectable JSON](examples/chuck-loss-architect.json),
and the public C API is [chuck_architect.h](chuck_architect.h).

The first recorded experiment trains SimpleLLM (450,688 parameters) and HeVLM
(1,123,456) across two seeds and four arms, 512 steps each. All canonical/legacy
pairs match through final weights. Acquired policy weights change 426/512
decisions on each seed-73 run; seed 42 records zero. The receipts retain every
comparison and the measured consequence that first changes the next choice.

```bash
make check_chuck_architect BLAS_FLAGS= BLAS_LIBS=
make check_chuck_scenarios BLAS_FLAGS= BLAS_LIBS=
make check_chuck_future BLAS_FLAGS= BLAS_LIBS=
make test_chuck_architect_mutations
make chuck_architect_train BLAS_FLAGS= BLAS_LIBS=
```

[Architecture and objective](docs/chuck-loss-architect.md) ·
[two-body training recipe and receipts](experiments/chuck_loss_architect/README.md).
WOLFE supplies the finite tool-calling lineage; Netta supplies the
action/consequence/experience lineage. This architecture lives in notorch training.

[Scenario gates](docs/chuck-scenarios.md) cover interrupted lives, locale-independent
JSON, pending-credit consistency, invalid gradients and CPU/device transitions.
The CUDA gate exercises native forward/backward and Chuck on an NVIDIA GPU;
the separate host-emulation gate checks mirror ownership. Controlled action
forks compare future consequences while preserving the host's exact continuation.
The [two-body action comparison](experiments/chuck_loss_architect/scenarios/README.md)
records 16 common snapshots: PUSH wins immediate loss at all 16, while another
action wins or ties for best future-probe loss after 16 updates at seven snapshots.
All 2,048 corresponding host steps and final saved states match after restoration.

The Architect can now acquire **future-action comparisons** through
`nt_chuck_architect_fit_comparison`: measured HOLD/BRAKE/PUSH outcomes from one
saved world train all three heads against their HOLD-relative advantage.
Replay changes policy weights while preserving online history, counters and the
v1 saved-life format. The [fixed two-body experiment](experiments/chuck_loss_architect/future/README.md)
teaches a SimpleLLM life, adapts a copy on HeVLM, and freezes both before new-seed
evaluation. [Research notes](docs/chuck-learned-policy-research.md) connect the
experiment to learned optimizers, executable training controllers and delayed
credit, with primary sources and their recorded failures.

The first future-credit run performs 8,192 comparison fits. Both acquired lives
switch from initial HOLD to PUSH on all 16 evaluation states and match the
constant-PUSH reference: 4/8 optimal choices per body. HeVLM adaptation changes
scores but no choices. The separately untouched seed 211 has the same 2/4
optimal choices per body. Learning conditional BRAKE choices is the next
question; all 4,096 paired host steps and final saved states remain exact.

`nt_chuck_architect_fit_conditioned` gives each saved world's measured action
differences their own scale. Its HOLD-relative targets divide by the largest
finite absolute action difference, with a documented floor. The raw losses and
the scale stay in the receipt. The same 163 parameters learn these conditioned
action scores; the earlier relative-loss objective remains available unchanged.
`nt_chuck_architect_feedback_frozen` then lets a saved policy act throughout a
real training trajectory: consequences advance its temporal history while its
acquired weights stay fixed. The [conditional-credit protocol](experiments/chuck_loss_architect/conditional/README.md)
separates common-state action comparisons from this repeated-action deployment.

The clean two-body run acquires conditional choices on new seeds 307/509:
SimpleLLM selects an optimal H16 action at 6/8 states; HeVLM reaches 5/8 before
adaptation and 6/8 afterward, against the old policy's 4/8 on each body. In
24 complete 512-step deployments, both conditioned lives use HOLD, BRAKE and
PUSH. Final held-out loss regresses against the old PUSH life on both SimpleLLM
seeds; HeVLM improves on seed 307 and regresses on 509. Four policy save/load
repeats preserve the complete continuation and final bytes. The experiment now
records acquired conditionality and the consequences of repeated deployment;
its next credit must learn from the trajectories those choices create.

`nt_chuck_architect_intervene` executes an explicit available action and invokes
one same-window evaluator to acquire its actual consequence. The completed life
retains the executed action and advances native history with frozen weights.
This lets the [lived-state experience](experiments/chuck_loss_architect/lived/README.md)
branch from the Architect's own visited training states: after HOLD, BRAKE or
PUSH, the parent keeps selecting actions from each branch's evolving history.
A paired HOLD-continuation student receives the same source worlds and fitting
schedule. The selected parent branch must reproduce the ordinary parent's next
sixteen transitions, and every diagnostic returns the host to its exact state.

The clean run fits two 163-parameter students from thirty-two visited worlds,
16,384 updates each, then seals both before seeds 701/907. Continuation changes
the measured-best action sets at 11/32 new worlds. Under parent-policy
continuation, the policy-taught student reaches 12/16 optimal SimpleLLM choices
against the parent's 10/16; HeVLM stays at 9/16 with higher mean regret. In full
512-step deployments, both students finish behind the parent on all four
body/seed pairs. Policy continuation improves over the HOLD-taught student on
both SimpleLLM seeds and one HeVLM seed. All 1,024 selected-branch transitions,
4,096 paired host steps and four policy save/load continuations remain exact.

The [student-trajectory experiment](experiments/chuck_loss_architect/trajectories/README.md)
now gives the source life and continuation policy separate identities. Both
refits begin from the sealed policy-taught student and learn through the same
student continuation: one acquires parent-reached states, the other acquires
student-reached states. Eight earlier checkpoints retain actual temporal history
and exact source restoration. `make test_chuck_trajectories` checks this boundary,
including a deliberately wrong continuation and action-to-outcome association.

The fixed two-body run completes 26,624 body updates, 32,768 policy fits and
576 readouts. On new seeds 1013/1217, parent-source refitting improves the
initial student's final held-out loss in all four 512-step deployments.
Student-source refitting improves both HeVLM runs and regresses both SimpleLLM
runs; it beats the matched parent-source refit in one of four cases. Both refits
reduce common-state mean H16 regret on both bodies, while canonical Chuck keeps
lower final loss than all three learned lives in these four pairs. Acquired
experience changes the first choice at identical observations and then the
world reached by later choices. The complete curves, action histories and
regressions remain in the linked experiment; 1,536 source transitions and all
four save/load continuations are exact.

The [living acquisition loop](experiments/chuck_loss_architect/living/README.md)
puts measured consequences back into the same ongoing training life. At sparse
checkpoints it branches HOLD/BRAKE/PUSH under the current policy, restores the
complete source world, fits only its 163 weights, and selects the next action.
Receipts compare choices before and after acquisition at identical observations.
Frozen and explicitly rotated-credit lives give this experiment named controls;
the native mechanism is checked by `make test_chuck_living`. The ordinary Chuck
trajectory and the v1 saved-life format remain intact.

The fixed living run completes 16,640 body updates and 2,560 policy fits on two
new seeds per body. Acquisition directly changes 16 next actions at unchanged
observations. Living credit improves final held-out loss over the frozen life
in 3/4 pairs and over rotated credit in 4/4. It improves over canonical Chuck on
both HeVLM seeds and regresses on both SimpleLLM seeds. Probe-off and saved-life
continuations remain exact; the linked receipts retain the Simple 2357 regression.

<a id="readme-bit-level-precision--bitnet-b158"></a>

### bit-level precision — BitNet b1.58


notorch has first-class support for **ternary-weight training** via `nt_bit_linear` and `nt_bit_seq_linear`. this is BitNet b1.58 (Ma et al., 2024): every weight is quantized to `{-1, 0, +1}` via `absmean` during the forward pass; activations are quantized to int8 via `absmax`; the backward pass uses the **Straight-Through Estimator** (gradient flows through the quantization step as identity, so `dW = dout ⊗ x`, `dx = W^T @ dout` using the full-precision `W`).

```c
int y = nt_bit_linear(w_idx, x_idx);             // y = bitquant(W) @ x
int Y = nt_bit_seq_linear(w_idx, x_idx, T);      // same, over T positions
```

on the `USE_BLAS` path, BitLinear dispatches to a single `cblas_sgemm(NoTrans, Trans)` call on pre-quantized operands — the ternary `W` is pre-flattened to float, the int8-range `x` is pre-scaled, per-position output rescale is applied afterwards. this turned out to be about **18% faster per training step** on Apple Accelerate vs the naive per-output-loop path. on OpenBLAS the win is similar.

**tests:** `tests/test_bitnet_ops.c` (118 gradient assertions) — ternary quantize correctness, STE identity backward, gradient flow through sequences, gradient numeric check, end-to-end training convergence of a tiny BitNet MLP.

**reference:** [ariannamethod/microgpt-1bit](https://github.com/ariannamethod/microgpt-1bit) is a **pure-Python** BitNet b1.58 microGPT — 2.69M char-level, train_best **1.6226** / val **2.0314**, 10000 steps, zero NaN, 10 MB FP32 ternary-packing to ~1.4 MB. it's an external algorithm reference, not a notorch build: notorch's own `nt_bit_linear` / `nt_bit_seq_linear` were validated against its numbers.

<a id="readme-swiglu-ffn"></a>

### SwiGLU FFN


the modern FFN used by LLaMA, Qwen, BitNet and most post-2023 transformers. instead of `y = W_down @ GELU(W_up @ x)`, SwiGLU computes `y = W_down @ (SiLU(gate) * up)` where `gate = W_gate @ x` and `up = W_up @ x` are two separate projections gated element-wise.

```c
int gate = nt_seq_linear(w_gate_idx, x_idx, T);
int up   = nt_seq_linear(w_up_idx,   x_idx, T);
int h    = nt_swiglu(gate, up);                        // SiLU(gate) * up
int out  = nt_seq_linear(w_down_idx, h, T);
```

correct backward pass (chain rule through both branches), finite-difference verified. plays fine with `nt_bit_seq_linear` too — our BitNet examples use a BitLinear gate/up with a full-precision down-projection, same as the reference BitNet-1.58 configuration.

<a id="readme-spa--sentence-phonon-attention"></a>

### SPA — Sentence Phonon Attention


SPA is an **inference-time** helper: it lets a decoder condition next-token sampling on how "connected" the current sentence is to recent history, without any extra trained parameters.

```c
// 1. Build a sentence embedding via exponentially-weighted mean of token embeds.
float emb[dim];
nt_spa_embed_sentence(tokens, n_tokens, W_embed, vocab_size, dim, 0.85f, emb);

// 2. Score its connectedness to a small history of previous sentence embeds.
float conn = nt_spa_connectedness(emb, dim, history_embeds, n_history);

// 3. Sharpen or soften the logit distribution based on that score.
nt_spa_modulate_logits(logits, V, conn, 0.3f);
```

No tape or gradients enter these helpers. Token `i` receives weight
`alpha^(n_tokens - 1 - i)`: smaller alpha gives stronger recency bias;
alpha 1 gives a uniform mean. Connectedness is the maximum softmax attention
weight over the supplied sentence history. Logit modulation divides by
`max(0.001, 1 - strength * connectedness)`; positive strength sharpens sampling.

Originated in the [PostGPT](https://github.com/ariannamethod/postgpt) lineage
and developed through [Q](https://github.com/ariannamethod/q) (`postgpt_q.c`),
then ported here as reusable perception. These three functions remain
inference-only. [Sentence Phonon Agent](#readme-spa--sentence-phonon-agent) adds
persistent action selection and consequence learning above this sensory field.
Gradient flow through the sensory operations remains an open direction.
SPA is also used in [microgpt-1bit](https://github.com/ariannamethod/microgpt-1bit).

<a id="readme-spa--sentence-phonon-agent"></a>

### SPA — Sentence Phonon Agent


Sentence Phonon Attention is the sensory organ. **Sentence Phonon Agent** lives
above it: a persistent 267-parameter policy observes a sentence field, selects
`KEEP`, `RESEED_LEFT`, or `RESEED_RIGHT`, and learns from the host's measured
consequence. The host executes the action; the Agent carries learned weights,
action/outcome history, private RNG, and pending credit through save/resume.

`spa_agent.h` exposes `select`, `choose`, and `observe`, plus an explicit legacy
policy and imitation training. Null/disabled mode preserves ordinary SPA.
Raw connectedness, coherence, novelty, repetition, collapse, continuity, and
regeneration cost remain separate in its receipts. A weight-only counterfactual
holds observation, history, and RNG fixed to test acquired experience directly.

Lineage: **PostGPT → SPA → Q → Sentence Phonon Agent**. Meta SONAR/LCM inform
the sentence/concept computation level; WOLFE informs typed actions; Netta
informs acquired consequences; Chuck: Loss Architect supplies a contemporary
parallel inside notorch. The implementation is native C in `spa_agent.c`.

```bash
make check_spa_agent BLAS_FLAGS= BLAS_LIBS=
make test_spa_legacy_parity test_spa_agent_mutations
make spa_agent_demo BLAS_FLAGS= BLAS_LIBS=
```

[API and research](docs/spa-agent.md) ·
[Pretrained SimpleLLM experiment](experiments/spa_agent/README.md) ·
[Common-state action consequences](experiments/spa_agent/scenarios/README.md)

The native experiment host can fork each valid sentence action from one saved
state and measure immediate and later consequences. Its optional diagnostics
preserve the ordinary trajectory and saved Agent life byte for byte.

`capture_experience`, `score_experience`, and `fit_comparison` let the same
policy learn from measured alternatives at a host-defined future horizon.
Each action learns its reward relative to paired KEEP, with separate raw axes
and mean Huber loss. Replay changes policy weights while preserving the
captured sentence/history input and the life's online state. The
[future-credit experiment](experiments/spa_agent/future/README.md) records
training, new-state evaluation, shuffled credit, and fixed-action controls.

`fit_repeated` accepts repeated consequences from the same sentence state.
It averages individually clipped native rewards, forms KEEP-relative targets,
and makes one policy update. The host retains each raw outcome and its RNG
provenance. The [paired-continuation experiment](experiments/spa_agent/replicates/README.md)
compares one continuation with eight while holding the policy and fit budget fixed.

`fit_conditioned` optionally scales those KEEP-relative targets by the largest
absolute target in that state, with a host-specified positive floor. It retains
the original mean rewards and the exact scale in a separate receipt. This
changes learning amplitude and relative state weighting; usefulness is measured
against the original reward. The [conditioning experiment](experiments/spa_agent/conditioned/README.md)
holds perception, policy capacity, fitting budget and body fixed.

Python uses the same native engine and canonical saved life:

```python
import SPA

agent = SPA.Agent(SPA.Config.default(mode=SPA.Mode.LEARNED))
# Host supplies observations, executes choose(...).action, then calls observe(...).
```

Build `make shared`, put `python/` on `PYTHONPATH`, and run
`python3 examples/spa_python.py`. [Python API and host loop](docs/spa-python.md)
cover perception, action execution, comparison and conditioned-consequence learning,
and C/Python resume.
`make test_spa_python` checks the loaded C ABI and byte-identical continuation.

<a id="readme-lora--adapter-training"></a>

### LoRA / adapter training


any parameter can be frozen mid-tape, so standard LoRA / adapter training works out of the box:

```c
int base_w = nt_tape_param(W_base);
nt_tape_freeze_param(base_w);              // Chuck skips it, grads still propagate

int lora_a = nt_tape_param(A);             // [in_dim, rank]
int lora_b = nt_tape_param(B);             // [rank, out_dim]
// ... build forward with base + A @ B ...
```

`nt_tape_freeze_param(idx)` marks a param as frozen — Chuck (and the legacy diagonal-baseline steps) skip its update, but the autograd still propagates gradients through it so A/B adapters downstream get real signal. combined with `nt_tape_no_decay()` for embeddings, this covers most real SFT + adapter workflows without plumbing.

<a id="readme-blas-inference-api"></a>

### BLAS inference API


for inference engines that don't want to pay the tape-recording cost per token, notorch exposes the BLAS matmul paths directly:

```c
// C[m,n] = A[m,k] @ B[k,n]         — full matmul
void nt_blas_mm(float *C, const float *A, const float *B, int m, int k, int n);

// C[m,n] = A[m,k] @ B[n,k]^T       — common for attention (K,V stored row-major)
void nt_blas_mmT(float *C, const float *A, const float *BT, int m, int k, int n);

// out[m] = W[m,n] @ x[n]           — hot-loop matvec for per-token inference
void nt_blas_matvec(float *out, const float *W, const float *x, int m, int n);

// out[m] = Wq[m,k] @ x[k]          — PACKED quantized matvec: weights stay packed
//                                    (no dense-f32 blow-up), dequantized inline per block.
//                                    dtype = GGUF type code, full set:
//                                    F32 / F16 / Q4_0 / Q5_0 / Q8_0 / Q4_K / Q6_K.
int  nt_qmatvec(float *out, const uint8_t *Wq, int dtype, const float *x, int m, int k);
```

under `USE_BLAS` these dispatch to `cblas_sgemm` / `cblas_sgemv` (Accelerate on macOS, OpenBLAS on Linux). without BLAS they fall back to the naive C loops — correct, just slower. the example engines reach the same BLAS path directly through their own local wrappers in their hot paths: `infer_gemma.c` / `infer_llama.c` / `infer_janus.c` call `cblas_sgemm`, and `infer_llama3_bpe.c` calls `cblas_sgemv` (scalar fallback without `USE_BLAS`).

<a id="readme-audio-front-end--conv1d-stft-log-mel"></a>

### audio front end — conv1d, STFT, log-mel


speech models need two things this library did not have: a 1-D convolution, and everything that turns a waveform into a spectrogram. forward-only, no tape, pre-trained weights — the same shape of API as the image ops.

```c
// out[Cout,Lout] = weight[Cout,Cin*K] @ im2col_1d(in) + bias   — nt_conv2d, one dimension down
int  nt_conv1d(float *out, const float *in, const float *weight, const float *bias,
               int Cin, int Lin, int Cout, int K, int stride, int pad);

// the same with every unfolded column rounded to f16 before the GEMM
int  nt_conv1d_f16cols(float *out, const float *in, const float *weight, const float *bias,
                       int Cin, int Lin, int Cout, int K, int stride, int pad);

// unfold [Cin,Lin] -> columns [Cin*K, Lout], row (c*K + k)
void nt_im2col_1d(float *col, const float *in, int Cin, int Lin, int K, int stride, int padding);

// periodic Hann: w[i] = 0.5 * (1 - cos(2*pi*i/n))
void nt_hann_window(float *w, int n);

// power spectrum [n_frames][n_fft/2+1]; window may be NULL for rectangular
int  nt_stft(float *power, const float *signal, int n_signal,
             int n_fft, int hop, int n_frames, const float *window, int n_threads);

// the whisper-shaped front end, end to end
typedef struct { int n_mel, n_len, n_len_org; float *data; } nt_mel;   // [n_mel][n_len], mel-major
int  nt_logmel(nt_mel *out, const float *pcm, int n_samples,
               const float *filters, int n_mel, int n_fft_bins,
               int n_fft, int hop, int pad_tail, int n_threads);
void nt_mel_free(nt_mel *m);
```

`nt_conv1d_f16cols` is not an approximation of `nt_conv1d`. ggml builds its im2col tensor as `GGML_TYPE_F16` (`ggml_conv_1d`), so an engine reproducing a ggml graph bit for bit has to round where ggml rounds; the weights and the accumulation stay f32 and only the columns move.

the transform is a real-input Cooley-Tukey recursion that splits while the length is even and drops to a direct DFT at the first odd length, indexing one table of `2*pi*i/n_fft` sines and cosines at a stride. whisper's `n_fft` 400 is `2^4 * 25`, so it runs 400 → 200 → 100 → 50 → 25 and transforms the 25 directly — that is what ggml does, and zero-padding 400 up to 512 for a tidier radix-2 would be a correct FFT of a different signal. the mel filter bank is supplied by the caller and never generated here: a speech model ships its own inside the weight file, and a nominally equivalent one is a different model.

**precision.** this op family exists to reproduce a reference graph exactly, so floating-point contraction is disabled per-function on the four that would otherwise fuse (`nt_dft_real`, `nt_fft_rec`, `nt_stft_frame`, `nt_stft_worker`). every other kernel in the library keeps its FMAs. the reason is measured, not theoretical: the same log-mel source compiled `-std=gnu11` rather than `-std=c11` differs by 1.5e-05 on `jfk.wav`, because GCC contracts multiply-adds into FMAs under one and not the other, and that lands an encoder activation an f16 ulp off the oracle.

**measured**, phone-1 (Galaxy A56, Exynos 1580, Ubuntu 24.04 chroot, aarch64, OpenBLAS), cores 4-7. `ears` — the whisper port these ops came out of — switched to them and re-run against whisper.cpp's own `whisper_pcm_to_mel` and encoder:

| check | result |
|---|---|
| log-mel vs the hand-written original, 3 wavs | byte-identical |
| encoder post-conv activations `[1500 384]`, jfk/tiny | byte-identical |
| `gate_mel`, 328000 values vs whisper.cpp | max\|d\| = 0.000e+00 |
| `gate_encoder`, 576000 values | max\|d\| = 4.861e-02 |
| `gate_transcript`, tiny + base, 3 wavs | 6 of 6 token for token |
| `nt_logmel` on jfk.wav (176000 samples, n_len 4100) | 45.6 ms 1 thread, 21.3 ms 4 threads |

tests: `make test_conv1d` (20 assertions, against a triple loop written from the definition in double, at shapes up to the whisper stem's `Cin=384 K=3`) and `make test_logmel` (25 assertions, STFT against a direct O(n²) DFT, run at 1 and 6 threads and asserted bit-identical between them). both are in `make test`.

<a id="readme-inference--notorch-runs-models-it-doesnt-just-train-them"></a>

### inference — notorch runs models, it doesn't just train them


the lie everyone tells you is that you train in one framework and *run* in another — train in PyTorch, export to GGUF, hand it to llama.cpp to actually generate tokens. notorch doesn't outsource the second half. it runs what it trains, and it runs models it never trained — any llama.cpp GGUF, in C, including a 24-billion-parameter quantized model on a Mac Mini.

the obstacle is memory. a Q4_K weight is 4.5 bits; dequantize it to f32 and you get an 8× blow-up that turns a 14 GB model into ~96 GB you do not have. so notorch doesn't dequantize it. the weights never leave their packed GGML encoding — each block is reconstructed *inside* the matvec: Q4_K on the Apple GPU (`nt_metal_q4k_matvec`, weights registered **resident** so they upload once, not per token), Q6_K per-block across CPU cores. the only f32 in the building is the activations.

that packed reconstruction is generalizing past the Metal/example corner into a CPU-agnostic library primitive. `nt_qmatvec(out, Wq, dtype, x, m, k)` keeps weights packed and dequantizes each block inline for the **whole GGUF dtype set on the CPU** — F32, F16, Q4_0, Q5_0, Q8_0, Q4_K, Q6_K — dispatched by dtype, with the Q6_K kernel lifted out of `infer_gguf_metal.c` into the library (F16 alone halves the weight RAM vs dense f32, and is converted per element rather than materialized). each format is verified bit-close to `gguf_dequant → cblas` (relative error ~1e-6 across all seven, `tests/test_qmatvec`). it means the CPU no longer has to blow Q4_0/Q8_0 up to f32 the way the f32 engines below do. the primitive is correctness-complete; wiring the runners onto it (so a Q4_0 model stays packed end-to-end) is in progress. and the speed path has teeth: an int8 dynamic-activation-quant matvec (`nt_qmatvec_i8` — quantize the activation, dot it against the packed weights with NEON SDOT, the llama.cpp/MNN trick) clocks **22.9× over scalar f32-dequant** on a Q4_0 kernel (neo A18 Pro, `tests/bench_qmatvec.c`) — an approximate fast path, `nt_qmatvec` kept exact. row fan-out reuses an OpenMP caller/runtime team when present, and the non-OpenMP path now keeps persistent pthread workers warm instead of creating them for every decode matvec; `NT_QMV_POOL=0` restores the old per-call pthread fallback, while `NT_QMV_THREAD_MIN` / `nt_qmv_set_thread_min` still set the threading floor. the other dtypes and x86 AVX-VNNI are next.

measured on a Mac Mini M4 Pro (24 GB): Mistral-Small-24B at Q4_K_M (~14 GB on disk) loads in 3.6 s, 0 swap, 10.6 GB resident, and generates at **~13.5 tok/s**; the lighter Mistral-Nemo-12B runs at **~27 tok/s** on the same host — one body resident per turn, coherent correct output. (these are the two Yent flagship bodies — the deep `small24` and the fast `nemo12` — driven by this Metal path.) the same source runs Qwen3 and Llama-3 on an 8 GB phone-class A18 Pro. one forward handles two RoPE conventions, auto-detected — interleaved for llama/mistral (weights pre-permuted by llama.cpp's converter), NEOX + per-head q/k-RMSNorm for qwen2/qwen3 — with the byte-level BPE read straight out of the GGUF. GQA, attention bias (Qwen2), and tied embeddings are detected from the tensors.

```bash
make infer_gguf_metal     # Apple Silicon; needs notorch_metal.o
./examples/infer_gguf_metal model.gguf "The capital of France is" 40 0
```

the f32 engines are still here for what fits in RAM without packing:

| engine | architectures | tokenizer | weights |
|---|---|---|---|
| `infer_gguf_metal.c` | llama / mistral / qwen2 / qwen3 (GGUF) | byte-BPE from the GGUF | **packed** Q4_K→Metal, Q6_K→CPU; rest f32 |
| `infer_gemma.c` | Gemma-3 (embed-scale, QK-norm, pre/post norms) | SentencePiece `tokenizer.json` | f32 dequant + BLAS |
| `infer_llama.c` | llama / SmolLM2 / Qwen2 (GGUF, f32) | byte fallback | f32 dequant + BLAS |
| `infer_llama3_bpe.c` | LLaMA-3 (own `.bin`, MHA+RoPE+SwiGLU) | notorch-native BPE (merges) | f16 / f32 |
| `infer_janus.c` | Janus RRPRAM / Resonance (own `.bin`) | char / byte | raw f32 |

fuck torch — but also, you do not need llama.cpp to *run* what you built. the packed-Metal path is what turns "run a 24B on the laptop you already own" into a true sentence.

#### the harness is a library, not just a binary

`harness/` is the small one: GGUF in, text out, one `nt_arch` interface, one file per family — `llama`, `gemma4`, `olmoe`, `mamba`, and the Method's own `resonance` and `janus`. every family claims its names explicitly and an architecture nobody claims is refused, not quietly run through llama: a file the harness has never seen is a file it has never been tested on. the CLI on top of it is `main.c` — and `main.c` is *only* the CLI. everything a body needs is in the archive next to it.

```bash
make lib lib_harness && make install PREFIX=/opt/homebrew
cc -I$PREFIX/include/ariannamethod body.c \
   -L$PREFIX/lib -lnotorch_harness -lnotorch \
   -framework Accelerate -lm          # macOS; -lopenblas on Linux, nothing without BLAS
```

the backend flag is not optional and neither is `-L`: both archives call into whatever BLAS the tree was built with, and leaving the linker to find `libnotorch` on its own is how it finds a *shared* one instead — `-lnotorch` prefers `libnotorch.dylib` over `libnotorch.a`, so a stale dylib anywhere on the search path silently replaces the library you just built, and the missing symbols read like an archive ordering problem. `make clean` removes ours; point `-L` at the prefix you installed to.

```c
#include "harness/archs.h"
gguf_file *gf = gguf_open(path);
const nt_arch *arch = nt_pick_arch(gf->arch);   /* NULL if no family claims it */
if (!arch) return;
nt_dims dims; void *model = arch->load(gf, &dims);
if (!model) return;                             /* a file short one weight is refused here */
kv_cache *kv = kv_new(dims.n_layers, max_seq, dims.kv_dim);
if (!kv) return;                                /* all of it or NULL, never half a cache */
int rc = arch->forward(model, kv, ids, n, 0, logits);
if (rc != NT_OK) fprintf(stderr, "%s\n", nt_strerror(rc));
```

every one of those checks is load-bearing and every one of them was added on 2026-09-12, after an outside audit found the harness compiling as a library without behaving like one: `forward` returned `void` and could not report a refusal, `kv_new` handed back a live object with no storage when the allocation failed, and a GGUF missing an attention matrix loaded fine and then answered a different sentence on a scalar build and aborted inside BLAS on Accelerate. `nt_check_call` in the runtime now refuses a bad token id, an impossible position or a mismatched cache before any family touches it, and on a refusal `logits` is not written at all rather than half written.

two archives on purpose. `libnotorch` is the substrate anything can use — tensors, kernels, GGUF. `libnotorch_harness` is family code that only means something to a caller running models: the six forwards, the runtime, the KV cache, the GGUF-embedded BPE. an organism links both and vendors neither, which is the difference between depending on notorch and forking it.

`make test_consumer_link` proves it the only way that counts: install into a throwaway prefix, build a program from outside the tree with nothing but those two `-l` flags, run a model through it — and then build it *again* without `-lnotorch_harness` and require that one to fail. `make test_repeat` covers the other half of a runtime contract: a family that keeps state outside the KV cache — Mamba's scan, Janus's running low-rank sum — has to clear it when a sequence starts, and the check is exact equality between two identical runs, because Janus drifted 0.49 on the logits while keeping its argmax and nothing noticed.

#### the harness on an NVIDIA GPU — `libnotorch_cuda`

`harness/cuda_decode.cu` is the `llama` family (llama, mistral3, qwen2, qwen3) and `gemma3` a second time, on an NVIDIA GPU, behind the same `nt_arch`. the twin loads through the CPU family's own loader and uploads what it parsed, Q8_0 still packed, so the metadata checks and tensor lookups exist once. `forward`, `forward_residual` and `forward_multi` keep their contracts — the residual callback still sees host rows between layers, refusals still leave the logits unwritten — and the KV cache lives on the device: a caller takes it from the family's `kv_new` and returns it to `kv_free`, and a host cache handed to the GPU is refused with `NT_E_CACHE`, not dereferenced.

```bash
make lib lib_harness libnotorch_cuda.a     # nvcc from CUDA_HOME (/usr/local/cuda), -arch=native
cc body.c -L. -lnotorch_cuda -lnotorch_harness -lnotorch \
   -L/usr/local/cuda/lib64 -lcudart -lstdc++ -lopenblas -lm
```

```c
#include "harness/archs.h"
#include "harness/cuda_decode.h"
const nt_arch *arch = nt_cuda_arch_for(nt_pick_arch(gf->arch));   /* NULL: no GPU twin */
void *model = arch->load(gf, &dims);
kv_cache *kv = arch->kv_new(model, max_seq);                      /* device memory */
int rc = arch->forward(model, kv, ids, n, 0, logits);             /* logits come back to the host */
arch->kv_free(model, kv);
```

the arithmetic is the CPU's wherever that costs nothing. the Q8_0 matmul keeps the `NT_NO_I8` kernel's order — lane = position in a block, `d·w` then a fused add in block order, the 32 partial sums folded in the AVX2 tree, the sequential retry when the fold overflows — and `make check_cuda_decode` holds it to `qmm` bit for bit. every reduction has a fixed order and no atomics, so a run repeats itself exactly and a row's logits do not depend on which rows share its batch. what still differs from the CPU is `expf`, `tanhf` and where the compiler fuses a product: 4.3e-6 at most on the test fixtures. against llama.cpp running exact F32 dequantizations of the same weights — Qwen2.5-7B, Gemma 3 4B and Qwen3-8B at Q8_0, five chat questions, 64 greedy steps — every forced argmax agrees, every free run is the reference's, and the largest logit difference is 1.9e-4 on the Qwens and 0.045 on Gemma.

on an NVIDIA A40, `NT_NO_I8`, 32 greedy steps (`make bench_cuda_decode`): Qwen2.5-7B Q8_0 at **25.2 tok/s** for one sequence and **124.4** for eight decoded together, Gemma 3 4B at 38.1 and 215.3, Qwen3-8B at 22.8 and 111.4. the host's own CPU, a Xeon Gold 6342 in the same mode with four workers per pool, does 3.1 and 4.1 on the 7B.

<a id="readme-alignment-training--dpo--grpo--distillation"></a>

### alignment training — DPO / GRPO / distillation


notorch isn't just a pretraining engine. three post-training methods ship as **runnable reference trainers** — each self-contained: with no args they random-init a model and train on a tiny in-code synthetic dataset; point them at real weights + a dataset file and they train that.

```bash
make train_dpo            # Direct Preference Optimization (Rafailov 2023) — ref-relative loss, JSONL {chosen,rejected}
make train_grpo           # Group Relative Policy Optimization (DeepSeek-R1) — rollout + rule-based reward + group advantage
make train_distillation   # Knowledge Distillation (Hinton 2015) — analytic soft-KD (τ²) + hard-CE
```

each is a single self-contained C file under `examples/` (~550–610 LOC) with its own reference model and a minimal dataset adapter. use them as templates: swap the model, point at your dataset, keep the loss + optimizer wiring. Reference-model parameters are held frozen via `nt_tape_freeze_param`, the same mechanism LoRA uses. These are reference implementations — GRPO does a single on-policy (REINFORCE-style) update with a scalar KL proxy, distillation injects the exact KD gradient (no soft-CE tape op needed); a production RLHF stack would add batched rollouts and a learned reward model.

<a id="readme-autograd"></a>

### autograd


the backward pass supports **38 operation types** (op IDs 0–37, each with a `NT_OP_*` constant). the tape records operations during forward, then backward walks it in reverse computing local gradients via the chain rule. standard reverse-mode AD.

**gradient checking**: every op is verified against finite differences (`(f(x+h) - f(x-h)) / 2h`). relative error tolerances from 0.01 to 0.3 depending on op complexity. all pass. including the annoying ones — GEGLU, SwiGLU, multi-head attention with multi-path gradients through Q/K/V, BitLinear with STE identity passthrough.

**gradient utilities**:
- `nt_tape_clip_grads(max_norm)` — global gradient clipping
- `nt_tape_accum_grads()` / `nt_tape_apply_accum(n)` — gradient accumulation for large effective batch sizes
- `nt_tape_freeze_param(idx)` — freeze a parameter (adapter / LoRA setups)
- `nt_nan_guard_check()` — NaN/Inf detection with automatic loss scaling. because sometimes your gradients decide to go to infinity and someone needs to tell them no.

<a id="readme-building"></a>

### building


```bash
# CPU with BLAS acceleration (recommended)
make

# CPU without BLAS (works everywhere, even on a potato)
make cpu

# CPU with in-house AVX2+FMA SIMD — zero external math library
make simd

# GPU (CUDA via cuBLAS)
make gpu

# Apple Silicon Metal — packed-Q4_K/Q6_K GGUF inference (runs 24B on a 24GB Mac)
make metal               # Q4_K matvec correctness test
make infer_gguf_metal    # the GGUF inference binary

# Shared library (for ctypes, Node FFI, Ruby Fiddle — anything that dlopens)
make shared

# Static library (for embedding in your project)
make lib

# Build and run tests
make test

# Clean
make clean
```

#### dependencies

- a C compiler (gcc, clang, whatever)
- `-lm` (math library, because we use sqrt and exp like civilized people)
- **optional**: OpenBLAS (Linux) or Accelerate framework (macOS) for BLAS-accelerated matmuls
- **optional**: x86_64 CPU with AVX2 + FMA (Intel Haswell 2013+, AMD Excavator 2015+) for `make simd` — zero external math library
- **optional**: CUDA toolkit for GPU support (cuBLAS-backed sgemm + element-wise + attention + cross-entropy kernels), and the harness decoders on the GPU (`libnotorch_cuda.a`, `make check_cuda_decode`)
- **optional**: Apple Silicon + Metal (macOS) for packed-Q4_K/Q6_K GGUF inference (`make metal` / `make infer_gguf_metal`) — nothing to install, Metal ships with macOS

that's it. no cmake. no configure script. no 300-line `requirements.txt`. no docker. no kubernetes. just `make`. the way Ken Thompson intended.

#### in-house SIMD path — `make simd`

`notorch_simd.h` is a drop-in `cblas_sgemm` / `cblas_sgemv` / `cblas_sger` shim under `-DUSE_SIMD` (mutually exclusive with `-DUSE_BLAS`). Pure C + `<immintrin.h>` + `<pthread.h>`, no external math library. Targets x86_64 with AVX2 + FMA.

Design:
- 6×16 register-blocked AVX2+FMA micro-kernel (12 YMM accumulators, 4MB SwiGLU panels fit Skylake's 16-reg file)
- Outer cache-blocked GEMM (Mc=96, Kc=256, Nc=1024) with row + col packing for streaming through the kernel
- Persistent pthread pool (no per-call create/join) — workers sleep on `pthread_cond_t`, master signals work, workers FMA. Single-thread fast path for matmuls under 256K mul-adds where signal latency would dominate.
- AVX2 `_mm_prefetch` ahead of the kernel inner loop, AVX2 vectorized panel packing for `col_stride==1` paths (forward + input-grad)
- Edge tiles (m mod 6 ≠ 0 or n mod 16 ≠ 0) use the same vector kernel with padded A/B panels and a temporary 6×16 C tile; only the valid output rectangle is copied back

Bench at training-relevant shapes on Intel i5-8500T (6c, no AVX-512) vs OpenBLAS 0.3.26, both at 6 threads (`bench/bench_simd` vs `bench/bench_blas`). Absolute GFLOP/s swing ±20% run-to-run on this desktop part, so the **Ratio** (SIMD ÷ OpenBLAS, same run) is the stable signal:

| Shape | OpenBLAS 6T | in-house SIMD 6T | Ratio |
|---|---|---|---|
| Llama dW (E×E, TN, 512 ctx) | 386 GFLOP/s | 269 GFLOP/s | 0.70× |
| Llama dWffn (h×E, TN, 512 ctx) | 268 GFLOP/s | 247 GFLOP/s | 0.92× |
| Llama FFN-down (NN, 512 ctx) | 318 GFLOP/s | 177 GFLOP/s | 0.56× |
| Janus forward QKV (NN, 1024 ctx) | 348 GFLOP/s | 188 GFLOP/s | 0.54× |
| Janus FFN-down (NN, 1024 ctx) | 372 GFLOP/s | 195 GFLOP/s | 0.52× |

Roughly 0.5–0.9× of fully-threaded OpenBLAS — closest on the TN weight-gradient GEMMs (~0.7–0.9×), widest on large NN forward/FFN shapes (~0.5×). The in-house SIMD does not beat a fully-threaded OpenBLAS or MKL: single-thread it is ~0.8× MKL (the kernel is competitive), and the residual multi-thread gap is shared-cache residency — the part a tuned BLAS spends a decade on. Its point is hundreds of GFLOP/s with **zero external math library** — pure C + AVX2 + pthreads, nothing to install. On a box without OpenBLAS or Accelerate, this is the accelerated path.

**Correctness validated** end-to-end under `make simd`: notorch_test 49/49 (incl. all 13 gradient/training checks), test_vision 48/48, test_bitnet_ops 118 assertions, test_sigmoid_scale 4/4. `test_simd_loss.c` produces bit-identical 10.379384 at lm_head shape vs the OpenBLAS path, and a real nanollama 89M training step 1 gives train loss 10.3876 — bit-identical to the OpenBLAS baseline. `test_simd_correctness.c` agrees with the scalar path to <1e-3 on small shapes; on large GEMM shapes a few outputs exceed the strict 1e-3 bound from FMA accumulation order — harmless, since the end-to-end loss is bit-identical.

Override thread count via env: `NT_SIMD_THREADS=N`. Single-thread variant for debugging via `-DNOTORCH_SIMD_DEBUG_SCALAR` (uses `notorch_simd_scalar.h` instead — same API, pure scalar inner loop).

#### CUDA path — `make gpu`

`notorch_cuda.{h,cu}` is the CUDA backend (ported from `ariannamethod.ai/core/`). cuBLAS-backed sgemm wrappers (3 transpose modes), element-wise kernels (add/mul/silu/rmsnorm) with backward, weight cache to keep weights resident on GPU across forward/backward, multi-head attention kernels, cross-entropy kernel. Built via `nvcc -c notorch_cuda.cu -lcublas` and linked against `-lcudart -lcublas`. Activated by `-DUSE_CUDA`. Identical CBLAS-style semantics to the CPU path (call sites in `notorch.c` are unchanged) — only the linkage layer differs.

<a id="readme-running-tests"></a>

### running tests


```bash
make test
```

ten test binaries (run output is the source of truth for counts):

- **`tests/test_notorch.c`** — 47 tests: tensor mechanics, forward ops, tape recording/backward, optimizers, training integration, numerical gradient checks, infrastructure (save/load, LR schedules, NaN guard, gradient accumulation, Hebbian microlearning, profiler)
- **`tests/test_vision.c`** — 48 tests: image loading (JPEG/PNG/BMP), resize / crop / normalize / flip / grayscale, ViT patch extraction, preprocessing pipelines, BPE encode/decode roundtrip
- **`tests/test_bitnet_ops.c`** — 118 gradient assertions: SwiGLU, BitLinear forward + seq, STE backward, SPA smoke, finite-difference gradient checks
- **`tests/test_rrpram_lr.c` / `test_metal_q4k.c` / `test_simd_correctness.c` / `test_simd_loss.c`** — low-rank RRPRAM, Apple-Silicon Q4_K matvec, and AVX2+FMA SIMD parity
- **`tests/test_sigmoid_scale.c`** — 4 tests: `nt_sigmoid` forward/backward, `nt_scale_by_t` forward/backward (scalar × tensor with grad flowing to both)
- **`tests/test_tanh_sgd.c`** — tanh gradients and shape, frozen/unused parameters, optimizer state preservation, external clipping, and 24-step 5→8→1 / 6→4→1 SGD trajectories against a double-precision reference. `make check_tanh_sgd BLAS_FLAGS= BLAS_LIBS=` runs with C and libm.
- **`tests/test_sampling.c`** — owned PCG32 vectors, bounded rejection, stable weighted selection, invalid-input preservation, and isolation from existing streams. `make check_sampling BLAS_FLAGS= BLAS_LIBS=` runs with C and libm.
- **`tests/test_numerical_values.c`** — stateless forward/reverse arithmetic, all 57 finite-difference gradients, independent training trajectories and normal vectors, thread ownership, and legacy-tape isolation. `make check_numerical_values BLAS_FLAGS= BLAS_LIBS=` runs the gate.
- **`tests/test_sentencepiece.c` / `test_sentencepiece_faults.c`** — native Unigram and compiled normalization against SentencePiece 0.2.2, exact output limits, malformed models, immutable concurrent readers, allocation failure and complete result publication. `make check_sentencepiece SPM_MODEL=path/to/haiku_sp.model` includes the original Haiku corpus.
- **`tests/test_sha256.c`** — NIST/RFC SHA-256 vectors, 264 independent binary fixtures, padding boundaries, overlap, and unchanged failed output. `make check_sha256` runs the allocation-free primitive's gate.
- **`tests/test_gguf.c`** — GGUF parser smoke test (F32 / F16 / Q4_0 / Q5_0 / Q8_0 / Q4_K / Q6_K dequant)
- **`tests/test_qmatvec.c`** — packed quantized matvec (`nt_qmatvec`) vs the dequant→cblas oracle across all 7 GGUF dtypes (F32/F16/Q4_0/Q5_0/Q8_0/Q4_K/Q6_K), relative error ~1e-6

every gradient check uses finite differences to verify the analytic backward pass. if a single gradient is wrong, the test catches it. the Method trusts these tests more than it trusts most people.

<a id="readme-api-overview"></a>

### api overview


#### tensor lifecycle
```c
nt_tensor* t = nt_tensor_new(len);           // allocate 1D
nt_tensor* m = nt_tensor_new2d(rows, cols);  // allocate 2D
nt_tensor* s = nt_tensor_new_shape(shape, ndim); // arbitrary shape
nt_tensor* c = nt_tensor_clone(t);           // deep copy
nt_tensor_ref(t);                             // increment refcount
nt_tensor_free(t);                            // decrement (free at 0)
```

#### initialization
```c
nt_tensor_fill(t, 0.0f);                     // constant fill
nt_tensor_rand(t, 0.5f);                     // uniform [-0.5, 0.5]
nt_tensor_xavier(t, fan_in, fan_out);        // Xavier/Glorot
nt_seed(42);                                  // reproducibility
```

#### training
```c
nt_tape_start();                              // begin recording
int w = nt_tape_param(W);                    // register param
nt_tape_no_decay(w);                          // exclude from weight decay
nt_tape_freeze_param(w);                      // (optional) freeze for adapter training
// ... build forward graph ...
nt_tape_backward(loss_idx);                   // backward pass
nt_tape_clip_grads(1.0f);                    // gradient clipping
nt_tape_adam_step(lr);                        // optimize
nt_tape_clear();                              // reset tape
```

#### LR schedules
```c
nt_schedule s = nt_schedule_cosine(0.001f, warmup, total, min_lr);
nt_schedule s = nt_schedule_step(0.1f, warmup, step_size, gamma);
nt_schedule s = nt_schedule_linear(0.001f, warmup, total, min_lr);
float lr = nt_schedule_get_lr(&s);            // auto-advance
```

#### save/load
```c
nt_tensor* params[] = {W1, W2, b1};
nt_save("model.bin", params, 3);              // binary format
int n;
nt_tensor** loaded = nt_load("model.bin", &n); // load back
```

#### SPA helpers (inference-time)
```c
float emb[dim];
nt_spa_embed_sentence(tokens, n, W_embed, V, dim, 0.85f, emb);
float conn = nt_spa_connectedness(emb, dim, history, n_hist);
nt_spa_modulate_logits(logits, V, conn, 0.3f);
```

#### BLAS inference API
```c
nt_blas_mm(C, A, B, m, k, n);            // C = A @ B
nt_blas_mmT(C, A, BT, m, k, n);          // C = A @ B^T
nt_blas_matvec(out, W, x, m, n);         // out = W @ x
nt_qmatvec(out, Wq, dtype, x, m, k);     // out = W @ x — weights stay PACKED, no f32 blow-up
```

<a id="readme-example-training-a-model-in-c"></a>

### example: training a model in C


here's an actual, working transformer-ish training loop. embedding → attention → linear → cross-entropy. in C. without importing 2.7 GB of your dignity:

```c
#include "notorch.h"

int main() {
    nt_seed(42);
    int vocab = 8, dim = 16, T = 4;

    // allocate parameters
    nt_tensor* wte = nt_tensor_new2d(vocab, dim);   // token embeddings
    nt_tensor* wpe = nt_tensor_new2d(T, dim);       // position embeddings
    nt_tensor* Wq  = nt_tensor_new2d(dim, dim);     // query projection
    nt_tensor* Wk  = nt_tensor_new2d(dim, dim);     // key projection
    nt_tensor* Wv  = nt_tensor_new2d(dim, dim);     // value projection
    nt_tensor* Wo  = nt_tensor_new2d(vocab, dim);   // output projection

    // Xavier init everything
    nt_tensor_xavier(wte, vocab, dim);
    nt_tensor_xavier(wpe, T, dim);
    nt_tensor_xavier(Wq, dim, dim);
    nt_tensor_xavier(Wk, dim, dim);
    nt_tensor_xavier(Wv, dim, dim);
    nt_tensor_xavier(Wo, dim, vocab);

    // tokens: [1, 3, 5, 2], targets: [3, 5, 2, 7]
    nt_tensor* tokens  = nt_tensor_new(T);
    nt_tensor* targets = nt_tensor_new(T);
    float tok[] = {1, 3, 5, 2}, tgt[] = {3, 5, 2, 7};
    for (int i = 0; i < T; i++) { tokens->data[i] = tok[i]; targets->data[i] = tgt[i]; }

    // training loop
    nt_schedule sched = nt_schedule_cosine(0.005f, 10, 200, 0.0f);

    for (int step = 0; step < 200; step++) {
        float lr = nt_schedule_get_lr(&sched);
        nt_tape_start();

        int wte_i = nt_tape_param(wte); nt_tape_no_decay(wte_i);
        int wpe_i = nt_tape_param(wpe); nt_tape_no_decay(wpe_i);
        int wq_i  = nt_tape_param(Wq);
        int wk_i  = nt_tape_param(Wk);
        int wv_i  = nt_tape_param(Wv);
        int wo_i  = nt_tape_param(Wo);
        int tok_i = nt_tape_record(tokens, NT_OP_NONE, -1, -1, 0);
        int tgt_i = nt_tape_record(targets, NT_OP_NONE, -1, -1, 0);

        // forward: embed → Q/K/V → attention → output
        int h      = nt_seq_embedding(wte_i, wpe_i, tok_i, T, dim);
        int q      = nt_seq_linear(wq_i, h, T);
        int k      = nt_seq_linear(wk_i, h, T);
        int v      = nt_seq_linear(wv_i, h, T);
        int attn   = nt_causal_attention(q, k, v, T, dim);
        int logits = nt_seq_linear(wo_i, attn, T);
        int loss   = nt_seq_cross_entropy(logits, tgt_i, T, vocab);

        float lv = nt_tape_get()->entries[loss].output->data[0];
        if (step % 50 == 0) printf("step %d: loss=%.4f lr=%.6f\n", step, lv, lr);

        nt_tape_backward(loss);
        nt_tape_clip_grads(1.0f);
        nt_tape_adam_step(lr);
        nt_tape_clear();
    }

    // cleanup
    nt_tensor_free(wte); nt_tensor_free(wpe);
    nt_tensor_free(Wq);  nt_tensor_free(Wk); nt_tensor_free(Wv); nt_tensor_free(Wo);
    nt_tensor_free(tokens); nt_tensor_free(targets);
    return 0;
}
```

compile and run:
```bash
cc -O2 -Wall -std=c11 -o train train.c notorch.c -lm
./train
```

that's it. that's the whole thing. no virtual environment. no requirements.txt. no "just pip install—" no. we're done with that. we've moved on. we've healed.

<a id="readme-platform-support"></a>

### platform support


| platform | backend | command |
|---|---|---|
| macOS | Apple Accelerate (optimized Apple Silicon math) | `make` |
| Linux | OpenBLAS | `make` |
| **Android (Termux, ARM64)** | **OpenBLAS via Termux** | **`pkg install libopenblas binutils && make BLAS=1`** |
| any POSIX | pure C fallback | `make cpu` |
| NVIDIA GPU | CUDA + cuBLAS | `make gpu` |
| Apple Silicon (Metal) | packed-Q4_K/Q6_K GGUF inference — 24B on a 24GB Mac | `make infer_gguf_metal` |

the BLAS backends are optional. without them, everything still works — just uses naive C loops, which are fine for anything under ~50M parameters. for bigger stuff, BLAS gives you 10-50x on matmuls because it's using your CPU's vector instructions instead of pretending it's 1995.

the macOS path uses Apple Accelerate, which gives you optimized Apple Silicon math paths for free. no NVIDIA required. no drivers. no compatibility hell. just `make` and go.

#### Termux Edition (Android, ARM64)

[Termux](https://termux.dev) is a full POSIX environment on Android — APT package manager, native ARM64 toolchain via clang, OpenBLAS, git, make, gdb, the lot — running without root. For pure-C projects this means no porting work and no compromises: the same `make BLAS=1` that compiles notorch on Linux compiles it on a phone.

notorch builds, tests, and trains end-to-end in this environment. Verified workload (Galaxy A56, Android 15, aarch64, 8 GB RAM): **9.5 M LLaMA 3 char-level model, 10 000 steps in 2 h 13 m, peak RSS 130–155 MB, val 1.15, 0 NaN.** No swap. OpenBLAS on aarch64 gives ~8× over the scalar fallback.

`nt_qmatvec` (packed quantized matvec, PR [#9](https://github.com/ariannamethod/notorch/pull/9) → `2755ab2`) is now verified on the same Termux substrate. `tests/test_qmatvec` passes for the full GGUF dtype set — F32, F16, Q4_0, Q5_0, Q8_0, Q4_K, Q6_K — bit-close to the dequant→cblas oracle (rel err ~1e-6 across the seven formats, 2.57 s build) on phone-1 NEON / OpenBLAS 0.3.30. Because the packed primitive keeps weights packed and dequantizes each block inline in registers, the ×6–8 RAM dequant scratch that GGUF inference previously needed above the packed footprint is gone — quantized models that did not fit on top of their packed weights inside the 8 GB envelope now do. Logged in [`termux-edition/README.md`](termux-edition/README.md) (2026-06-06).

A phone with 8 GB of RAM and Termux installed is now a credible host for the 10–100 M parameter regime — small LMs, persona LoRAs, narrow code-completion models, micro-translators — and, with packed GGUF matvec, a credible inference host for quantized models that previously needed a workstation. The substrate is the same as on a workstation; the platform is finally accessible.

- [`termux-edition/`](termux-edition/) — setup walkthrough, training tutorial, hardware envelope, packed-matvec verification log
- Portability patches landed in PR [#5](https://github.com/ariannamethod/notorch/pull/5) (TMPDIR honour + AR override + openblas via pkg-config; merged)

<a id="readme-file-structure"></a>

### file structure


```
notorch/
├── notorch.h              # core API — tensors, autograd, optimizers, BPE, ops
├── notorch.c              # core implementation (~5700 lines)
├── notorch_vision.h       # image loading, transforms, ViT patches (stb_image)
├── stb_image.h            # JPEG/PNG/BMP decoder (public domain)
├── gguf.h                 # GGUF file parser header
├── gguf.c                 # GGUF parser + F32/F16/Q4_0/Q5_0/Q8_0/Q4_K/Q6_K dequant
├── notorch_metal.h        # Apple Metal backend — packed Q4_K matvec, resident weights
├── notorch_metal.mm       # Obj-C++/MSL: Q4_K inline-dequant matvec on the Apple GPU
├── notorch_simd.h         # in-house AVX2+FMA cblas shim (zero-dep x86_64 path)
├── notorch_cuda.h / .cu   # CUDA / cuBLAS backend (USE_CUDA, separate lib)
├── Makefile               # build everything
├── examples/
│   ├── bpe_2048_merges.txt   # reference BPE tokenizer (1792 merges, vocab 2048)
│   ├── infer_gguf_metal.c    # packed Q4_K/Q6_K GGUF inference on Apple Metal — 24B on a 24GB Mac
│   ├── bpe.c / bpe.h         # byte-level BPE read straight from a GGUF (Tekken/GPT-2 style)
│   ├── bench_gguf_metal.sh   # reproducible greedy inference benchmark
│   ├── infer_gemma.c         # Gemma-3 inference via GGUF — GQA, KV cache (f32)
│   ├── infer_janus.c         # Janus RRPRAM inference (3-way gated attention)
│   ├── infer_llama.c         # LLaMA/SmolLM2/Qwen2 inference via GGUF (f32)
│   ├── infer_llama3_bpe.c    # LLaMA 3 BPE chat — MHA, RoPE, SwiGLU, KV cache, FP16
│   ├── train_q.c             # PostGPT-Q 1.65M char-level training from scratch
│   ├── train_yent.c          # Yent 9.8M char-level training with checkpointing
│   ├── train_llama3_char.c   # LLaMA 3 char-level GQA+RoPE (~9.5M)
│   ├── train_llama3_bpe.c    # LLaMA 3 BPE 2048 MHA+RoPE (~15.7M)
│   ├── train_dpo.c           # Direct Preference Optimization (Rafailov 2023)
│   ├── train_grpo.c          # Group Relative Policy Optimization (DeepSeek-R1)
│   └── train_distillation.c  # Knowledge distillation (Hinton 2015, teacher→student KL)
├── tests/
│   ├── test_notorch.c        # 47 tests, numerical gradient checks, integration
│   ├── test_vision.c         # 48 vision + BPE tests
│   ├── test_bitnet_ops.c     # 118 BitNet/SwiGLU/SPA + STE checks
│   ├── test_sigmoid_scale.c  # 4 tests for sigmoid + scale-by-tensor
│   ├── test_gguf.c           # GGUF parser smoke test
│   └── test_qmatvec.c        # packed nt_qmatvec vs dequant→cblas, all 7 dtypes
├── js-edition/            # notorch.js — pure-JS / WebGPU port (loads + runs GGUF)
├── termux-edition/        # Android / Termux recipe over the same C tree (aarch64)
├── LICENSE                # GPL-3.0-or-later
└── README.md              # this. you survived. congratulations.
```

total: **~6400 lines of core C + ~4500 of tests + ~6600 of examples**. framework + vision + GGUF + BPE + five inference engines + eight training scripts + ten test binaries + JS and Termux ports. tested on 26+ real model files across 6 architectures.

#### models trained on notorch

| model | params | type | train loss | what |
|-------|--------|------|-----------|------|
| PostGPT-Q | 1.65M | char | 0.097 | resonant reasoning engine |
| LLaMA 3 char-level (sample) | 9.5M | char (GQA+RoPE+SwiGLU) | 0.026 | reference char-level trainer |
| Yent | 9.8M | char | 1.77 | cynical AI character |
| LLaMA 3 BPE (sample) | 15.7M | BPE 2048 (MHA+RoPE+SwiGLU) | 0.022 | reference BPE trainer |
| nanollama-notorch | 88.6M | BPE 32k (GQA+RoPE+SwiGLU) | 2.68 | Llama-3 nano — 11.5 days on a MacBook Pro 2019 Intel i5 8gb, 0 NaN across 25K steps |

all trained from scratch on 8 GB Mac. no Python. no pip. Chuck optimizer. (the 88.6M run is the ceiling of the "train it on the laptop you own" regime: 22.86M FineWeb-Edu tokens, train 3.16 → CPT 2.68, then SFT'd to a Method voice — `ariannamethod/nanollama-notorch`.)

<a id="readme-performance"></a>

### performance


- **compile time**: <1 second. your coffee won't even cool down.
- **import time**: 0 ms. there's nothing to import. it's C.
- **binary size**: ~100 KB. yes, kilobytes. PyTorch's `libtorch.so` is 1.2 GB. notorch is 0.008% of that.
- **memory overhead**: tensor data + tape entries. no Python object headers. no gradient graph metadata bloat. no "accidental quadratic" from `retain_graph=True`.
- **matmul speed**: competitive with numpy (which itself uses BLAS) when compiled with OpenBLAS or Accelerate. faster on small matrices because no Python dispatch overhead.
- **BitLinear**: on Accelerate, the `cblas_sgemm` path through `nt_bit_seq_linear` runs ~18% faster per training step than the naive per-output loop on 2.7M-param BitNet models.

#### concurrent training on 8 GB Mac

we ran two transformer trainings simultaneously on a 2019 Intel i5 MacBook with 8 GB RAM. not an M1. not Apple Silicon. the pre-AMX, pre-Neural-Engine Intel one. not sequentially. simultaneously. at the same time. on the same machine. while also running a browser and a terminal.

| model | params | RAM usage | status |
|-------|--------|-----------|--------|
| Yent (LLaMA-like, 12L char-level) | 9.8M | ~126 MB | training loss 2.03 → converging |
| a second dual-mode char VLM (6L) | 6.36M | ~96 MB | text loss 0.0002, draw loss 0.50 |

total memory: **~222 MB** for two active transformer trainings with autograd, Chuck optimizer, cosine scheduling, NaN guard, and checkpointing. both models use Apple Accelerate BLAS. both converge. both produce weights.

try this with PyTorch. one `import torch` eats 800 MB of RAM. one training session on a 10M model needs 2-4 GB. two in parallel? on 8 GB? your OS would start killing processes before the first forward pass finishes.

notorch runs both in ~3% of system memory. because C doesn't allocate what it doesn't need.

for inference, this is excellent. for training, it's more than sufficient for models up to ~100M parameters. for anything bigger, you want distributed training and that's a different problem (and a different repo, probably).

<a id="readme-references--how-to-train-and-run-on-notorch"></a>

### references — how to train and run on notorch


start here. these are the canonical builds: Karpathy ports to prove the pipeline, reference models trained from scratch, and the trainers you copy.

**Karpathy ports — the "does it actually work end-to-end" baselines:**

- [**nanoGPT-notorch**](https://github.com/ariannamethod/nanoGPT-notorch) — Karpathy's nanoGPT, ported from PyTorch to notorch.
- [**llama2-notorch**](https://github.com/ariannamethod/llama2-notorch) — Karpathy's llama2.c on notorch: the entire PyTorch training pipeline replaced by notorch (a Python-stdlib `ctypes` loop into `libnotorch`, no pip), inference in pure C `run.c`.

**reference models — trained from scratch on notorch:**

- [**nanollama-notorch**](https://github.com/ariannamethod/nanollama-notorch) — Llama-3 nano, **88.6M**, no PyTorch. 25K steps on a 2019 Intel i5 8GB, train 3.16 → CPT 2.68, 0 NaN — the ceiling of train-it-on-your-own-laptop, then SFT'd to a Method voice. the reference Llama-3 run.
- [**notorch-simple-llm**](https://github.com/ariannamethod/notorch-simple-llm) — minimal-surface-area LLM, notorch + Chuck, zero deps. read this first to see how the API composes.
- [**minimind-v-notorch**](https://github.com/ariannamethod/minimind-v-notorch) — 67M VLM trained from scratch, notorch + Chuck. reference VLM.
- [**notorch-vlm**](https://github.com/ariannamethod/notorch-vlm) — 1.5M VLM on `notorch_vision.h` + stb_image, trained weights included.
- [**notorch-vlm-2m**](https://github.com/ariannamethod/notorch-vlm-2m) — 2M multimodal VLM from scratch, GGUF output.
- [**notorch-diffusion**](https://github.com/ariannamethod/notorch-diffusion) — discrete text diffusion + Hebrew VLM diffusion. reverse-mode autograd works fine when the net is a U-Net, not a transformer.

**BitNet reference (the algorithm, not a notorch build):** [**microgpt-1bit**](https://github.com/ariannamethod/microgpt-1bit) is a pure-Python BitNet b1.58 (ternary) reference — notorch's own `nt_bit_linear` / `nt_bit_seq_linear` were validated against it.

**how to train:** the trainers live in `examples/` — `train_llama3_char.c` / `train_llama3_bpe.c` (Llama-3 from scratch), `train_q.c`, `train_yent.c`, `train_resonance_lora.c` (LoRA SFT), and `train_dpo.c` / `train_grpo.c` / `train_distillation.c` (alignment). copy one, swap the model, point at your dataset. proven at scale: the Resonance-200M LoRA SFT drove loss **3.52 → 0.59** (honest min 0.18) in ~2 h on one A100, 0 NaN across 1500 steps; the 88.6M nanollama ran 25K steps on a 2019 Intel i5 with 0 NaN.

<a id="readme-organisms-that-run-on-notorch"></a>

### organisms that run on notorch


the appendix. these aren't notorch — they're larger Arianna Method engines that use notorch where they need a tensor/autograd backend, and keep their own physics on top.

- [**Arianna**](https://github.com/ariannamethod/arianna.c) — Arianna in C.
- [**WTForacle**](https://github.com/ariannamethod/WTForacle) — SmolLM2-360M Q4_0, a single Go binary that runs on notorch through cgo. first organism on the packed CPU matvec: weights kept packed via `nt_qmatvec`, no f32 blow-up — the obkatka cut RSS 1.6 GB → 588 MB. charismatic, hand-written dataset.
- [**doe**](https://github.com/ariannamethod/doe) — Democracy of Experts (Janus). wraps any GGUF read-only and grows a living Hebbian LoRA **parliament** on top of it (θ = ε + γ + αδ): experts vote per token, are born by mitosis and die by apoptosis. notorch is its Hebbian training substrate — and now its packed inference matvec too: weights stay packed via `nt_qmatvec` (vendored inline, single file), no f32 blow-up — RSS ×2.27 on a 360M personality. our classic.
- [**postgpt**](https://github.com/ariannamethod/postgpt) — the metaweight seed of this whole lineage (SPA and RRPRAM flowed from here). Zero-dependency runtime; its training loop now runs on notorch through a small `ariannamethod/` ctypes shim — the dual-attention (Content QK^T + RRPRAM) graph on the notorch tape, trained with the real Chuck. PyTorch evicted.
- [**q**](https://github.com/ariannamethod/q) — PostGPT-Q resonant reasoning engine: triple attention + DoE parliament, 2M-param C inference.
- [**caveLLMan**](https://github.com/ariannamethod/caveLLMan) — a colony of char-level LMs that talk, reproduce by weight-blending, and die under population pressure. notorch is the per-cave autograd + microtrain backend.
- [**pitomadom.c**](https://github.com/ariannamethod/pitomadom.c) — Hebrew Root Resonance Engine, Janus architecture.
- [**molequla**](https://github.com/ariannamethod/molequla) — a live ecology of GPT organisms with conscience, immune rollback, DNA exchange; trains its low-rank-RRPRAM transformer on the notorch tape.
- [**dario**](https://github.com/ariannamethod/dario) — resonance OS (7 forces, 6 Kuramoto chambers, SARTRE). notorch runs the 176M Janus at its center.
- [**ariannamethod.cli**](https://github.com/ariannamethod/ariannamethod.cli) — the public, distilled edition of the metaharmonix terminal (the full native CLI, which bakes notorch in so the shell ships a tensor library, stays an internal Method tool).
- [**janus**](https://github.com/ariannamethod/janus) — the Janus Architecture itself.
- [**yent.aml**](https://github.com/ariannamethod/yent.aml) — Janus 176M Yent SFT inference written in AML, linking notorch + libaml (not vendored). Two faces: Janus (triple attention) and Janus-R (a 12-step bidirectional associative resonator). notorch is the linked tensor/matvec backend; the language carries the Dario field on top.
- [**resonance.aml**](https://github.com/ariannamethod/resonance.aml) — Resonance 200M, the other face of Yent: dual attention (Content + RRPRAM low-rank), in AML, linking notorch + libaml. notorch's RRPRAM low-rank op (33) was trained at scale on this model — the LoRA SFT that drove loss 3.52 → 0.59.
- [**nanodurov**](https://github.com/ariannamethod/nanodurov) — a 15.7M BPE LLaMA on notorch that also happens to be a Telegram client.
- [**yent.yo**](https://github.com/ariannamethod/yent.yo) — an AI artist that argues back: two from-scratch nanollama Yents + a BK-SDM diffusion model paint an oppositional reaction to your prompt. **The first organism on notorch's image op set** — both the dual-Yent LLMs and the Stable-Diffusion CLIP→UNet→VAE run on notorch (`-tags notorch`), exercising `nt_conv2d`, `nt_group_norm`, `nt_attention` and `nt_upsample_nearest` (added in v4.0.0). The whole pipeline runs end-to-end, bit-identical to the in-repo accel.c kernels.
- [**yent**](https://github.com/ariannamethod/yent) — Yent the digital persona, not a product: a Qwen2.5 inference engine in Go with a C notorch kernel (cgo `nt_qmatvec` packed matvec, no PyTorch). Delta Voice — the generation physics — is driven by AML. The umbrella inference repo for the Method's Yent line.

if you trained something on notorch and it's not here, open a PR.

<a id="readme-js-edition--notorchjs"></a>

### js edition — notorch.js


> *"the logic of memory without the weight of framework"*
> — `js-edition/notorch.js`, line 1

a single-file pure-JavaScript port of notorch for the browser. WebGPU when available, V8-optimised CPU fallback (Math.fround f32 hint) when not. zero npm dependencies. live at `js-edition/notorch.js` (~3900 LOC).

#### what it ships (feature parity with the C lib at small scale)

**inference primitives** — `add / sub / mul / div / neg / scale / transpose / softmax / silu / sigmoid / tanh / relu / gelu / swiglu / swigluFFN / layernorm / rmsnorm / embedding / attention (multi-head causal, fused) / rope / dropout / concat / slice / linear / argmax / sample (temperature + top-k + top-p) / KVCache`.

**weight loaders** — `loadNotorchBin` (NTOR magic, byte-compatible with `notorch.c:3207`), `loadSafetensors` (HF JSON-header format), `saveNotorchBin`.

**tokenizers** — `CharTokenizer` (with `.fit()`), `BPETokenizer` (`fromMerges` + greedy lowest-rank-pair encode).

**training** — full reverse-mode `Tape` with backward implementations for every forward primitive (matched 1:1 to C `notorch.c` switch). engine losses: `nt.crossEntropyLoss`, `nt.seqCrossEntropyLoss`, `nt.mseLoss`. optimizers: `SGD` with momentum and **`Chuck` 1:1 ported** from `nt_tape_chuck_step` — all 4 levels (global loss EMA dampen, per-param dampen, stagnation noise, macro-patience LR scale). plus `clipGradNorm`, cosine + step `Schedule`s.

**engine quality** — WebGPU buffer pool keyed by `(byteSize, usage)` with explicit `cleanup()`, **tiled WGSL matmul kernel (16×16 workgroup-shared tiles)**, async pipeline cache, tape `mark()` / `truncate()` so the forward graph rebuilds without losing optimizer state, CPU matmul switched from naive ijk to 32×32 tile-blocked.

#### the test that proves it works

a tiny GPT (vocab=64, dModel=32, nHeads=2, ctx=16, 1 layer, **20 576 params**) trained for 50 steps on a trivial `"abcabc..."` corpus with Chuck:

```
step  0 | loss 4.0888 | lr 1.00e-4
step 10 | loss 0.7211 | lr 4.85e-3
step 20 | loss 0.0717 | lr 3.77e-3
step 30 | loss 0.0109 | lr 2.12e-3
step 40 | loss 0.0062 | lr 6.73e-4
step 49 | loss 0.0061 | lr 1.06e-4

Loss trajectory: 4.0888 → 0.0061 (99.9% drop) over 50 steps
Sample after training (T=0.5): "bcabcabc"  ← perfect cycle continuation
```

autograd works, Chuck works, sampler works, everything works.

#### caveats

- WebGPU paths are code-correct but were not runtime-verified in node (no headless WebGPU). real validation needs a browser. CPU path passes everywhere `node` runs.
- GQA, BitLinear/BitNet, low-rank RRPRAM, GEGLU, scale-by-t and friends are ported (op parity through op 36 — the full C op set); op 34 RRPRAM-broadcast and op 36 SEQ_GATE landed 2026-07-15, C-parity + finite-diff verified. `loadGGUF` (GGUF v3, F16+F32) and `loadSafetensors` are wired.
- generic transpose backward covers 2D and 3D `(1, 2)` swap (sufficient for attention; not fully general).
- async batching of multiple GPU ops into one submit is partially achieved through the buffer pool, but no explicit op queue. impact only matters once multiple GPU ops chain.

#### use it

```html
<script type="module">
  import { Notorch, Tensor, CharTokenizer, Tape, Chuck } from './js-edition/notorch.js';

  const nt = new Notorch();
  await nt.init();  // tries WebGPU, silently falls back to CPU

  // ... build your tiny transformer, then call nt.crossEntropyLoss(...)
  // or nt.seqCrossEntropyLoss(...) during the training step.
</script>
```

zero build step, zero npm install, zero `node_modules`. paste it into a `<script>` and go.

---

## 2026-10-14 — Chuck living consequences change choices; both outcomes retained

Preregistered living acquisition completes from clean published `52dca982`:
22 CPU processes, **16,640 body updates and 2,560 native policy fits**. SimpleLLM
(450,688) and HeVLM (1,123,456) run 512 steps with seeds 1711/2357, F32, context 64,
body LR .0003 and 2 SIMD threads on AMD EPYC 9V74. Input life, corpora, machine
metadata, compiler, command, all source hashes and raw-result identity are recorded
in `experiments/chuck_loss_architect/living/results.json`.

The four primary living lives change **16 next actions in 32 acquisitions**
while the source world and captured features remain fixed. In Simple 1711 at 129,
measured H/B/P losses 2.63455939/2.63477254/2.63438725 train conditioned targets
0/-1/.80760628. Thirty-two fits change HOLD to PUSH; the actual host executes
PUSH at that same restored world. The first living/frozen differences occur
earlier, at steps 48/82 on Simple and 39/43 on HeVLM, with identical preceding
training paths and current observations. Consequences alter later action within
the same life, without expanding the 163-parameter policy.

Final held-out loss improves over frozen in 3/4 pairs and rotated credit in 4/4.
Against canonical Chuck it improves both HeVLM runs and regresses both Simple
runs. Simple 2357 also regresses against frozen: 2.56772947 versus 2.55345941.
Its dampen floor arrives at 202 versus 284 despite 339 versus 340 BRAKE selections.
The actual increases/decreases and saturated selections stay separate in the
action table; no aggregate count substitutes for the training trajectory.

All 512 frozen source-continuation checks, four 512-step probe-off controls and
two 512-step living save/load repeats are exact. An independent read-only audit
authenticates 296 artifacts and 112 pre/post-acquisition lives, preserving every
non-weight byte. No full-run or smoke artifact integrity failure occurred.
The complete raw archive has 932 verified members, 350 full-run byte anchors and
102 smoke anchors; its SHA-256 is published in `living/archive.json`.
The native defect gate and full CPU suite already passed at the source commit.

This is acquired action selection in the ongoing training world. The measured
H16 continuation still precedes its 32 fits; repeated updated choices may differ
from it. The results retain that boundary, the regression and the full curves.
The experiment makes no GPU claim and introduces no inference-side change.

---

## 2026-10-14 — Chuck acquires measured consequences before its next action

The native `--living` host now executes the registered loop: snapshot current
training world, measure H/B/P followed by the current frozen life through H16,
restore exactly, fit the same 163 weights, then select the actual host action.
The old optimizer arithmetic, legacy policy, intervention API, trajectory modes
and saved-life format are unchanged. Raw and deliberately rotated credit have
separate identities; held-out measurements never supply fitting targets.

The 792-parameter native fixture changes BRAKE to PUSH through acquisition at
identical captured features, then executes that PUSH. Probe-on/off matches 80
host transitions and final body/moment/control/policy bytes; save/load matches
the full acquired continuation. Six saved-life checks preserve every non-weight
field, and four independent native 32-fit replays reproduce acquired lives.
A compiled wrong-credit defect executes successfully and is then rejected by
the measured action-to-outcome gate. Duplicate continuation evidence also fails.
The bounded fixture totals 837 body updates and 352 fits, including its negative
control and independent replays; compact proof is `living/verification.json`.

Both real bodies pass the separate seed 42 smoke: 576 body updates, 192 fits,
probe-off and in-process policy resumption exact, no artifact integrity failures.
Scores change while the first PUSH remains unchanged. Existing lived/trajectory
compatibility gates, the complete `make -j2 test BLAS_FLAGS= BLAS_LIBS=` CPU suite,
and the normal host build pass. Existing core compiler warnings remain.
The runner records source/config/data/life hashes and refuses to write a failure
receipt into an output directory it did not create. No fresh-seed results have
been generated at this implementation checkpoint.

---

## 2026-10-14 — Chuck living acquisition protocol, before execution

PR164 is merged. Its refits learned a forced first action followed by fifteen
decisions of the previous student; deployment then gave every decision to the
refit. The next fixed experiment measures consequences under the current life
at eight points in its actual 512-step training trajectory, restores the entire
source world, and fits only the same 163 policy weights before acting again.

`experiments/chuck_loss_architect/living/protocol.json` fixes two bodies, fresh
seeds 1711/2357, 32 conditioned fits per acquisition, and four arms: canonical,
frozen, living measured credit, and deliberately rotated action credit.
Probe-on/off and in-process Architect save/load controls bring the complete
budget to **16,640 body updates and 2,560 policy fits**. CPU F32 only. BRAKE
selections and actual dampen decreases are separate measurements. No claim
of improvement precedes execution; frozen-before-fit continuation remains a
stated limitation. The previous lives and corpora were recovered from their
archived bytes with matching SHA-256 identities, without numerical replay.

---

## 2026-10-14 — SPA history causally switches frozen acquired actions

Fresh main `ca3e17a` supplies the code. A prewritten, SHA-pinned protocol changes
only the ten captured history features 19–28 while fixing perception 0–18,
recipient metadata, masks, policy weights and agent RNG/state. Each of 96
retained sources receives original history, empty history and all twelve
training donors with matching target/count, under initial and acquired weights.
The complete 2,688-record native trace retains source and donor witnesses.

Workspace maintenance removed the old local life files. Exact replay recovers
the acquired policy: all 24,576 native update receipts, before/after hashes and
the canonical life SHA match the original; 192 baseline readouts match before
any intervention. Recovery updates are counted explicitly. There are zero new
training experiments or body-generation runs; policy updates during probes=0.

On the exposed evaluation field, donor-history changes produce 37 action
changes across 17/48 source states (576 donor cells): KEEP/LEFT/RIGHT=539/11/26.
Previous-LEFT donor histories account for 29 changes in 60 cells; other donors
account for 8 in 516. These are whole-block interventions. Initial weights retain
KEEP in all 1,344 probes. Empty history changes 4 training choices and 0 evaluation
choices. No counterfactual host rewards are assigned; the measured consequence
here is the typed action and native score response to captured history.

Native preflight passes 10 checks and catches 15 deliberate defects. An independent
scalar float32 policy read reconstructs all 2,688 records (maximum score error
3.576278687e-7, fixed tolerance 3e-6), matches all aggregates and catches 4 record
corruptions. Exact commands, raw compressed trace, acquisition identity and
next rollout question: `experiments/spa_agent/history_probe/`.

---

## 2026-10-14 — Preserve PEN7 allocation failure status

PR170 review found that a failed family-body allocation or Q8 expansion lost
its cause at the pointer-only loader boundary and became `NT_PEN7_E_FORMAT`.
A private checked load now carries `NT_E_MEMORY` through the existing cleanup
path to `NT_PEN7_E_MEMORY`. Schema rejection remains a format error. The public
header and old family entry remain compatible; failure publishes no handle or
dimensions and the public loader stays quiet, with no global error state.

The new deterministic gate compiles the actual owner, family and GGUF sources
with allocator interception confined to test objects. It first executes a
complete small body, then fails every allocation individually: **264 F32 and
283 Q8 sites**. The Q8 fixture includes all projections, token embeddings and
learned positions. Before the fix, **one F32 and twenty Q8** refusals reported
format error; after it, all **547** report memory failure. Every refusal leaves
the output sentinel unchanged, writes no stdout/stderr, releases every tracked
owned block and preserves its allocation guard. A successful load follows each
sweep. The gate is included in `make check_pen7` and `make test`.

GCC 13.3.0 / Linux x86-64 scalar build: **34 allocation checks**, **79 PEN7
fixture checks** and **121 existing family checks** pass. Static, harness and
shared libraries rebuild. The allocation gate also passes ASan/UBSan with
`ASAN_OPTIONS=detect_leaks=0`; its explicit ownership ledger checks cleanup at
every refusal. Commands and boundaries are in
[immutable PEN7 inference](docs/PEN7_INFERENCE.md).

The same review's integer-width finding in `tests/test_pen7.c` is corrected by
widening both tensor-count factors to `uint64_t` before multiplication.

---

## 2026-10-14 — Immutable PEN7 owners and whole-parameter mixtures

`pen7.h` now brings frozen PEN7 bodies into `libnotorch.a`: quiet snapshot
loading, complete loaded-file SHA-256, authenticated canonical tokenizer
identity, atomic retained ownership and bounded private sequence workspaces.
One regular-file snapshot supplies both the weights and tokenizer; later path
replacement, in-place writes or deletion leave the loaded body intact. The
strict reader refuses malformed counts, dimensions, tensor ranges, duplicate
metadata, inconsistent token surfaces/merges and nonfinite weights. A FIFO is
refused without blocking. BPE returns all IDs or an explicit refusal.

The existing family arithmetic now serves both the harness and the owner API.
It returns last-token logits and the normalized contextual representation
feeding the output head. A mixed forward combines every parameter as
`alpha*A + (1-alpha)*B`, including positions, norms and resonance gates; one
reusable matrix buffer avoids a permanent third body. Endpoints reproduce their
sources exactly. Calls start at position zero, own their sequence scratch and
publish both outputs atomically. A finite-weight red fixture exposed RMS sum
of squares overflowing to infinity and producing a successful finite zero
result; checked accumulation now refuses that path before publication.

GCC 13.3.0 / Linux x86-64 scalar gates: **79 fixture checks**, **121 existing
family checks**, and **130 checks with both published Q8 files**. The latter
compares 16,384 logits and 3,584 representation values exactly at 1/9/33/256
tokens, then checks both endpoints and a genuine interior parameter mixture.
At alpha .37 on the fixed twelve-token sentence, maximum absolute differences
from source A are 7.30835009 for logits and 7.66948795 for representation.
The source readouts remain byte-identical after mixing. Four concurrent owners,
source overwrite/unlink, immutable identities and rejected-call outputs are
covered. Six compiled defects are detected, including omitted norm/position
mixing, half-file identity and the reproduced RMS overflow.

The full scalar `make -j2 test BLAS_FLAGS= BLAS_LIBS= X86_SIMD=0 ARM_SIMD=0`
suite passes. Installed static and shared-library consumers both execute real
bodies. ASan/UBSan pass the 79-check fixture gate with leak scanning disabled;
an explicit LeakSanitizer attempt is blocked by its runner ptrace restriction.
A 32-token workspace requests 5,187,424 bytes, a 256-token workspace 15,738,720
bytes; shared attention scores additionally use at most four bytes per active
token. The model snapshot and Q8-to-F32 body are shared by retained references.
API, full identities, memory accounting and commands:
[immutable PEN7 inference](docs/PEN7_INFERENCE.md).

---

## 2026-10-14 — Preserve complete CLI tokens and validate PEN7 KV heads

PR168 review identified two boundary losses: the CLI still decoded into 256
bytes after PEN7 gained complete token surfaces, and the family accepted files
whose declared KV-head count disagreed with its full multi-head arithmetic.
The emitter now obtains a sufficient capacity from the tokenizer, allocates
only when its stack buffer is too small, and writes the returned byte count.
Long UTF-8 surfaces and embedded byte zero survive the actual stdout path.
PEN7 requires an explicit KV-head count equal to its attention-head count;
rejected files leave caller dimensions untouched. Converter and asset bytes
are unchanged.

The bounded scalar gates pass: PEN7 family **121 checks**, actual CLI emitter
**57 checks** with all ten recorded surfaces longer than 255 bytes (maximum
394 at ID 1750), and shared SmolLM tokenizer **92 checks**. The emitter's
external-file-free fixture contributes 25 checks and includes a 900-byte UTF-8
token. `tests/test_penelope_review.py` catches both deliberate regressions:
restored fixed-capacity output and removed KV-head validation. Reproduction
commands are in [PEN7_GGUF.md](docs/PEN7_GGUF.md). Numerical forwards and
converter pins are unchanged; no additional full-body parity run was needed.

---

## 2026-10-14 — PEN7 Q8 bodies and owned parliament arithmetic

Penelope and NanoJanus now enter the harness through their own `penelope`
family. The converter preserves the PEN7 tokenizer, learned positions,
split-half RoPE, resonance branch and scalar attention/resonance gates. Its
default is a lossless F32 GGUF; `--q8_0` uses NoTorch's native row quantizer for
66 matrices and retains 26 auxiliary tensors in F32. Each measured Q8 body is
21,308,576 bytes. The family expands quantized tensors into immutable owned F32
storage on load. This saves storage and transfer bytes; it does not claim the
RAM footprint of packed execution. Model files stay outside this repository.

The independent converter audit recovers every original F32 parameter and all
609,280 Q8 blocks per source body, preserves existing destination files, and
rejects malformed/nonfinite inputs. Five deliberate format defects make the
gate fail. The native forward oracle checks full and chunked contexts of
1, 9, 33 and 256 tokens. On the two Q8 bodies expanded to the same F32 values,
all 32,768 compared logits agree exactly. Against original F32 weights, eight
last-token argmax checks and both 16-token greedy continuations agree; maximum
absolute logit errors are 0.224016 and 0.197905. These are measured fixtures,
not a claim that quantization preserves every continuation. Source pins,
hashes, tensor layout and reproduction commands are in
[PEN7_GGUF.md](docs/PEN7_GGUF.md).

Three caller-owned value operations support Haiku's private glyph parliament:
election, weighted low-rank injection and bounded Oja updates. They carry no
hidden RNG, owner, cursor or autodiff state, validate outputs before publishing,
and leave the frozen model untouched. The 221-check gate includes malformed
shapes, aliasing, late overflow, eight concurrent owners and deliberate wrong
injection/Oja controls. Lifecycle and immune policy remain in AML.

Verified on Linux x86-64 with GCC 13.3.0: converter F32/Q8 audits, native
reference forwards, narrow family and parliament gates, and the full scalar
`make test BLAS_FLAGS= BLAS_LIBS= X86_SIMD=0 ARM_SIMD=0` suite. Sanitizer gates
use ASan/UBSan with leak scanning disabled because this runner denies the
required `/proc` access. No Apple Metal execution or throughput claim is made.

---

## 2026-10-09 — SPA transfer diagnosis isolates a history-shift question

The read-only follow-up to conditioned SPA authenticates the original receipt
and raw archive, checks both copies of 384 native readouts and joins every
source/mask/action. All 72 available evaluation interventions score below KEEP:
maximum margin −0.177349791, minimum −1.934276104. Eleven of 14 positive-mean
training alternatives also remain below KEEP. The native selection path
matches the recorded scores; the new-state KEEP choices have no zero-margin tie.

All three acquired training interventions share previous-LEFT feature26=1.
That history occurs 5/48 times in training and 0/48 in evaluation; any LEFT
history occurs 25/48 versus 0/48. Four of the seven missed positive evaluation
states remain within every training coordinate range. This identifies a
specific history-input association for the next fixed-policy intervention.
The report retains paired-draw variability, per-action residuals and target3's
cost-only outcomes; the original experiment and numerical rules are unchanged.

`python3 tests/test_spa_transfer_diagnosis.py` passes the 384-readout joins,
twelve deliberate corruption gates and the positive-but-unavailable LEFT fixture.
`python3 experiments/spa_agent/transfer/analyze.py --output experiments/spa_agent/transfer/diagnosis.json`
reproduces the report byte for byte. Zero new policy fits or body-generation
runs. Evidence and the next causal question: `experiments/spa_agent/transfer/`.

---

## 2026-10-08 — SPA target conditioning changes retained choices, not transfer

Main `420fa54` supplies the measured baseline. `nt_spa_agent_fit_conditioned`
and `SPA.Agent.fit_conditioned` add optional per-state conditioning to repeated
consequence replay. The same clipped native mean rewards produce KEEP-relative
float targets; one positive scale, bounded below by the caller's floor,
conditions the existing simultaneous Huber update. The receipt retains raw
rewards, conditioned targets and the double scale. The policy remains 267
parameters; temporal state, RNG, ordinary SPA and canonical v1 lives retain
their existing contracts. Unconditioned APIs retain their exact arithmetic.

The frozen experiment reuses the 48 training states from seeds 42/73, fits
three arms for 24,576 updates each, and reproduces all four lives and complete
73,728-update journals in two independent fitting copies. The raw mean8 life
matches its parent checkpoint exactly. All eight lives seal before the new
509/601 cohort: 48 states, eight continuations per action and 2,880 H0/H1/H4
measurements. Perception, capacity, reward, rate, order and budget stay fixed.
Conditioning changes gradient amplitude and relative state weighting together.

On retained training states, acquired conditioned weights alone change three
KEEP decisions to measured-best interventions: KEEP/LEFT/RIGHT = 45/1/2,
mean original H4 advantage **+0.000328626**. On new states, the same policy
chooses KEEP **48/48**, matching initial and raw mean8. Advantage is **zero**;
seven measured beneficial alternatives remain missed. Shuffled conditioning
chooses RIGHT four times, one beneficial and three harmful, with mean advantage
**−0.000838234**. The registered hypothesis of improved new-state utility
**fails**. Raw axes, cost, regret, all source/action joins and per-seed/target
results remain in the receipts. No measurement or hyperparameter was adjusted
after this result.

An ordinary ON601 trace ended at 120,594 bytes inside JSONL line 74 although
its process exited zero. The failure gate stopped before K8 generation. All
eight trained lives, both journals, original scenarios and five host lives
were intact. One separately recorded frozen ON601 replay reproduced the full
216,380-byte OFF trace, the entire original scenario and all five host lives;
the damaged bytes are its exact prefix. Only that trace was replaced after
preserving the failure. No policy was refitted and no new seed was introduced.
The original complete ON hash is unavailable; recovery does not invent it.
An independent recovery audit authenticates the original pins and replay.

The first result audit refused a reference-schema mismatch in its own checker:
the helper records three-slot SHA lists, while the audit expected dictionaries.
A separate, authenticated wrapper corrects that expectation in memory and
retains the original failed checker/receipt. Swapped hashes and populated
invalid slots still fail. Final independent audit verifies 147,456 fit receipts,
384 decoded policy readouts, 40,992 raw axis values and 5,760 rewards. All
114 artifacts and 81 archive members pass; the 17,542,082-byte raw archive
reassembles exactly from three lossless Git parts.

`make check_spa_conditioned BLAS_FLAGS= BLAS_LIBS=` passes **5,928 checks**,
including 1,602 finite differences over all parameters. The compiled scale,
credit-sign and pre-average-normalization defects are caught. ASan/UBSan pass
with `detect_leaks=0`. Python passes **12 groups**, **261 ABI coordinates**
across 15 types, and all 59 original C/Python oracle records. The synthetic
helper checks 288 fits and exact receipt replays plus 192 pure readouts.
The independent pre-fit audit catches 15 defects; runner IO preflight catches
16. Full `make -j2 test BLAS_FLAGS= BLAS_LIBS=` passes all **41 CPU recipes**;
the shared build and Python gate also pass. Ordinary sensory parity retains
**1,024 steps / 114,688 identical bytes** against main.

Final integration includes main `9f146ed`, preserving the incoming Chuck,
SentencePiece and SHA256 work and both sides of the Makefile/log additions.
After workspace maintenance removed the worktree, all 49 staged deliverables
were recovered from Git; all 45 measured source identities remain unchanged.
The native 5,928 checks, shared build and 12 Python groups pass again on the
integrated tree. No numerical experiment was repeated. Exact commands and
outputs are in `experiments/spa_agent/conditioned/finalization.json`; its
44-recipe aggregate listing is an inventory, not another full-suite execution.

See [the experiment and complete evidence](experiments/spa_agent/conditioned/README.md)
for the unchanged reward, failure receipts, recovery, source identities and
exact commands. The README describes the mechanism; host usage and Python
examples include the explicit conditioning floor. Chuck sources are untouched.
## 2026-10-08 — the loaded words keep their identity

Fresh main `0b0444a` supplies the baseline. `nt_spm_identity` gives each loaded
tokenizer an immutable lowercase SHA-256 identity of the exact owned ModelProto
bytes consumed by its parser. Hashing uses that buffer before publication;
replacing or removing the file cannot change the loaded identity. The new
allocation-free `nt_sha256` primitive lives in the static/shared libraries and
has a checked public header. No runtime dependency is added.

PR #163's recentering review was reproduced against the pinned SentencePiece
0.2.2 wheel and release source. For its two-piece model and 58,507 `a` bytes,
NoTorch and the oracle agree on every one of 29,254 IDs: the singleton is at
zero-based index **27,790**. Removing recentering in an isolated mutation moves
it to **17,493**, the review's proposed answer. Release 0.2.2 contains the same
recentering; 0.2.1's source lacks it. The declared 0.2.2 arithmetic remains intact.
A compact three-run oracle now checks the complete path, spans, and surfaces.
Model scores, source pins, and complete-vector hash are recorded in
[native SentencePiece](docs/SENTENCEPIECE.md).

`make check_sentencepiece SPM_MODEL=../harmonix/haiku/models/haiku_sp.model`
passes **168,116 checks** on Linux x86_64 / GCC 13.3, including 142 regular
source-oracle cases, the complete long path, identity after borrowed-buffer
overwrite and file replacement/removal, and the existing ownership/concurrency
gates. The separate allocation gate passes **462 checks**. Six isolated
mutations fail, including removing recentering and omitting one model byte from
the identity. `make check_sha256` passes **545 checks**: NIST/RFC vectors,
264 independent `hashlib` cases, padding/unaligned/overlap boundaries, and
unchanged failed outputs. All three gates pass ASan/UBSan with
`ASAN_OPTIONS=detect_leaks=0`. Reference regeneration is byte-identical.
Scalar static/shared builds pass, the exported shared-library identity/hash
match `hashlib`, and the rebuilt core gate passes **51/51** tests.
## 2026-10-08 — Chuck acquires student worlds; full trajectories remain mixed

Clean source `ac5d651d41efa68e79b729a4e3b05058e0161d47` completes the fixed
student-trajectory protocol once: 64 acquisition worlds, 32 new worlds,
26,624 body updates, 32,768 policy fits and 576 readouts. SimpleLLM has 450,688
parameters; HeVLM has 1,123,456. Both 163-parameter refits start from the same
sealed student, receive equal fitting budgets and use the same student
continuation. Only the source of acquired worlds differs. Both lives are
sealed before seeds 1013/1217. F32 / context 64 / two SIMD threads / LR .0003 /
clip 1 run on AMD EPYC 9V74, Linux x86_64, GCC 13.3, with an eight-CPU quota
and 8 GiB memory limit. Corpora and every source file are pinned in the receipt.

On the new common SimpleLLM states, initial student / parent-source refit /
student-source refit choose an optimal H16 action at 13/7/10 of sixteen states;
mean regrets are .000327423/.000294730/.000216872. On HeVLM they score 5/12/12,
with mean regrets .001149826/.000038907/.000038907. Both refits lower mean
regret. The two HeVLM refits make identical choices on all sixteen common states.

The complete 512-step deployments answer a different question. Parent-source
refitting improves the initial student on all four body/seed pairs. Student-source
refitting improves both HeVLM runs, by .00447917/.00635028 final held-out loss,
and regresses both SimpleLLM runs, by .02150846/.00226426. Against the matched
parent-source refit it wins only HeVLM/1013. Canonical Chuck finishes below all
three learned lives in every pair. Preserve all six arms, five-point curves,
paired differences and early/complete action histories.

Both refits first replace BRAKE with PUSH at SimpleLLM updates 37/29 and HeVLM
updates 3/3. All eight first changes have identical input features, observations,
pre-action Chuck state and loss. The student-source refit later reaches the
SimpleLLM dampening floor earlier (194/198 versus the initial student's 260/236),
while delaying HeVLM's floor (163/162 versus 55/56). Acquired choices change
the subsequent world; the earlier action-count window alone misses the later
SimpleLLM regression. This is one acquisition round, with no refitting on the
new deployment outcomes.

All 1,536 source-branch transitions, 3,072 paired probe-off/on host steps,
four source/deployment prefixes and four saved-life continuations match exactly.
Terminal verification authenticates 1,081 original identities. The full run has
zero integrity failures and zero restorations. Independent interpretation passes
135,630 checks on 322 selected originals, rejoining actual H16 consequences to
all 32,768 fits and reconstructing the complete comparisons. Raw results SHA-256:
`99b7f72453ecc36e420e1aa7a13048c1889d7ec6fa717b12b889e09682751416`.

Integrate main `0b0444a` and preserve all eighteen measured source hashes and
eleven incoming non-shared files. The first combined static/shared build fails:
five archive consumers use `-lnotorch`, which selects a coexisting `.so`, and
`test_residual` cannot load it. Name the declared archives explicitly and rebuild
on Makefile changes. All 49 default CPU recipe commands then pass; static/shared
libraries build, and all five consumers lack a dynamic `libnotorch.so` dependency.
The benchmark is built, not timed. Keep the failed build receipt.

Both smoke attempts and original damage receipts are retained separately. The
first full-run packaging attempt exhausts disk space through redundant archive
copies; record that packaging failure and repeat packaging in scratch outside
the synchronized checkout. No numerical work is repeated. Compact results,
four tables, the independent audit and integration proof are under
`experiments/chuck_loss_architect/trajectories/`; the complete raw record retains
originals and their immutable mirrors. GPU remains unmeasured after the recorded
RunPod HTTP403; no paid pod is created.

## 2026-10-08 — Haiku keeps the shape of its words

Fresh main `420fa54` supplies the baseline. `sentencepiece.c/.h` add canonical
deterministic Unigram inference to the static/shared NoTorch libraries. The
original Haiku ModelProto supplies 650 pieces and its complete embedded
`nfkc_cf` map. Bounded protobuf/Darts parsing, immutable owned models, per-call
scratch, float32 Viterbi ties, user-defined symbols, and fused unknown surface
spans preserve the Python tokenizer's inputs to Haiku's trigram cloud. The AML
bridge retains the model and keeps lowercase/marker stripping in the organism.

`make check_sentencepiece SPM_MODEL=../harmonix/haiku/models/haiku_sp.model`
passes **21,689 checks** on Linux x86_64 / GCC 13.3: **106** embedded oracle
cases, **36** original-model cases, all sixteen whitespace/suffix settings,
long-score recentering, **8,000** concurrent calls, missing files, malformed
UTF-8, and **2,048** deterministic corruptions. The separate allocation gate
passes **462 checks** across all five loader and three encoder allocation sites.
Both gates pass ASan/UBSan with `detect_leaks=0`, matching the host's existing
LeakSanitizer process-inspection limitation. Four isolated mutations fail:
changed tie order, skipped normalization, split unknown runs, and failed-result
publication. Static/shared builds and the existing **51/51** scalar core tests
pass. The original model and oracle version are pinned in
[native SentencePiece](docs/SENTENCEPIECE.md).

Independent review found a real cap defect: a one-MiB input with a trailing
literal `▁` fits after normalization, but a dummy prefix briefly makes it larger.
The first implementation capped that temporary size. Normalization now measures
the retained final bytes before allocating, and the writing pass discards the
same trailing run. The exact counterexample remains in the native gate. Review
also made the supported minimum of one NORMAL piece explicit. A first gate run
caught an overlong C hexadecimal escape in the malformed-UTF-8 test expectation;
splitting the adjacent literal restored the intended reference bytes.

## 2026-10-08 — Chuck separates the visited world from its continuation

Add the experimental `--trajectory` C host: the source life creates training
states; a separately named student's 163 weights supply their measured future
actions. Grafting preserves every non-weight field and all captured features.
Source and branch identities stay separate. Exact equal weights produce one
table with an explicit alias. Eight early, nonoverlapping checkpoints retain
all source-policy continuation checks. Core Chuck arithmetic and public APIs
remain byte-identical to main `420fa54`.

The native fixture passes 288 branch updates and 64 actual source transitions;
168 old `--lived` events and eleven artifacts match a rebuilt prechange host
exactly. A deliberately wrong continuation is refused. Three actual receipt
mutations are caught. Nine Python gates cover action credit, joins, source
prefixes, immutable anchors and byte-exact restoration. The intervention API
passes 292 checks; all 47 CPU recipe commands pass after a forced rebuild.

The first development smoke stops on three later-truncated traces that had
already been parsed successfully. Preserve that failed attempt unchanged.
The runner now binds parsing, first SHA-256 and an atomic gzip mirror to the
same bytes, authenticates inputs before native consumption, and retains every
fault. A file may be restored once, only from bytes matching its original
anchor; missing/wrong mirrors or repeated damage stop the run. Recovery never
repeats body updates, fitting or outcome computation. This durability amendment
precedes all full acquisition and new evaluation; the numerical recipe remains
fixed. The revised protocol SHA-256 is
`86673afd0abc04b5f389aeb4400765287fbc9a0951963639d961fc70a9c6c121`.

The second seed-42 smoke completes 1,420 body updates, sixteen fits and 72
readouts on SimpleLLM/HeVLM, with 102 source transitions and both save/load
continuations exact. It authenticates 359 original artifact identities. Two
later-truncated deployment traces are restored byte-exactly from their sealed
copies; damaged bytes and both restoration receipts remain. First-attempt
fixture/schema failures and an incomplete initial CPU log also remain in the
raw record. No full-run evaluation has started at this commit.

Compact gates are under `experiments/chuck_loss_architect/trajectories/`.
A read-only RunPod retry at 2026-10-07 23:48:26 UTC again returns HTTP403,
Ray `a470cc0458ed8114-ORD`; no key is used and no pod is created.

## 2026-10-07 — preregister Chuck experience from student-reached worlds

Merged lived-state credit on fresh main `420fa54` supplies the next question:
the policy-taught student brakes earlier and regresses on all four complete
body/seed deployments. Fix one acquisition round with two copies of that sealed
student, equal 32-state / 16,384-fit budgets, and the same student continuation.
Only their experience source differs: parent-reached or student-reached worlds.

Early nonoverlapping checkpoints 1/17/33/49/65/97/129/193 retain all sixteen-step
source-continuation checks. Preserve both bodies, development seeds 42/73,
the 163-parameter policy and conditioned objective. Seal refits before new
1013/1217 outcomes; retain common-state readouts, six full deployment arms and
four save/load repeats. The fixed plan has 26,624 body updates, 32,768 fits and
576 readouts. No acquisition or new evaluation has run at this commit.

The prior complete archive is restored byte-exactly from its three saved parts;
its numerical archive and raw result match their published SHA-256 identities.
See `experiments/chuck_loss_architect/trajectories/protocol.json` for the frozen
source, continuation, objective, failure and identity contracts.

## 2026-10-07 — each learner carries its own weights

Fresh main `beccbdb` supplies the baseline. Seven allocation-free CPU value
APIs give AML canonical linear/tanh forward and reverse arithmetic, mean squared
error with gradient, functional SGD, and owned standard normals. The caller
owns all arrays and publishes successful outputs. Arithmetic failure can leave
unpublished output partially written; inputs stay unchanged. No operation
reads or changes the global tape, optimizer state, or legacy random stream.

Normals consume exactly two owned PCG32 words per value through a specified
Box–Muller transform, with no spare cache and state publication after complete
success. Dimension products use a division cap before multiplication. Review
caught the first implementation's 32-bit `65,536 × 65,536` wraparound; direct
linear/VJP regressions retain that case. Native 32-bit execution could not run
on this host because its 32-bit libc headers are absent.

`make check_numerical_values BLAS_FLAGS= BLAS_LIBS= X86_SIMD=0 ARM_SIMD=0`
passes **7,140 checks** on Linux x86_64 / GCC 13.3: all **57** finite-difference
gradients, **32** independent Python training steps, **256** normal/state
reference vectors, fixed **65,536**-sample moments, and eight parallel learners
matching serial results while a live legacy tape remains byte-unchanged.
Reference-header regeneration is byte-identical. Three isolated mutations fail:
lost linear bias, reversed tanh derivative sign, and premature RNG advancement.

ASan/UBSan pass the same gate with `detect_leaks=0`; this environment blocks
LeakSanitizer's `/proc` task inspection. Existing tanh/SGD **5,122** checks,
sampling **7,215** checks, and all **51** core tests pass against rebuilt scalar
sources. The rebuilt archive supplies AML's complete optional bridge.
See [numerical values](docs/NUMERICAL_VALUES.md) for layouts, ownership,
arithmetic, reference reproduction, and the mutation command.

## 2026-10-07 — Haiku owns its next draw

Fresh main `ce7dfa0` supplies the baseline. Six allocation-free APIs add
caller-owned PCG32 state, uniform float32 draws, unbiased bounded indices,
stable positive-temperature categorical sampling, and explicit-draw replay.
The fixed stream is 54; its state is one `uint64_t`. Tensor initialization,
Chuck, and libc keep their existing streams. Invalid checked calls preserve
state and output, and weights remain borrowed and unchanged. Haiku's AML
binding calls this canonical implementation.

`make check_sampling BLAS_FLAGS= BLAS_LIBS=` passes **7,215 checks** on Linux
x86_64 / GCC 13.3. The published PCG vector and **384 independent Python integer
/ 80-digit Decimal reference steps** cover mixed operations and complete state.
The C gate needs no Python. It includes rejected raw words, singleton draws,
exact cumulative ties, zero-weight holes, extreme float32 weights/temperatures,
invalid-input preservation, copied continuations, and legacy-stream isolation.

ASan/UBSan pass the same 7,215 checks with `ASAN_OPTIONS=detect_leaks=0`.
Three isolated mutations fail the gate: bypassing bounded rejection, replacing
strict `<` with `<=` at a cumulative boundary, and publishing state before
categorical validation. An initially mistyped raw state in the max-output
test failed its expected word and was corrected to `0x07fffe0000000000`.
PCG's adapted portions retain their Apache 2.0 attribution and full license.
See [sampling](docs/SAMPLING.md) for the API and reproducible reference generator.
The rebuilt scalar archive links into AML's optional runner; existing NoTorch
core tests pass **51/51** after `make cpu X86_SIMD=0 ARM_SIMD=0`.

## 2026-10-07 — Lived Chuck and repeated-consequence SPA share the verified build

Fresh main `bbc885d` arrived during publication. Integrated its SPA repeated
comparisons and Python binding with the lived-state Chuck branch. Both README
sections and complete log histories remain; Makefile prerequisites, aggregate
recipes and cleanup lists contain both agents' targets. All seventeen measured
Chuck sources remain identical to `6029e13`; all forty-nine incoming non-shared
files remain identical to `bbc885d`. The fixed experience and its sealed lives
retain their original source and archive identities.

Forced shared/static, five-host and aggregate-prerequisite rebuilds pass all
44 combined CPU recipe commands. Python SPA passes ten tests; narrow gates
include 3,457 SPA repeated checks and 292 Chuck intervention checks. All 138
captured sources stay unchanged and all 46 logs authenticate. This integration
passes on its first attempt, with no body training or experiment repetition.

The pre-publication byte gate catches text-mode export normalizing the two
CSV files from CRLF to LF. Preserving their raw UTF-8 bytes restores exact
remote/index tree equality before any branch update; values stay unchanged.
The mismatched and corrected tree identities remain in the merge receipt.

`experiments/chuck_loss_architect/lived/merge_verification.json` records the
combined build separately from the frozen numerical archive. Its original
raw receipt SHA-256 is
`cb54761def7031bd22bfd06a4c13383f5bcf7493143ca92a483e589bc20f73e7`.

## 2026-10-07 — Chuck learns from visited worlds and their actual continuations

Clean source `6029e1378986aa91518cc90ef82032a36a5cc6dd` executes the preregistered
`ab438c3` protocol on SimpleLLM (450,688 parameters) and HeVLM (1,123,456).
The sealed parent reaches thirty-two development worlds at seeds 42/73. Each
world supplies HOLD/BRAKE/PUSH followed by fifteen HOLD updates or fifteen
parent selections, with actual native history throughout. Two independent
163-parameter students receive the same source features and fitting schedule:
16,384 conditioned fits each. Both lives are sealed before seeds 701/907.
No target, recipe, capacity or fitting change follows the new outcomes.

The run completes 28,672 body updates, 32,768 policy fits and 768 common-state
readouts. Changing continuation changes the measured-best action sets at
11/32 new worlds: six SimpleLLM and five HeVLM. Exact F32 ties remain intact.
The primary parent-policy continuation gives these fresh-state consequences;
mean regret is selected H16 future-probe loss minus that world's best loss:

| Body | Parent optimal / regret | HOLD-taught optimal / regret | Policy-taught optimal / regret |
| --- | --- | --- | --- |
| SimpleLLM | 10/16 / 0.0000560284 | 10/16 / 0.0000390559 | 12/16 / 0.0000367910 |
| HeVLM | 9/16 / 0.0000735447 | 9/16 / 0.0003623068 | 9/16 / 0.0003623068 |

Both students regress against the parent in all four complete deployments.
Policy continuation improves over the HOLD-taught student on both SimpleLLM
seeds and HeVLM 701; it regresses on HeVLM 907. Every full curve and action
history is retained. Final held-out loss after 512 actual body updates:

| Body / seed | Canonical | HOLD | PUSH | Parent | HOLD-taught | Policy-taught |
| --- | --- | --- | --- | --- | --- | --- |
| SimpleLLM / 701 | 2.552497 | 2.609178 | 2.546361 | 2.619849 | 2.702593 | 2.637685 |
| SimpleLLM / 907 | 2.546984 | 2.593992 | 2.556480 | 2.597604 | 2.705638 | 2.624394 |
| HeVLM / 701 | 1.593401 | 1.556773 | 1.565990 | 1.565244 | 1.569447 | 1.568890 |
| HeVLM / 907 | 1.571676 | 1.554853 | 1.569487 | 1.577698 | 1.581973 | 1.583680 |

The action histories expose earlier braking. On HeVLM, the HOLD-taught student
first diverges at update 2 on both seeds: identical features, before-loss and
pre-action Chuck state lead to BRAKE instead of the parent's PUSH. The
policy-taught student's first divergence is at updates 8/7. The HOLD-taught
life reaches the dampening floor at 42/42, the policy-taught life at 61/61,
and the parent at 216/220. SimpleLLM floor entries are 72/120, 241/256 and
287/303 respectively. These are observed trajectory changes alongside the
regressions; the next credit question is the student's early action sequences
and the worlds those choices create.

All 1,024 selected parent-branch transitions reproduce the ordinary host.
The 4,096 paired source steps, all final source states, four parent deployments
and four save/load continuations remain exact. Terminal verification checks
707 anchored identities across eight source cohorts and twenty-eight
deployments. The full numerical run records no failed or non-finite branch.

The independent native audit passes 586,956 checks on its first execution:
32,768 fits, 768 readouts and all 22,528 policy-history transitions replay
exactly. It authenticates 735 raw files and all 737 archive members, with no
body rerun. The independent numerical interpretation passes 6,698 checks;
the result-text audit passes 8,878. The audit program was frozen before outcome
access; its static-review corrections and original hashes remain in the raw
receipts. The numerical archive is 941,976,873 bytes, SHA-256
`7773c68e24245227467d526228b2149193b65768da449fa5571c6b8da69e9960`.
Final compact/CSV publication audit passes 21,923 checks. Three wording findings
and five initial audit-harness scope/shape mistakes are retained with their
corrections; no numerical source or measurement changes.

The complete receipt archive `chuck-lived-credit-6029e13-receipts.tar.gz`
contains 1,871 verified members / 1,000,727,844 bytes, SHA-256
`3af5601adfd2f37b887ccdd47de6371e7cd3bf2723a96de5ff803501b6972d77`. It includes the numerical
archive, first smoke, tests, mutations, audits and original failures. Seven
redundant publication copies are retained as exact prefix-reconstruction
receipts; every original byte is recoverable from the authenticated archive.
The whole-file save failed during preparation; three lossless parts
(400,000,000 / 400,000,000 / 200,727,844 bytes) and their hash manifest were
saved successfully. Their concatenation reproduces the archive exactly.

This is F32 on AMD EPYC 9V74, GCC 13.3, two SIMD threads, context 64, body LR
0.0003 and clip 1.0, using the retained pinned corpora and architectures. Each
process retains elapsed time and peak RSS. `lived/run.py` records the exact
commands, source/config/corpus identities, source and branch states, fit traces,
readouts and deployment curves. Compact receipts are under
`experiments/chuck_loss_architect/lived/`.

One read-only RunPod availability retry at 03:26:56 UTC returned HTTP 403,
Cloudflare error 1010, Ray `a469cec78ce717d6-ORD`. No key was used and no pod was
created; this phase has no CUDA execution. The implementation, CPU-suite,
mutation, sanitizer and legacy/v1 parity gates are recorded in the entry below.
## 2026-10-07 — Haiku gets native tanh and plain SGD

Fresh main `bbc885d` supplies the baseline. `nt_tanh` preserves tensor shape
and records append-only op 37; backward accumulates `dout * (1 - y*y)`.
`nt_tape_sgd_step` updates trainable parameters directly, respects frozen and
absent-gradient entries, and retains gradients and Adam/Chuck state. Both
operations synchronize CPU mirrors when built with CUDA. Haiku owns its
post-step `[-5,5]` parameter clamp. Scalar MSE uses existing add/scale/mul.

`make check_tanh_sgd BLAS_FLAGS= BLAS_LIBS=` passes 5,122 checks: saturated
and central tanh values, shape, branching gradients, finite differences,
frozen/unused parameters, optimizer-state preservation, and 24-step
double-reference trajectories for MathBrain/default RAE `5->8->1` plus
configurable RAE `6->4->1`. Mutants replacing `1-y*y` with `1-y` and removing
SGD's frozen check both fail the new gate. ASan/UBSan passes the same gate
with `ASAN_OPTIONS=detect_leaks=0`; LeakSanitizer's first attempt cannot open
`/proc/2/task` in this execution environment and exits before leak analysis.

`make -j2 test BLAS_FLAGS= BLAS_LIBS=` completes all 44 CPU recipe commands
with exit zero, including 51 core tests and the existing Chuck/SPA gates.
CUDA execution is untested on this CPU runner.

## 2026-10-07 — SPA measures eight futures before assigning sentence-action credit

Follow-up to merged PR #156, integrating fresh main `5eb709f` before real
generation. Added native `nt_spa_agent_fit_repeated` and Python
`Agent.fit_repeated`: validate 1–64 paired comparisons before mutation, average
individually clipped rewards in double precision, and fit all valid action
heads in one simultaneous mean-Huber update. Count one is byte-exact with
`fit_comparison`. The 267-parameter policy, sensory primitives, temporal
memory, online credit and 2,296-byte canonical life stay unchanged. Chuck
sources match main; only isolated build wiring joins the two branches.

The frozen protocol is
`c53b00f02ebbc8d7bd1144839719741887f0a0e3ac411767a3fde7359a59db75`.
Two complete F32 CPU executions use the same 450,688-parameter SimpleLLM
Dracula body on AMD EPYC 9V74/GCC 13.3. Each trains on 48 retained states at
seeds 42/73 and evaluates 48 new states at seeds 307/401. Every state has
eight paired RNG continuations; r0 preserves the parent host's exact lines.
Initial, single-H4, mean-eight-H4 and shuffled-mean-eight lives share the same
features, order, rate and budget. All eight lives are sealed before new-seed
generation; each fitted arm receives 24,576 updates per execution.

Result: initial, mean-eight and shuffled all choose KEEP at 48/48 new states,
the measured best choice at 46/48. Single-H4 chooses 27 KEEP, 20 LEFT and one
RIGHT; its mean paired advantage over KEEP is -0.004025040505 and its mean
regret 0.004662805361, versus 0.000637764857 for KEEP. It loses separately at
both new seeds. On identical training states, the single-H4 advantage changes
from +0.000479820912 on its fitted r0 outcomes to -0.004265352781 on the seven
additional outcomes. Paired action advantage changes sign across repeats for
52/72 training alternatives and 57/72 evaluation alternatives. Only four
evaluation alternatives, at two states, have positive mean advantage.

The mean-eight life has acquired different weights but changes no evaluation
actions from initialization and does not separate from shuffled credit.
Repeated measurement exposes stochastic noise and avoids the old policy's
harm here; useful conditional intervention remains unproven. All raw axes,
cost, per-state and per-target measurements remain separate. The known target-3
continuation erases the initial intervention; all 192 paired target-3 draws
have identical final chains/axes across actions, leaving cost-only harm.

Three artifact refusals remain visible. Execution 2's fitting trace later
shortened from 59,168,552 to 52,978,553 bytes; evaluation had not started.
One explicitly recorded deterministic fitting replay reproduces the original
full trace, four lives and entire seal exactly, restoring only the trace.
At final inventory, execution 1's dataset and execution 2's ordinary seed-307
trace are also found truncated. Their original mixed manifests are retained
as failed evidence. Each complete member is authenticated by its own pinned
closed archive; dataset reconstruction and 192 native readouts reproduce the
original summary, and the host trace matches its immediate gzip mirror.
These two restorations perform no generation or fitting. New final manifests
pass all checks. The truncations' cause remains unknown.

Independent audit checks all 57 repeated artifacts and 22 archived streams,
recomputes 40,992 raw-axis values and 5,760 rewards, verifies 73,728 fit receipts,
and reproduces 384 pure choices from decoded native weights. Narrow gates pass
3,457 checks, including 1,602 finite differences across all 267 parameters;
compiled credit/update/clipping/precision and host defects are caught.
Python passes ten groups and 253 ABI coordinates; v1 life parity and original
SPA sensory parity remain exact. The integrated SPA/Chuck build passes all
43 CPU recipe commands. Earlier fixture/command refusals and validator holes
are recorded alongside their fixes.

Commands, frozen design, raw results, diagnostics, failures, recovery and
independent audits are under `experiments/spa_agent/replicates/`. The complete
18,444,383-byte archive is retained in three lossless parts, SHA-256
`dac359967bea506047813e25f88d7691010c0d8b47ba0b61fe35051f28300e12`.
Published results SHA is
`de80eb47b78ce0a4474decb1a5317b26d3c27400756eef3829b2dc7d2d2296de`;
path-only receipt normalization is explicit in `publication.json`.

## 2026-10-07 — Native interventions preserve real action history in every fork

Added `nt_chuck_architect_intervene`: validate an available HOLD/BRAKE/PUSH,
capture actual pre-action features and scores, execute it, invoke one same-window
evaluator and complete its measured consequence in native history. Weights,
configuration and RNG remain unchanged. No pending intervention is exposed;
the completed cache retains the action actually executed. A refused action
never calls the evaluator. Non-finite outcomes complete reward -1 with their
explicit failure receipt. The existing v1 codec reads the completed life.

The new `--lived` host captures worlds reached by the sealed parent's repeated
choices, measures six branches with real history at every update, and restores
each complete source. It records H1/H4/H16 consequences on identical probes.
Its source-selected POLICY branch must reproduce the parent's next sixteen
ordinary transitions. First and subsequent branch gradients consistently
record the pre-clipping norm; native observations retain the post-clipping norm.
Branch failures retain exact update/reason/raw statuses before source restoration
and a nonzero exit. The earlier rollout's non-finite completion was unreachable
through fail-fast `read_loss`; its after-action read now reaches the existing
failure receipt, with finite numerical behavior unchanged.

The API gate passes four groups/292 checks in scalar, SIMD and ASan/UBSan builds.
Independent audit passes 281 checks and the previous codec loads/resaves a
nonargmax intervention life byte for byte. A real 450,688-parameter SimpleLLM
on synthetic tokens preserves all thirty-two probe-on/off host steps and final
artifacts, all ninety-six branch updates, eighteen measurements and the complete
sixteen-step selected continuation. Four compiled defects, eight semantic
corruptions and four persisted-artifact corruptions are caught.
Independent fixture reconstruction checks 3,735 assertions across all 128
feature/score/reward transitions and the selected continuation. The current
verifier catches all twelve retained semantic/artifact mutants again after a
provenance-only runner edit; both source identities remain in the receipt.

Forced shared/static, four-host and aggregate-prerequisite rebuilds pass all
43 CPU recipe commands; 117 source identities and 44 logs are rechecked.
Rebuilt canonical Chuck keeps 6,000 identical steps / 3,336,000 bytes. All three
pinned v1 initial/pending/completed lives remain identical. Twelve existing
Architect functions remain byte-identical. The compatibility harness's initial
binary/directory name collision and scoped correction are retained. LeakSanitizer
remains disabled for the recorded sandbox task-inspection limitation.

The first development smoke uses seed 42 and eight host updates on both bodies:
560 body updates, 2,048 fits, 48 readouts, two save/load repeats and thirty-two
available selected-continuation transitions. All 241 anchored identities pass;
its verified archive contains 271 members / 51,532,259 bytes, SHA-256
`45ca2279930cecba77455146b51972216e2d091d5efb20f028e9da7e8175835e`.
The reduced smoke compares eight available continuation steps per checkpoint;
the full fixed run requires sixteen. No 701/907 outcome has been generated.
Receipts are in `experiments/chuck_loss_architect/lived/verification.json` and
`smoke_validation.json`; the numerical sources remain frozen for the clean run.

## 2026-10-07 — Preregister credit on the Architect's own visited states

Start the next Chuck branch from merged `5eb709f`. The frozen protocol
`experiments/chuck_loss_architect/lived/protocol.json`, SHA-256
`790f4ff88fd089331f2139dbe5e78d83e838d91d0c2214625e606903bea932b5`,
binds one acquisition round before new body outcomes. The previous sealed
163-parameter Simple-trained life supplies every source action and the policy
continuation. Two bodies at development seeds 42/73 provide thirty-two worlds
at eight fixed checkpoints on their own acquired-action trajectories.

Each world supplies three interventions and two continuations: fifteen HOLD
updates, or fifteen further parent-policy selections. Both advance actual
branch history. Two independent students begin at the same parent and fit the
same thirty-two source feature vectors with their respective measured H16
outcomes, 512 epochs and learning rate .03. The parent and students are sealed
before evaluation seeds 701/907. Common-state comparisons, six full deployment
arms and four exact policy-continuation repeats retain separate consequences.

The selected parent-policy branch must reproduce the ordinary parent's next
sixteen transitions; probe-on/off hosts must keep exact trajectories. Every
branch restores its complete source before ordinary continuation. Failed or
non-finite branches retain their actual receipts and stop the fixed run. This
entry records the design; measured results follow after its execution.

## 2026-10-07 — Conditional Chuck and SPA future credit share the final build

Fresh main `b289119` arrived before publication. Integrated its SPA future
comparisons and Python binding, preserving both Makefile target families,
shared/static binding objects, cleanup lists and complete log entries. All
seventeen measured Chuck sources remain identical to `ff9d3f4`; all twenty-eight
incoming non-shared SPA files remain identical to `b289119`. The measured
conditional-credit experiment and its frozen archive retain their original
source identity.

Forced rebuilds cover shared/static libraries, both agents' hosts and every
aggregate prerequisite. Narrow gates pass: Chuck conditioned 2,474, durability
111, future 647; SPA future 6,277 plus fixture checks; Python eight groups.
All 42 current CPU recipe commands are verified. The first pass completes
41 and refuses the scenario executable before running any of its checks:
mode 0644, exit 126. Rebuilding only that target produces byte-identical
202,544-byte content at mode 0755, SHA-256
`31dd41a0f1430acc3c1b56036b1e3cb197ea3dd3a4ca60a563d8e0988d1fea39`.
Its rerun passes six groups and 4,672 selected/executed transitions. The actor
that changed the mode remains unknown; the original refusal is retained.

Exact command outputs, retained-source hashes and the scoped recovery are in
`experiments/chuck_loss_architect/conditional/merge_verification.json`, SHA-256
`8ccfffa49448d212761c81913b1068451d1972f2b443a487e1df5b47e8019b1c`.
This later integration receipt accompanies the already-frozen experiment
archive. No body experiment or learned life is changed by the integration.

## 2026-10-07 — Chuck acquires conditional choices and drives complete training loops

Clean source `ff9d3f41c0b9826c3743a154aff6ddc2c899edfd` executes the fixed
conditional-credit protocol, SHA
`8b4e4292805950a066817f9b13018ab92a0d4dd9f7d4fae3a6020243c51796f2`.
Two stages fit 8,192 measured comparisons to the same 163-parameter network.
Five saved lives precede all new-seed 307/509 outcomes. F32 CPU measurements
use SimpleLLM (450,688 parameters), HeVLM (1,123,456), AMD EPYC 9V74, GCC 13.3
and two SIMD threads. The corpus identities and complete command are retained
in `experiments/chuck_loss_architect/conditional/`.

Conditionality appears on fresh common states. The old future lives select
PUSH at all eight states of each body, optimal at 4/8. Conditioned SimpleLLM
selects six PUSH/two BRAKE, optimal at 6/8; its adapted copy keeps those choices.
On HeVLM, the first life selects four PUSH/three BRAKE/one HOLD, optimal at 5/8.
Adaptation changes that HOLD to BRAKE and reaches 6/8. Mean regret falls from
0.000982791185 to 0.000310242176 on SimpleLLM; from 0.000817790627 to
0.0000748187304 before adaptation and 0.0000558793545 after it on HeVLM.
The missed states, ties, fixed BRAKE/HOLD and source controls remain recorded.
All 288 C readouts bind their selected consequence to the executed branch.
Four paired source cohorts preserve all 2,048 compared host steps and final
states while producing 48 new branches / 768 branch updates.

The acquired lives then drive actual 512-step training loops. Twenty-four
primary deployments plus four policy-continuation repeats perform 14,336
body updates. Every conditioned run uses HOLD, BRAKE and PUSH. Frozen feedback
advances real temporal history without changing the learned weights. The old
future life stays at PUSH and matches the fixed-PUSH body trajectory and final
body/moments/control bytes on all four body/seed combinations.

The repeated-action outcomes are mixed. Both conditioned lives finish worse
than PUSH and canonical Chuck on both SimpleLLM seeds. HeVLM seed 307 improves
against PUSH, while seed 509 regresses. The Simple-trained life beats canonical
Chuck on both HeVLM seeds; HeVLM adaptation makes both of those runs worse than
the frozen parent. For SimpleLLM seed 307, the conditioned parent is ahead of
PUSH at step 256 (held-out 2.60634041 versus 2.63895655) and behind at step 512
(2.54674840 versus 2.48682046). All curves and action counts remain in the
receipts. The next credit question is learning from the states reached through
repeated acquired choices.

Four independent deployments save/reload the complete Architect at step 256
while their bodies remain in process. Every step, held-out evaluation and
final body/moments/controls/policy byte reproduces the uninterrupted run.
Final checks also preserve every sealed life, numerical source hash, fitting
trace, readout and output artifact. The verified numerical archive has 420
members and 372,856,293 bytes, SHA
`adfcd981ffe6990cda483b46826aec5b3a01d67a2642ef0d10fb22a31c8faeaf`.
Raw results SHA is
`c18eae909ccbdd8f2bd62b752ab465a6c630da821033eef876c583d0a4626ce9`.

The source-host processes report 185.0287185 seconds; all deployment processes
report 582.2871297 seconds, with maximum process RSS 125,920 KiB. Build,
fit/readout, verification and archive work are separate. The earlier three
failed smoke artifact checks remain retained; staged smoke and final run pass
all terminal gates and complete archive verification. No target, epoch, rate,
capacity or source arithmetic changes follow the new-seed measurements.

Independent final audit completes 126,920 checks. It authenticates all 416
recorded artifacts and 420 archive members, replays both C fitting stages and
all 288 readouts exactly, and reconstructs 8,192 policy-history transitions
from their real observations and consequences. Every pre/pending/post life
hash and final life byte matches. It recomputes the common-state and deployment
summaries and confirms all four continuation pairs without rerunning bodies.

Compact results and documentation pass 2,254 further independent checks.
The complete raw phase is retained as
`chuck-conditional-credit-ff9d3f4-receipts.tar.gz`: 962 verified members,
482,540,391 bytes, SHA-256
`94f802e20733c89d02cca9707b51d6e6824c1307beb6e8f325036a9903954e9a`.
It includes development diagnosis, all smoke attempts, the full numerical
archive, compatibility, mutations and audits. Its index and publication checks
are recorded in the compact verification file.

## 2026-10-07 — SPA learns future comparisons and opens the same life to Python

Follow-up to merged PR #155, based on freshly fetched main `47cb6f8`.
Added `capture_experience`, `score_experience` and `fit_comparison` to the
existing 267-parameter SPA policy. Captured sentence/history features stay
fixed; all valid action heads learn measured reward relative to paired KEEP
with simultaneous mean-Huber gradients. Replay changes policy bytes only.
Source association, action bounds, common before metrics, aliases and pending
credit are checked before mutation. Original SPA arithmetic, online credit,
temporal state and the 2,296-byte v1 life encoding remain unchanged. Chuck
implementation and prior experiment files remain identical to main.

Frozen protocol `experiments/spa_agent/future/protocol.json`, SHA-256
`134460b76ff7fecc9934eea8187d8aac4f6d0154921db5989de86cc482ee1861`:
48 retained SimpleLLM states at seeds 42/73 train H4, H0 and shuffled-H4
policies for 512 epochs / 24,576 fits each. All four lives, including initial,
are sealed before generating the 48 new states at seeds 101/211. The body
is the same frozen 450,688-parameter Dracula transformer. The unchanged
reference host supplies states; pure policy readout selects among actually
executed same-state alternatives under the registered continuation.

Acquired H4 weights change **17/48** new-state choices: 31 KEEP / 17 LEFT.
Mean H4 advantage over KEEP is **−0.002473649**; regret is 0.009100622 and
27/48 choices are measured-best. Initial/H0/KEEP select 48 KEEP, regret
0.006626973, 32/48 best. Shuffled-H4 advantage is −0.001379491; fixed LEFT
and RIGHT give −0.005310106 and −0.005267728. H4 utility loses to KEEP on
both seeds. The separate training advantage is +0.000479821. Raw H4
coherence increases by 0.002638487 relative to KEEP while novelty falls by
0.009278271 and normalized generation cost rises by 0.054752602; collapse
stays zero. All axes and the negative transfer result are retained. The
registered target-3 continuation geometry, where later generation overwrites
the initial intervention, remains explicit in the per-target results.

Two complete executions reproduce **44 artifacts byte for byte**, including
73,728 fit receipts per execution, all saved lives, datasets, 672 training
and 672 evaluation readouts, and full paired ordinary/scenario trajectories.
Independent audit checks all 138 execution artifacts, 22 measured sources,
1,344 selected-outcome joins, 4,032 decoded-policy score components, 5,712
raw metric values recomputed from token embeddings, and 720 rewards. The
complete nine-stream archive is retained in three lossless transport parts;
`traces.py` reconstructs the original 24,000,308 bytes and verifies its hash.
Receipts, repeat manifests, source hashes and separate-axis tables live in
`experiments/spa_agent/future/`.

`python/SPA.py` now provides **`import SPA`** through stdlib ctypes over the
same library: sensory helpers, perception, typed actions, online and comparison
learning, memory reset and canonical save/resume. The loaded C library reports
its ABI through two read-only queries; Python checks 252 coordinates across
14 value types before passing a structure pointer. Eight binding groups pass,
including 59 byte-exact C/Python records, pending-life C-to-Python continuation,
and a compiled offset mutation. `examples/spa_python.py` runs a complete small
token-host loop. The pinned Molequla inspection identifies CGO over the same
`spa_agent.h` as its consumer boundary, preserving its existing host perception.

Native future tests pass six groups / **6,277 checks**, including 1,602
finite-difference comparisons covering all 267 parameters. The retained
H0/H4 fixture learns RIGHT → KEEP with non-policy state fixed. Six compiled
future-credit/source mutants are caught; four v1 lives match rebuilt `47cb6f8`
exactly. The audit keeps an earlier source-stability FAIL caused by a concurrent
header-comment edit, followed by the stable complete PASS.
Existing SPA/Chuck and scenario gates pass;
original SPA parity remains 1,024 steps / 114,688 bytes. Rebuilt shared/static
libraries and both hosts, then all **40 CPU recipe commands** and both Python
bindings pass. Exact commands and outputs are in `verification.json`,
`audit.json`, `result_audit.json` and `python.json`.

README now separates Attention's sensory helpers from Agent's learned actor,
documents future comparisons and Python entry, and corrects the old alpha
description: smaller alpha gives stronger recency weighting. Full architecture
and host contracts remain in `docs/spa-agent.md` and `docs/spa-python.md`.

## 2026-10-07 — Conditional credit and frozen-weight experience

The next Chuck branch starts from combined SPA/Chuck main `47cb6f8`. Six
development-only trials replay the sixteen archived seed-42/73 states. The
original relative-loss fitter reproduces both saved weight sets exactly.
Its targets average toward PUSH, and its first stage changes input weights
by L2 0.0000211272. Sixteen times as many epochs and a global target gain of
100 retain missed conditional choices. The gain-100 frozen-hidden and
constant-feature controls are retained with all other trial outcomes.

Per-state scaling uses the largest finite absolute HOLD-to-action difference,
floored by `1e-6*(abs(HOLD)+1)`. With the same 163 parameters, LR .03 and 512
epochs, this development trial reaches 8/8 SimpleLLM choices and 7/8 HeVLM
choices before adaptation; the adapted copy reaches 8/8 on both bodies.
Exact measured ties count as optimal. Rebuilding the six trials from pinned
`47cb6f8` reproduces all 204 trace rows and twelve saved lives byte for byte.
The initial scalar-build parity failure and its native-build correction remain
in the diagnosis receipt. No new-seed outcome supplies this selection.

`nt_chuck_architect_fit_conditioned` now implements that explicit objective.
Raw losses, deltas, scale, normalized targets, scores and life hashes remain
separate receipt fields. The original comparison fitter and online feedback
arithmetic are unchanged. Replay changes weights only, preserving the v1 life
encoding and online chronology. `nt_chuck_architect_feedback_frozen` completes
executed action feedback with real temporal history and unchanged weights;
its receipt reports `learned=0,error=0`, with no regression error computed.

The next fixed protocol seals SimpleLLM and HeVLM-adapted lives before seeds
307/509 generate outcomes. Common-state branches retain the single intervention
plus fifteen HOLD updates. A separate 512-step closed-loop experiment executes
each saved policy's choice on every update of both bodies. Canonical Chuck,
fixed actions and the old future-trained life supply the named controls. A
step-256 policy save/load repeats actual continuation with the body in process.
The protocol and development receipts live in
`experiments/chuck_loss_architect/conditional/`.

The persistence audit also reproduces a concrete gap: Chuck syncs the file
but omits its parent directory after rename. Save now checks the parent before
creating a temporary file and syncs it after replacement. Failure before rename
preserves the preceding checkpoint; failure of directory sync/close after rename
returns E_IO with the replacement installed. The v1 bytes are unchanged. The
new syscall gate passes ten cases/111 checks; omitting parent fsync makes it
fail. This carries the already-merged SPA durability behavior into Chuck.

The new conditioned/frozen gate passes seven groups/2,474 checks and catches
three deliberate defects: the old denominator substituted for the new scale,
exchanged BRAKE/PUSH outcomes, and accidental learning during frozen feedback.
Independent audit checks 1,531 assertions, including all 163 derivatives over
eight loss regimes and seven frozen-consequence/save-resume regimes. Focused
ASan/UBSan pass with leak detection disabled after the previously recorded
sandbox task-inspection refusal. All 41 commands of the current CPU recipe pass
after forced rebuilds. Canonical Chuck reproduces 6,000 steps byte for byte;
the three initial/pending/completed v1 lives reproduce their pinned baseline
bytes. Three earlier future-credit mutations also remain caught.

Three development smoke runs finish their numerical work but fail terminal
receipt checks after persisted traces change or truncate. The failed runs and
available hashes remain retained; an unavailable earlier expected hash is
reported as absent. The fourth, with intermediate artifacts staged in `/tmp`,
passes: 8,192 fits, 162 readouts, fourteen eight-step deployments, two source
host-parity checks and two policy-continuation checks. All 224 archive members
are verified before publication. The numerical protocol is unchanged across
these attempts, and every smoke uses only development seed 42. The cause of
the earlier pathname-content changes remains unknown. The final verifier now
rechecks fit/sample tables, readouts, every final deployment artifact and the
exact evaluation identity set before success.

## 2026-10-07 — SPA and Chuck future credit share the current build

Integrated main `5284c1b` into SPA PR #155 after Chuck future credit merged.
Resolved `Makefile` prerequisites and cleanup by retaining both SPA durability
and Chuck future targets. Preserved the complete log entries from both branches.
Chuck implementation and experiment files match main exactly; SPA implementation,
frozen protocol and measured scenario artifacts match the prior PR head.

`make -j2 check_spa_agent check_chuck_future BLAS_FLAGS= BLAS_LIBS=` passes:
SPA 12,618 checks, hostile state 78, durability 111, existing SPA/BitNet 118,
and Chuck future credit 647. `make check_spa_scenarios BLAS_FLAGS= BLAS_LIBS=`
passes all scenario, path and completeness gates. Rebuilt the shared library
and both experiment hosts, then `LD_LIBRARY_PATH=. make -j1 test BLAS_FLAGS=
BLAS_LIBS=` passes all 39 combined CPU commands. `make test_spa_legacy_parity`
still gives 1,024 steps / 114,688 identical bytes. Exact commands, outputs,
source hashes and retained-file checks are in
`experiments/spa_agent/scenarios/merge_verification.json`.

## 2026-10-07 — SPA measures alternative consequences from the same state

Follow-up to merged PR #153, based on fresh main `79707d8`. The optional
`--scenarios` host mode forks KEEP/LEFT/RIGHT from each real learned-arm
pre-decision state. It records horizons 0/1/4 under a fixed later host
continuation, seven raw axes and explicit generation cost. Each fork starts
from the same sentence field and RNG; the original agent, host state and body
remain unchanged. The chosen H0 fork must match actual ordinary execution.
Diagnostics do not supply learning credit. Ordinary policy arithmetic and
the three legacy SPA functions are untouched; Chuck files are unchanged.

The frozen protocol is `experiments/spa_agent/scenarios/protocol.json`, SHA-256
`25aeed3248bcde9920a4a4eed29fd5ef06e5373da670c26fbb87696d819edcf4`.
Pinned 450,688-parameter SimpleLLM, seeds 42/73: 48 snapshots, 120 valid forks,
360 measurements. An alternative beats KEEP at 7/48 states immediately and
14/48 at each later horizon. Selected positive regrets number 12/21/17 at
horizons 0/1/4. Best-action sets change at 9/48 and 19/48 states after 1 and
4 steps. At the first state, RIGHT initially beats KEEP by 0.008609292;
after four fixed steps, KEEP scores -0.007562072 versus RIGHT -0.108164445.
The initial positive reward includes increased novelty and lower coherence.
Full raw measurements preserve that distinction.

Two complete executions reproduce 27 trajectory/life/archive artifacts
exactly. Diagnostics on/off reproduce both original full traces and all ten
original saved lives. The parent result remains **0/48 acquired-weight action
changes**. Protocol, caps, host prompts and reward weights were retained.
Diagnostic forward calls total 32,661 and remain separate from ordinary
2,803/2,789 counts. This establishes measured alternatives under a fixed
continuation; no new real-body learning success is claimed.

Eight parser mutations and four compiled defects are caught: host-state leak,
unpaired future RNG, reversed consequence sign and wrong future metric target.
The earlier fixture accepted the wrong-target mutation; its transcript-derived
audit is retained, with absent source hashes explicit. Target-specific
repetition made the gate discriminating. Five path guards
and existing-sink preservation cover the create-only diagnostic output.

Codex's directory-durability review was correct. Save now validates the parent
directory before creating a temporary file and fsyncs it after rename. Failure
before rename preserves the old checkpoint; a directory sync/close failure
after rename returns E_IO with the replacement already installed. Schema and
canonical bytes remain unchanged. Ten cases/111 checks cover syscall order,
eight injected failures, cleanup and errno. The omitted-directory-fsync mutant
fails; focused ASan/UBSan passes. The metadata comment names source `6e834f3`,
which already has Quote/Method; merge `79707d8` has only its title. Exact Git
messages and both review dispositions are preserved in `scenarios/review.json`.

The original partial sanitizer trace remains a failed historical artifact.
An immutable-v1 follow-up localizes a reproduced truncation: the writer's open
descriptor reaches 223,280 complete bytes, while the pathname switches to a
different inode containing 62,337 bytes. Flush/close succeed; the descriptor
is marked deleted and its reread matches the full baseline hash. The replacing
actor is unknown. Subprocess-parent execution and a later named-file/raw/gzip
recheck retain the complete original trace. Seven completeness mutations fail.
No production writer patch was made; evidence is in `scenarios/trace_io.json`.

Commands: `make -j2 check_spa_agent BLAS_FLAGS= BLAS_LIBS=`,
`make -j2 shared spa_agent_demo BLAS_FLAGS= BLAS_LIBS=`,
`LD_LIBRARY_PATH=. make -j1 test BLAS_FLAGS= BLAS_LIBS=` (all 38 CPU commands),
`make test_spa_legacy_parity` (1,024 steps/114,688 identical bytes),
`python3 tests/test_spa_agent_mutations.py --json <output>/agent_mutations.json`
(four caught), and `make check_spa_scenarios BLAS_FLAGS= BLAS_LIBS=` (all pass).
The first CPU attempt stopped at an existing ignored binary with mode 0644;
its rebuild has identical bytes and mode 0755. Both attempts remain recorded.
The scenario runner, complete raw streams, immutable source identities,
repeat checks and all receipts live in `experiments/spa_agent/scenarios/`.

## 2026-10-07 — Future credit changes preference; conditional BRAKE remains unlearned

Clean source `634a77ba8e28daa9aa71ebc1e000e074017ce955`, integrated with SPA
merge `79707d8`, runs the fixed two-body protocol on CPU. SimpleLLM has 450,688
parameters; HeVLM has 1,123,456. Eight cohorts cover seeds 42/73/101/211,
512 host updates each, with independent control and diagnostic processes.
All 4,096 paired host steps and every final body, moment, control and policy
byte match. The four old cohorts also reproduce all 2,048 archived host steps,
fork states and measured outcomes. Thirty-two source states produce 96 action
branches, 1,536 branch updates and 288 action/horizon measurements.

The 163-parameter Architect receives 4,096 comparison fits on eight SimpleLLM
states. A copy receives 4,096 more on eight HeVLM states. Both lives are saved
and hashed before the final run generates evaluation outcomes. All 192 C
readouts preserve their source history and associate the selected action with
its executed branch. Final hashes confirm that evaluation changes neither life.

Both fitted lives choose PUSH at every one of the 16 new-seed evaluation states;
initial weights choose HOLD throughout. Each fitted life matches fixed PUSH
exactly: 4/8 optimal choices per body. Mean H16 advantage over HOLD is
0.00316423178 for SimpleLLM and 0.00344905257 for HeVLM; mean regret against
the best measured branch is 0.00136449933 and 0.000568941236 respectively.
HeVLM adaptation changes weights and scores, but changes zero choices relative
to its frozen parent. Conditional BRAKE selection remains unlearned in this
fixed experiment. The selected branch receives one intervention and fifteen
HOLD updates; host training retains the original immediate-feedback policy.

The earlier runner smoke exposed seed 101's first checkpoint on both bodies.
Those two exact overlaps and the whole seed-101 trajectory exposure remain in
the protocol and receipts. Untouched seed 211 is reported separately: PUSH is
optimal at 2/4 states per body, with mean regret 0.000804066658 for SimpleLLM
and 0.000445932150 for HeVLM. No target, learning rate, epoch count, ordering
or policy capacity was changed after smoke or evaluation.

Verification covers six future groups / 647 checks, three caught credit/learning
mutations, and a rejected feature-to-source association fault. The three v1
compatibility files remain identical to rebuilt `48512d8`; canonical Chuck's
6,000-step SHA-256 remains
`306275db6c3e8b72d5a1d767fb573c443d300a9a8959363f5e76c8fe37a82601`.
Independent probes check all 163 gradients, completed-history continuation,
Huber regimes, float extremes and all weight bounds. The current 38-command CPU
recipe is covered by the 35 unchanged commands plus the three newly merged
SPA/BitNet commands, all passing; source hashes bind both stages. Focused
ASan/UBSan pass. The edge probe's LeakSanitizer is unavailable because sandbox
task inspection fails, and its original diagnostic is retained. CUDA awaits
RunPod access and has no execution claim in this phase.

The final artifact audit catches a separate failure: HeVLM seed 73's diagnostic
JSONL is truncated during host step 501, after its complete cohort hash was
recorded. A targeted replay also leaves an incomplete persisted trace. The
retained deterministic continuation and original recorded summary reconstruct
the exact original 170,856-byte file, SHA-256
`be6482a0302e52bf7fa579a7038058fc400744b5ecca903c61a8c3e88736394b`.
An isolated wrapper validates and compresses that complete receipt before
returning; all 24 saved replay artifacts match. The damaged files and original
results inventory remain alongside the authenticated repair. Cause remains
unknown. The runner now rechecks recorded trace hashes, complete step sequences,
summaries and host parity before reporting success: RED on the retained damage,
GREEN after restoration. Independent audit verifies all 309 final artifacts and
recomputes every fit/readout result. Numerical metrics and fitted lives are
unchanged by this repair.

Exact comparisons, source/corpus/protocol identities and consolidated gates are
in `experiments/chuck_loss_architect/future/`. The next learning question is how
the same action language can acquire the state-dependent reversals already
present in its measured experience.

The separately retained `chuck-future-credit-634a77b-raw.tar.gz` contains 570
verified members, 429,943,659 bytes, SHA-256
`0c46257580b881ce03940f07284b3a4f106cbe37268c20a17c7e1e0252ebdf3e`.
It includes the original smoke, fitted lives, full trajectories, independent
probes, failed artifacts and authenticated recovery; exact duplicate contents
use ordinary tar hardlinks. The compact verification file records the archive
and its index hashes.

## 2026-10-07 — The Architect learns measured future-action comparisons

The next experience is a comparison of three executed futures from one saved
training world. `nt_chuck_architect_capture` preserves that world's observation
and temporal features; `scores` reads the three outcome heads without a decision;
`fit_comparison` teaches their measured HOLD-relative future advantages. All
three heads and the hidden layer use one pre-update weight snapshot and the
mean Huber objective. The 163-parameter policy stays the same size.

Replay changes weights only. Online history, RNG, counters, completed decision
caches and the v1 life encoding remain intact. Pending credit refuses replay;
all three actions must be available. Non-finite HOLD refuses the comparison;
a non-finite alternative retains its failure status and receives target -1.
Refusal leaves the life and output receipt untouched. Existing same-window
feedback and canonical Chuck arithmetic are unchanged.

The new gate uses the recorded SimpleLLM seed-42, pre-update-128 reversal with
explicitly synthetic fixed test features: immediate losses prefer PUSH, H16
future losses prefer BRAKE. Fitting acquires the latter preference. The suite
covers finite-difference gradients, simultaneous head updates, reproducibility,
transactional refusal, non-finite outcomes and save/resume. Three deliberate
defects are caught: immediate loss wired into future credit, disabled learning,
and exchanged BRAKE/PUSH targets. Rebuilding the pre-change `48512d8` emitter
and current emitter produces identical initial, pending and completed online
v1 files, each 1,016 bytes.

`experiments/chuck_loss_architect/future/protocol.json` fixes the next training
before evaluation: eight SimpleLLM states from seeds 42/73, then eight HeVLM
states on a copy, 512 replay epochs per stage, LR .03. Both saved lives precede
new-seed 101/211 outcome generation within the final run. An earlier runner
smoke exposed seed 101's first checkpoint on both bodies; its receipts remain,
settings receive no tuning, and seed 211 supplies untouched-run confirmation.
Original-state replay and independent host-continuation gates bind features to
their actual measured consequences. Results will retain source and artifact
identities.

`docs/chuck-learned-policy-research.md` records eleven primary sources on learned
optimizers, executable training controllers, horizon bias and delayed credit.
The readings supply concrete transfer and negative-control experiments. CUDA
execution remains pending RunPod access; this phase runs on CPU.

## 2026-10-07 — SPA acquires sentence actions above unchanged perception

Sentence Phonon Agent now lives in `spa_agent.c` / `spa_agent.h`: a native
267-parameter policy (29 inputs, eight tanh units, three action heads) chooses
KEEP, RESEED_LEFT or RESEED_RIGHT. The host executes the bounded typed action
and returns its exact identity with seven raw before/after consequence axes
and regeneration cost. Persistent weights, private RNG, eight outcome receipts,
EMA history and pending credit survive a canonical 2,296-byte save/resume.
Imitation uses masked cross-entropy; acquisition fits the selected action value
to the frozen, explicitly documented reward. Legacy and disabled modes remain
available.

The three old SPA functions and `notorch.c` / `notorch.h` are unchanged by this
branch. PostGPT → SPA → Q remains the lineage. SONAR/LCM inform sentence-level
computation, WOLFE the typed host boundary, Netta consequence credit, and Chuck
the contemporary separation of state, policy and action. The module has no
unmerged Chuck dependency. Main `48512d8`, including the other Astra's truncated
state fix, was integrated before final verification and documentation.

Controlled evidence: 10/10 Agent groups and 12,618 checks; independent hostile
state 5/5 groups and 78 checks, no skips; existing BitNet/SwiGLU/SPA 118 checks.
A weight-only fork changes KEEP to LEFT with identical observation, history,
temporal features and RNG. Imitation learns nine examples and classifies all
108 held-out observations after 10,800 updates. Deliberate wrong action ranking,
reversed reward, reversed credit gradient and suppressed acquisition each
compile and fail their named gate with exit 1. Legacy perception matches two
fresh builds for 1,024 steps / 114,688 bytes, SHA-256
`02b775177e733cc0de2d35a7a4c739bd13b90c33a029a3659298fb4f64d28a30`.

Independent audit reproduced and closed failed-save truncation, contradictory
checksum-valid counters/EMA/receipt flags, one-ULP pending-cache corruption,
output alias mutation, swallowed perception allocation failure and counter
wraparound. Failure leaves the resident life and previous saved checkpoint
intact. Memory reset preserves weights, RNG and lifetime counters exactly.

The first real body is pretrained SimpleLLM at `80b3bd6` (450,688 parameters),
seeds 42/73, five arms, six four-sentence episodes and 240 host decisions.
Its protocol was frozen before execution. Learned receives 48 updates, but
acquired weights change **0/24 choices at each seed**; learned and frozen
trajectories match. Seven exploratory reseeds yield six negative rewards and
one positive; acquired reseed scores remain below KEEP. Mean learned rewards
are -0.005917228 and -0.006427699. Initial generated units end on punctuation
in 6/48 cases; the rest reach the fixed 64-character cap. All raw axes, tokens,
truncation flags and negative outcomes remain in the receipts. All 60 episode
save/resume checks pass; body weights stay unchanged. Replays on integrated main
reproduce both complete traces and all ten final saved lives byte for byte.

Pinned Q's 12 normalized sentence vectors also expose a dormant legacy trigger:
the weakest score/mean has lower bound 0.71228839, above the largest trigger
ratio 0.70. Extracting its actual C scorer and running 4,100 fields at three
phase values yields zero triggers. Controlled lower-score observations retain
coverage of the registered reseed rule. Its threshold was preserved.

Final commands: `make check_spa_agent BLAS_FLAGS= BLAS_LIBS=`,
`LD_LIBRARY_PATH=. make -j1 test BLAS_FLAGS= BLAS_LIBS=` (all 37 CPU recipe
commands pass), `make test_spa_legacy_parity`, and
`python3 tests/test_spa_agent_mutations.py --json <output>/mutations.json`.
Both current static/shared libraries were rebuilt before the final CPU gate.
Core and hostile-state ASan/UBSan pass with leak detection disabled. LSan is
SKIPPED because sandbox process-task inspection fails. Body sanitizer integration
is PARTIAL: two exit-0 runs retain an incomplete 66,433-byte trace prefix, so
the artifact gate is FAIL; cause unresolved. Earlier aggregate/build and shared
loader failures are retained alongside the successful final run.

`experiments/spa_agent/` preserves the frozen protocol, full compressed C traces,
model/corpus/source hashes, every decision, replay checks and complete test
receipts. Its README explains the measured negative body result and reproduction.
`docs/spa-agent.md` specifies the API, reward, persistence and research lineage.

## 2026-10-07 — Checked Chuck refuses truncated parameter state

PR #151's first-moment finding reproduces on merged `9766bb7`: a two-element
parameter with one-element gradient, first moment and second moment is accepted
by observation and checked HOLD. The step changes `[1, 2]` to
`[0.99000001, 2]` and advances both Adam and global counters. The validator had
reduced the required length to the first moment's length.

Every present gradient, first moment and second moment must now cover the full
parameter. These checks are independent: an absent buffer still skips that
parameter's update, but cannot hide another present buffer's invalid shape.
Larger buffers remain valid and their padding stays untouched. The optimizer's
arithmetic is unchanged.

The regression puts malformed state in the last slot and verifies whole-step
refusal before an earlier slot, global/local history or RNG changes. It covers
all seven short-buffer combinations, six absent/short pairs, all seven valid
absence combinations and larger buffers. On old source it is RED (5/6 groups);
after the fix it is GREEN (6/6, 5196 assertions), also under ASan/UBSan. Core
passes 51/51; the canonical 6000-step SHA-256 remains
`306275db6c3e8b72d5a1d767fb573c443d300a9a8959363f5e76c8fe37a82601`.

An independent probe covers 132 cases and 2,279 assertions, passes scalar and
ASan/UBSan, and fails on the merged pre-fix source. All 34 commands from the
Makefile's CPU test recipe pass individually, and the host-device gate passes
7,830 checks. Actual CUDA remains pending RunPod API access.
Raw reproduction, independent probes and all command logs are retained in
`chuck-full-state-contract-9766bb7-receipts.tar.gz` (362,408 bytes, SHA-256
`4f2714c909e23c64546918d9bed56d1ae42e6e63dea99b94be7332528c593d46`).

The commit-metadata review was checked against the actual objects: source commits
`0dea133` and `0796843` both contain `Quote:` and `Method:`; GitHub merge commit
`9766bb7` contains only its title. The follow-up PR supplies distinct merge-message
lines alongside the source commit's required lines.

## 2026-10-07 — Common-state action forks separate immediate and future consequences

Clean source `0dea13331077d9c5da504c5c6608b4f804f345ed` runs SimpleLLM
(450,688 parameters) and HeVLM (1,123,456), seeds 42 and 73, with 512 host
updates each. Independent processes with and without diagnostic forks match
all 2,048 corresponding host steps and every final body, moment, optimizer-control
and policy byte. Sixteen common snapshots produce 48 action rollouts, 768 branch
updates and 144 action/horizon measurements. The fixed protocol uses one
hold/brake/push intervention followed by hold, with horizons 1, 4 and 16.

PUSH wins immediate same-window loss at all 16 snapshots. At horizon 16, future
probe winners are PUSH at nine, BRAKE at four and tied HOLD/BRAKE at three.
In SimpleLLM seed 42 before update 128, BRAKE increases immediate loss against
HOLD by 0.00144196 and reduces horizon-16 future loss by 0.00329280; PUSH
reduces immediate loss by 0.00143242 and increases that future loss by
0.00342154. The 163-parameter policy and its original learning objective remain
unchanged. These measured alternative consequences establish the next learning
question. Dampening-floor states retain exact HOLD/BRAKE ties in the receipts.

The experiment's parameter-restore defect fails with exit 1, bringing the
scenario round to twelve caught deliberate mutations. Its actual post-action
NaN receives reward -1 exactly once, saves decisions/updates/pending = 1/1/0
and exits 3; an insufficient held-out corpus is refused before evaluation.
`experiments/chuck_loss_architect/scenarios/` retains all 48 comparisons,
source/corpus/configuration hashes and consolidated CPU/SIMD/sanitizer evidence.
Full traces, fork snapshots and saved lives are in the separately hashed archive.
Actual CUDA remains SKIPPED locally; the executable hardware gate is ready.

## 2026-10-07 — Chuck keeps state, credit and device transitions coherent

PR #150's locale finding reproduces under a private `de_DE.UTF-8` fixture:
the same valid JSON succeeds in C locale and fails with a decimal comma.
Architect now parses numbers in an explicit C locale without changing the
caller's process or thread locale. Concurrent conversions exercise both locales.

The scenario audit also reproduces malformed local rings/counters and gradient
buffers reaching unchecked reads, non-finite gradients entering updates, and a
correctly checksummed pending prediction contradicting its own unchanged policy.
Checked actions now validate local structure/history and gradient norms before
mutation, reusing those norms during updates. Pending lives validate their cached
features, hidden state and predictions; completed historical caches retain the
state recorded before their feedback update.

Three host/device boundary defects reproduce with distinct CPU/device buffers:
legacy noise fallback reads stale parameters and moments; switching to CPU can
read stale gradients/moments; `nt_seq_linear` CPU fallback can read stale inputs.
Both Chuck policies and the linear fallback now bring their inputs to CPU and
invalidate CPU-written moment mirrors. The CUDA observation uses batched gradient
norm readback instead of transferring complete gradient tensors.

A real post-action NaN previously stopped the training runner before credit and
the step receipt. It now receives reward -1, writes valid JSON with explicit
non-finite status, saves the resulting body/optimizer/policy and stops before
another step. The saved policy records decisions/updates/pending = 1/1/0 in the
controlled first-step failure. A short-corpus refusal also guards the new
scenario runner's evaluation split.

Proof: full CPU suite; canonical 6000-step byte parity remains
`306275db6c3e8b72d5a1d767fb573c443d300a9a8959363f5e76c8fe37a82601`.
New temporal gates cover 4672 transitions, 24 interruption points, independent
saved lives, mode changes and action masks. Deliberate locale, credit-cache,
saved-RNG, history, action and moment-coherency defects go red. The device gate
passes 12,188 CPU checks and 7,830 HOST_EMULATION checks, including focused
ASan/UBSan. Actual CUDA is SKIPPED (exit 77): this workspace has no toolkit/device.
Its executable gate includes native linear/CE/backward/Chuck training and
requires actual cuBLAS dispatch on the GPU host.

`docs/chuck-scenarios.md` maps the gates. The new fixed two-body protocol snapshots
the complete training state, compares one hold/brake/push intervention under a
declared hold continuation, and requires exact host continuation after restoration.
The previous measured policy objective and receipts remain intact.

## 2026-10-06 — Loss Architect acquires consequences in two training bodies

Source `d5103e89797b47920f76c730cf5a24613791d04d` trains SimpleLLM
(450,688 parameters, Dracula) and HeVLM (1,123,456 parameters, Hebrew):
two seeds, four optimizer arms, 512 steps each, 8192 body updates total.
All four canonical Chuck/Architect-legacy pairs match every recorded step and
final weight byte. All four groups begin from identical weights and windows.
The complete held-out comparison, source/corpus/configuration hashes, raw-artifact
identities and reproduction command are in `experiments/chuck_loss_architect/`.

Each learned life receives 512 measured same-window consequences. With seed 73,
the first exploratory brake earns positive credit; at step two, the updated
policy selects brake without exploration while its initial weights select hold
on the identical observation, history and RNG. Acquired weights change 426 of
512 choices on each body. With seed 42, that count is zero on both bodies.
The seed-73 policy repeatedly brakes to its configured lower bound. SimpleLLM's
held-out loss is 2.681840 versus canonical Chuck's 2.531280. All outcomes remain
recorded; comparing alternative actions from common body/optimizer states is
the next policy-learning question.

Verification on the recorded source: full CPU suite, 51 scalar and 51 SIMD
core tests, eight scalar/SIMD/sanitized Architect groups, four caught mutations,
and the 6000-step byte-identical canonical comparison. The compiled example also
links against `libnotorch.a`. `verification.json` retains commands and hashes;
full logs accompany saved bodies, optimizer state and Architect lives outside Git.

## 2026-10-06 — Chuck: Loss Architect

Separate Chuck's observation, policy and typed action surface. The canonical
policy retains the original expression order; the learned policy selects global
hold/brake/push actions, with local parameter history and updates preserved.
The 163-parameter outcome MLP learns from the same window's measured loss before
and after an executed step. Its versioned life carries weights, configuration,
history, RNG and pending credit. A strict JSON schema and the core executor
enforce enabled actions and bounds; contradictory legacy settings are refused.

Proof: the original core suite passes 51/51. `make check_chuck_architect
BLAS_FLAGS= BLAS_LIBS=` passes eight groups, including the immutable golden
vectors through nine entry/configuration routes, unavailable/bounded actions,
configuration refusals, opposite-consequence learning and exact CPU body + Adam
moments + Chuck noise/history + pending policy save/resume. Four deliberate
defects go red: brake executes push, selected action is replaced, credit sign is
reversed, and learning is suppressed. ASan/UBSan pass the focused suite.

`make test_chuck_legacy_parity` independently rebuilds `097fc06` and current
Chuck: 6000 steps with noise, freezing and macro LR adjustment are byte-identical
(SHA-256 `306275db6c3e8b72d5a1d767fb573c443d300a9a8959363f5e76c8fe37a82601`).
An independent 8000-step audit also matches all 5,024,000 recorded bytes.
`make -j2 test BLAS_FLAGS= BLAS_LIBS=` passes the complete CPU suite.

The upstream runner connects SimpleLLM (450,688 parameters, Dracula) and HeVLM
(1,123,456 parameters, Hebrew) to four matched arms. Source/corpus identities,
the fixed experimental objective and reproduction commands live in
`experiments/chuck_loss_architect/`; full traces and weights stay outside Git.

## 2026-10-05 — Pin the canonical C Chuck trajectory

`test_chuck_golden_vector` records 25 deterministic steps from unmodified
`b14dd3633bc25ac9d92b4d45e8bd17f48fa79fff` (`cc -O2 -std=gnu11 -pthread`,
GCC 13.3, Linux x86_64, no BLAS/SIMD). Each step checks both weights,
both Adam moments, global/per-parameter dampening, loss/macro EMA, loss
history and state counters. Rising/falling trends cross the ring boundary;
small gradients freeze the parameter at step 24 and step 25 preserves it.
Noise stays zero throughout, so the fixture is independent of RNG history.
Float checks reject non-finite values and allow `1e-7 + 2e-6 * abs(expected)`
for CPU rounding; counters and flags are exact.

Proof: changing the global brake multiplier from `NT_CHUCK_DAMP_DOWN` to
`NT_CHUCK_DAMP_UP` fails at step 8: weight 0 is 0.671265423 instead of
0.671881795, and global dampening is 1.02996993 instead of 0.97003001.
The mutant reports 50 passed / 1 failed; the source was restored byte-for-byte
before final builds. Scalar and SIMD core suites pass 51/51. Full
`make -j4 test BLAS_FLAGS= BLAS_LIBS=` passes; `make simd` followed by
`NT_SIMD_THREADS=2 ./notorch_test_simd` passes. `make test_js` passes its
model-free gates; WASM end-to-end reports SKIPPED because no GGUF was supplied.

Replace the conformance TODO and stale whole-optimizer sync claims in C,
the Yent example and JS documentation. JS uses Number intermediates and
Gaussian `Math.random` noise; C uses float intermediates and uniform xorshift
noise. Optimizer arithmetic is unchanged.

## 2026-09-29 — A four-row training tail still gets the vector kernel

JOVOVICH's 16-token batches split into 6/6/4 rows on the SIMD path. The last
four rows of every output tile fell back to scalar multiplication, including
the frozen 151936 × 896 vocabulary head and its input-gradient projection.
More threads did not remove that tail. The packed A/B panels already contain
zero padding, so an incomplete tile now stages its valid C rectangle in a
zeroed 6 × 16 temporary, calls the existing FMA microkernel, and copies only
the valid rectangle back. Full tiles, packing, thread partitioning, and the
training batch/update schedule are unchanged.

Proof: `make test_simd_tails` runs 8,000 cases at each of 1/2/4/8 threads, covering
all row/column tail sizes, NN/NT/TN/TT, padded leading dimensions, alpha/beta,
beta-zero NaN inputs, and packing-panel boundaries. Every result matches an
ordered `fmaf` reference bitwise; independent double-reference maximum absolute
error is 4.26e-6 within the reduction-length bound. Input/output canaries hold.
ASan/UBSan pass at all four thread counts with leak detection disabled because
LeakSanitizer cannot inspect this environment. Two deliberate scratch defects
go red: omitting the last valid row fails numerically; copying all six rows
overwrites an output canary. The original scalar-tail implementation passes
the numerical bounds but has different rounding from ordered FMA.

The native SIMD autograd suite passes 50/50 tests; the vocabulary-head loss
check reports finite logits and CE 10.379384. The existing large-shape
`test_simd_correctness` gate reports the same nine relative-error failures on
both the original and patched headers, with the same displayed worst relative
errors for those cases. Its cancellation-sensitive threshold remains unchanged;
`make test_simd` therefore still exits at that pre-existing gate. The loss
check was also run directly after that exit.

Bounded benchmark: F32 synthetic frozen-head `nt_seq_linear` forward and its
input-gradient backward with unit upstream gradients, T=16, E=896, V=151936,
Intel Xeon Platinum 8573C,
8-core CPU quota, `cc -O2 -std=gnu11 -march=native -DUSE_SIMD`, four SIMD
threads. Both sides were rebuilt against the same 57ed1a1 source with the
original or patched SIMD header. Each process warms once, then measures twice.
The paired runs overlapped two independent training jobs, each configured for
four threads. Projection timings were measured under this shared load.

| Pair / batch | Before ms/token | After ms/token | Before peak RSS KiB | After peak RSS KiB |
| --- | ---: | ---: | ---: | ---: |
| 1 / 16 | 67.83 | 29.86 | 552520 | 552628 |
| 2 / 16 | 99.78 | 32.49 | 552516 | 552516 |
| full-tile control / 48 | 14.06 | 12.74 | 619304 | 619300 |

`make bench/bench_simd_tails` followed by
`NT_SIMD_THREADS=4 ./bench/bench_simd_tails 16` reproduces the measured workload
and reports each forward/backward time plus peak RSS. The batch-16 full-tensor
comparison checks 2,430,976 logits: maximum absolute change 4.54e-9, relative
L2 3.28e-7, all 16 argmax IDs unchanged. All 14,336 input-gradient elements are
bit-identical. Moving scalar tails to FMA changes rounding by the amounts above.

## 2026-09-28 — Qwen keeps the last tab with the word

JOVOVICH's real Makefile review exposed a Qwen pre-tokenizer boundary error:
`Makefile:2: \tcc` produced `7018,638` for the space, tab and `cc`, where the
reference produces `220,63517`. The Qwen branch counted only spaces, so it
merged a mixed whitespace prefix before the word could claim its final tab.
It now counts the whitespace run, consumes through its last newline when one
is present, and otherwise leaves its final character with the following word.
Trailing space/tab runs stay a complete piece. The existing non-whitespace scan
is preserved; changing it also splits legitimate punctuation/newline tokens.

Proof: the synthetic fixture in `tests/test_smollm_tokenizer.c` has a tempting
tab-word merge. With the old implementation two of 92 checks fail; with this
change all 92 pass. SmolLM and GPT-2 fixtures still pass. The external tokenizer
gate also gains the actual mixed Makefile prefix. Against llama.cpp `680a036`,
`notorch -T` and `llama-completion -n 0 --verbose-prompt` agree on all IDs for
the gate's nine texts plus nine focused space/tab/newline cases, using the same
Qwen2.5-Coder-0.5B-Instruct Q8_0 GGUF (SHA-256
`e1a77721fa97d412f121878223eec81fb4ae6f271e18f922d746711f67b344d1`).
`harness/test_tokenizer.sh` against `llama-tokenize` also passes all nine checks.
The full 400-token ChatML review prompt now agrees at every position, including
the two formerly different IDs. At temperature zero, the base GGUF and a
locally merged output-head GGUF each produce byte-identical review continuations
in the two engines. Both still miss the review concern: tokenizer parity fixes
the input, not the model's judgment. No weights or numerical kernels changed.

## 2026-09-28 — The wide-body gate holds on every device, not only on an A40

Review finding on #145, confirmed: the 12288-wide gate required every CUDA device to load the body, while on a device whose opt-in shared memory is only 48 KB `norm_width_ok` refuses it at load, which is the decoder's correct behavior, and `make check_cuda_decode` would go red there. The test now reads the device's limit (`device_norm_width`, the same rule as `norm_width_ok`) and holds the rule on both sides of it: a body within the limit loads, prefills and decodes with the CPU's argmax at every step, and a body beyond it is refused at load. It runs three widths: 12288; the widest multiple of 32 within the device's limit, which must run, so a regression that refuses valid widths goes red on every device, a 48 KB one included (12256 there); and the first multiple of 32 past the limit, which must be refused (the second review finding, on this change).

On an A40 (limit 25343 floats per row) the gate passes with 253 checks: 12288 and 25312 run, 25344 is refused. With `norm_width_ok` made to accept every width it fails three checks: 25344 is no longer refused, and 12288 no longer runs, because without the opt-in the launch above 48 KB is rejected. With it made to refuse every width above 48 KB it fails two: 12288 and 25312 are no longer loaded.


## 2026-09-28 — The CUDA decoder runs every width it accepts, and a cache-only call allocates no logits

Two findings of the automated review of #144, both confirmed. `k_rmsnorm` staged `dim` floats of dynamic shared memory next to a static float for `inv`, and the loaders accepted any embedding width up to 12288. At exactly 12288 that is 48 KB plus 4 bytes, past the default per-block limit: a 12288-wide body loaded, and its first forward failed at the RMSNorm launch with `invalid argument`. `inv` now lives in the dynamic buffer at `xs[dim]`, the launch asks for `dim + 1` floats, and `norm_width_ok` accepts a width when it fits the default 48 KB or, beyond that, the device's opt-in limit (`cudaDevAttrMaxSharedMemoryPerBlockOptin`), which it then enables for the kernel; anything wider is refused at load. The arithmetic is unchanged. Second, `cuda_rows` grew the logits buffer for `head_rows` rows even when the caller passed `logits == NULL` and asked for the cache alone; it now grows it for none. That change has no test of its own: it is one argument, and a cache-only call behaves the same apart from the memory it no longer takes.

Gate: `tests/test_cuda_decode.c` writes a gemma3 body 12288 wide (one head of 32, FF 32, one layer) and requires that the GPU loads it, prefills and decodes it, and matches the CPU's argmax at every step. On an A40 (driver 570.195.03, opt-in limit above 48 KB) it passes with the change, 247 checks; with the `cuda_decode.cu` of `7a4b97d` it fails on those two checks, the forward stopping at `cuda: invalid argument` on the RMSNorm launch. compute-sanitizer memcheck, racecheck, initcheck and synccheck report 0 errors; `test_multi_decode` passes its 753 checks.


## 2026-09-28 — The llama and gemma3 decoders on an NVIDIA GPU

`harness/cuda_decode.cu` implements the `llama` family (llama, mistral3, qwen2, qwen3) and
`gemma3` a second time, for NVIDIA GPUs, as `nt_arch_llama_cuda` and `nt_arch_gemma3_cuda`;
`nt_cuda_arch_for(cpu_family)` returns the twin. It builds into its own archive,
`libnotorch_cuda.a`, so the CPU archives keep no CUDA dependency. A model loads through the
CPU family's own loader and what that loader parsed is uploaded, Q8_0 matrices still
packed; the llama and gemma3 structs moved unchanged into `harness/arch_models.h` so the
upload reads the loaders' output instead of a copy of their logic. `forward`,
`forward_residual` and `forward_multi` run over rows that each name their cache and
position, as the CPU forwards do, and keep their contracts: the residual callback runs on
the host between layers on a copy of the rows, which is copied back, and refusals leave the
logits unwritten. `nt_arch` gains two optional members, `kv_new` and `kv_free`, for a family
whose cache does not live in host memory; the CUDA caches live on the device, and a host
cache handed to a CUDA forward is refused with `NT_E_CACHE` instead of being read as a
device address.

Arithmetic. The Q8_0 matmul keeps the order of the CPU `NT_NO_I8` kernel
(`nt_q8_0_row_dot`): lane = position in a block, `d·w` then a fused add in block order,
the 32 partial sums folded in the AVX2 tree, and the sequential retry when the fold
overflows. Attention's q·k keeps `dot_f32`'s fold, RMSNorm and softmax sum sequentially,
and the RoPE cosines and sines are tabulated on the host with the CPU forward's own
expressions and libm. Every reduction has a fixed order and no atomics, so a run repeats
itself bit for bit and a row's result does not depend on the other rows in its call.
`expf`, `tanhf` and where the compiler fuses a product still differ from the CPU in the
last bit.

Kernel. One warp per output row, eight rows to a block of 256 threads. The block stages X
in shared memory, 16 KB per pass, so eight warps do not each read it from L2; a row whose
length is a multiple of eight Q8_0 blocks is read as seventeen 16-byte words per eight
blocks into a buffer of the warp while the previous eight are multiplied, other rows one
byte per lane with eight blocks loaded ahead. RMSNorm stages its row in shared memory
before the sequential sum. The first version (one byte per lane, X read from L2 by every
warp, the RMSNorm sum reading global memory) ran Qwen2.5-7B at 15.45 tok/s for one
sequence and 51.34 for eight; kernel timings on the 7B shapes put about 60 of its 65 ms per token
in the matmuls, the 18944 × 3584 FFN matrices at 174 GB/s and the 3584 × 18944 down
projection at 86 GB/s.

Measured on an NVIDIA A40 (driver 580.159.03, CUDA 12.4) under `NT_NO_I8=1`,
`make bench_cuda_decode` (the source of `bench_multi_decode`, built with `-DNT_CUDA`),
8-token prefill, 32 greedy steps; "8 together" is one `forward_multi` step for eight
sequences, whose rows were each identical to the single decode:

| body | one sequence, tok/s | 8 together, tok/s |
| --- | ---: | ---: |
| Qwen2.5-7B-Instruct Q8_0 | 25.19 | 124.43 |
| Gemma 3 4B IT Q8_0 | 38.09 | 215.28 |
| Qwen3-8B Q8_0 | 22.75 | 111.41 |

The same pod's CPU (Intel Xeon Gold 6342 under a quota of 7.65 CPUs, four QMV and four
attention workers, `bench_multi_decode`, 8 steps) runs Qwen2.5-7B at 3.10 tok/s for one
sequence and 4.05 for eight together; the GPU is 8.1 and 30.7 times that.

Gates. `make check_cuda_decode` (`tests/test_cuda_decode.c`), 243 checks:

- the device Q8_0 matmul equals `qmm` under `NT_NO_I8` bit for bit, 45 × 3584 (the vector
  path) and 45 × 3680 (the byte path), for 1, 3, 8 and 11 activation rows; a row whose
  partial sums overflow while the sequential sum is 0 comes out 0 on both;
- the three fixtures of `test_multi_decode` (moved into `tests/decode_fixtures.h`, which
  both tests include; `test_multi_decode` still passes its 753 checks), each prefilled and
  decoded greedily for three sequences, plain and with a per-row steering callback: every
  argmax agrees with the CPU, every logit is within 1e-4 of it (the largest difference is
  4.29e-6), a second GPU run repeats every logit bit for bit, and a multi-sequence step
  leaves every row the logits and the device cache of its single decode;
- the refusals: a cache shared by two rows, a token outside the vocabulary, a position
  beyond the cache, a callback without per-row users, a host cache in a multi-sequence step
  and in a prefill, a device cache of zero positions or beyond the RoPE table.

Each of eight mutations of `cuda_decode.cu` turns it red: the fold's 8 and 16 swapped, the
overflow retry removed, the sliding window ignored, every row reading row 0's position, the
callback's rows not copied back, the q/k norm skipped, the vector path reading its buffer
at a stride of 32 bytes instead of 34, the byte path reading row 0 of the staged X for every
row. `compute-sanitizer` reports 0 errors under memcheck (0 bytes leaked), racecheck,
initcheck and synccheck. `make test` passes on the Mac except `test_quantize`, which fails
the same way at `545e419`; on the pod it passes except `test_affinity`, which fails the same
way at `545e419` because the container sees 96 CPUs under a quota of 7.65.

Against llama.cpp `505b1ed15` running exact F32 dequantizations of the same weights,
through SUBLITERATUS's body audit (`audit_bodies.sh` with `AUDIT_DEVICE=cuda`: five chat
questions, forced logits over 64 greedy steps and a free greedy run) on the three Q8_0
bodies above: every forced argmax agrees, all 15 free runs equal the reference, and the
largest logit difference is 1.9e-4 on Qwen2.5-7B, 1.4e-4 on Qwen3-8B and 0.045 on
Gemma 3 4B. That audit ran on the first kernel; rerun on this one, the `dev` and `k04`
lines of all three bodies come out identical, free-run token ids included.

## 2026-09-28 — Every GGUF value type read in place, and an unknown one refused

`gguf_open` read and skipped only the metadata types 4 to 10 and 12. For uint8, int8,
uint16, int16 and int64 (types 0 to 3 and 11) `skip_value` returned without moving the
read position and nobody checked the return, so every later key, tensor info and offset
was parsed from the wrong bytes. `llama-gguf-split --merge` writes `split.no` and
`split.count` as uint16: Qwen2.5-7B-Instruct Q8_0, published in three parts and merged
with llama.cpp `505b1ed15`, loaded in llama.cpp and failed here with `V=32000` and all
196 layer matrices "missing". The helpers that rescan metadata for arrays share
`skip_value` and had the same blind spot.

`skip_value` now knows every type the format defines. `gguf_open` stores the small
integers widened in the union member of their signedness, keeps the file's type code in
`kv->type`, checks every read, and refuses a file with an undefined type or a short read
instead of continuing from a guess.

Gate: `tests/test_gguf_keys.c` writes a GGUF by hand, since the writer has no
small-integer keys, with one key of each of those types, a float64 and an array of
uint16 before an ordinary uint32 and an F32 tensor, and checks every value, the block
count after them, the tensor and its data; a second file with type 13 must be refused.
16 checks pass; against the previous `gguf.c` the first file fails to open ("truncated
before tensor data"). The merged Qwen2.5-7B now loads with `V=152064` and decodes on
polygon. `make test` passes in full there.

## 2026-09-28 — Several sequences in one decode step, each bit for bit its own

`nt_arch` gains `forward_multi`: one decode step for n independent sequences, row j
being `tokens[j]` at `pos[j]` of the sequence whose cache is `kvs[j]`. Each row's logits
and cache contents are exactly those of `forward_residual` on that sequence alone, while
every weight matrix is read once for all rows. A steering callback runs per row with the
row's own user pointer, n = 1 and its own position, so a consumer that steers each
sequence differently keeps doing so. `llama` (llama, mistral3, qwen2, qwen3) and `gemma3`
implement it. Both forwards now run over rows that each name their cache and position;
prefill and single decode pass one cache and consecutive positions, keep the block
callback, keep the attention threading gate (`n * (last + 1)` is the old
`n * (pos0 + n)`), and do the arithmetic they did before.

`nt_qmatmul` now also takes Q8_0 with float activations (`nt_q8_0_rows_n`), so NT_NO_I8
batches too. Every (row, vector) pair goes through `nt_q8_0_row_dot`, the body
`nt_q8_0_rows` now calls, including the scalar retry of an overflowing row; the batched
result is the single-vector result bit for bit.

Gates. `tests/test_multi_decode.c` writes small real GGUFs with Q8_0 matrices — qwen2
with attention biases, qwen3 with per-head q/k norms, gemma3 with five sliding layers
of window 4 — and for each, in the int8 and NT_NO_I8 paths, with the thread fan-out
forced on and off, plain and with a per-row steering callback, decodes three sequences
of different lengths alone and together: logits and caches equal after every step
(753 checks). It also checks that a shared cache, an out-of-vocabulary token, a
position beyond the cache and a callback without per-row users are refused with the
logits unwritten. Making attention read the first row's position for every row turns
the llama and gemma3 configurations red. `tests/test_q8_0_rows.c` adds the batched
Q8_0 kernel: n = 2..11 against per-vector matvec, threaded and not, bit-identical, and
an overflowing vector inside a batch retried like alone. `make test` passes in full on
polygon (gcc 13.3); on the intel Mac only `test_quantize`'s Q8_0 round trip fails, as
on untouched `main`.

Throughput, `tests/bench_multi_decode.c` (B sequences of 8 prompt tokens, then the same
greedy steps alone and together; every run reported identical logits). Both machines
were running other jobs, so these are ratios under load, not clean rates. Intel Mac,
i5-8257U, 4 threads, load 4.5 to 12: Qwen2.5-1.5B-Instruct Q8_0, int8, B = 8, 64 steps,
7.40 to 13.04 tokens/s; NT_NO_I8, 32 steps, B = 4 / 8 / 16: 7.21 to 11.90, 7.61 to
10.53, 7.16 to 11.32; Gemma 3 1B IT Q8_0, NT_NO_I8, B = 4 / 8: 10.86 to 16.75, 10.09 to
16.91. Polygon, i5-8500T, load 9.5: Qwen2.5-1.5B int8 B = 8, 1.63 to 7.54; Gemma 3 1B
NT_NO_I8 B = 8, 6.22 to 10.88. The float kernel limits the NT_NO_I8 gain: each vector
repeats the block's int8-to-float conversion and scale, which a shared dequantization
per block would remove without changing a bit.

## 2026-09-28 — Retry exceptional Q8_0 rows without changing ordinary SIMD sums

The review of #140 supplied a reproducible cancellation failure: two Q8_0
blocks at scale 1, weights +127 at position 0 and -127 at position 8, and
activations `0.6f * FLT_MAX / 127` make the new AVX2 partials overflow and
return NaN, while the sequential loop on this GCC build returns zero. Both
inputs and each product are finite. `nt_q8_0_rows` now retries a row in its
original scalar order only when the final SIMD sum is non-finite. Finite
SIMD results keep their exact previous bits and fold order; genuinely
non-finite scalar results remain non-finite.

The regression uses unit weights and `0.6f * FLT_MAX`, so each product is
exact even when a compiler contracts the scalar multiply-add. Seven rows
exercise overflow within a partial and overflow only at the final fold,
with fan-out enabled and disabled. Positive infinity and NaN each have a
separate check. The narrow AVX2 gate passes all 22 checks; the new fixture
linked to unchanged `0c7cc725acc7` fails the cancellation assertion (exit 1).
The no-AVX/no-FMA build also passes 22 checks. `make test BLAS_FLAGS=
BLAS_LIBS=` passes the complete C suite on this Linux x86_64 host. A separate
read-only reviewer caught the original fixture's scalar-FMA rounding
sensitivity before this unit-weight version was retained.

A direct-kernel timing probe compared unchanged `0c7cc725acc7` with the
finite-check retry on synthetic Q8_0 tensors and F32 activations: AMD EPYC
9V74 VM, GCC 13.3.0, `-O2 -mavx2 -mfma -mf16c`, one thread pinned to CPU 2.
Every allocated weight byte was touched, both kernels warmed for three calls,
and nine alternating-order rounds ran in one process. Per-round repetition
count was `max(3, min(20000, 200000000 / weight_bytes))`. Normal outputs were
bit-identical. These are kernel milliseconds, with process peak resident KiB
recorded at each shape, not a model-throughput measurement.

| rows × k | original ms | retry-check ms | peak resident KiB |
|---|---:|---:|---:|
| 64 × 32 | 0.00022815 | 0.00025653 | 640 |
| 1152 × 1152 | 0.08965318 | 0.09102640 | 1920 |
| 6912 × 1152 | 0.53726226 | 0.53880143 | 8824 |
| 1152 × 6912 | 0.52756365 | 0.53293022 | 8868 |
| 4096 × 4096 | 1.11021264 | 1.11145364 | 26276 |
| 32768 × 2048 | 4.38102667 | 4.54396400 | 78548 |

A separate two-row candidate reused activation loads while retaining every
row's 32 partials. It was rejected. The same host, flags, affinity, shapes,
warmup and nine-round protocol gave original→paired medians below; the
largest tensor contains 71,303,168 packed weight bytes. Its regression is
kept here rather than presenting the small-shape gains as a general speedup.

| rows × k | original ms | paired ms | peak resident KiB |
|---|---:|---:|---:|
| 64 × 32 | 0.00021378 | 0.00019889 | 768 |
| 1152 × 1152 | 0.08608804 | 0.07740238 | 1920 |
| 6912 × 1152 | 0.51720900 | 0.48153230 | 8828 |
| 1152 × 6912 | 0.49675678 | 0.45080026 | 8872 |
| 4096 × 4096 | 1.06442191 | 1.09314955 | 26280 |
| 32768 × 2048 | 4.44070933 | 10.39376167 | 78552 |

The [benchmark archive](bench/q8_0_followup.json) preserves both standalone C
probe sources with SHA256 and all 108 raw measurements. To replay a probe,
write its `experiments[].source` to a C file and compile with
`cc -O2 -mavx2 -mfma -mf16c probe.c -lm -o probe`, then run
`taskset -c 2 ./probe`. Its fixed warmup, shapes, repetitions and alternating
order are in that source. Repeating it on another machine produces a new
measurement; the archived samples retain this host's original values.

---

## 2026-09-28 — Q8_0 against float activations in 32 partial sums (AVX2+FMA)

`nt_q8_0_rows` is the kernel every Q8_0 weight goes through when a consumer
sets `NT_NO_I8` (quantized weights, float activations, no int8 quantization
of the activation). It was one scalar chain, `acc += d * w * x`, so each term
waited for the previous add. On AVX2+FMA the row is now carried in 32 partial
sums, one per position in the block (four 8-lane vectors): each term is the
same `d * w` product the scalar loop forms, added to its partial by a fused
multiply-add, and the partials are folded once per row, `(p0..7 + p8..15) +
(p16..23 + p24..31)` and then `nt_hsum256_ps`. The scalar loop stays under
`#else` for ARM and x86 without FMA; `nt_hsum256_ps` moved above the kernel
unchanged.

A different summation order moves the last bits. The new gate
`tests/test_q8_0_rows.c` holds it against a double accumulation normalised by
the magnitude sum, with ragged activations and outlier channels: worst
relative error at k = 6912 is 3.42e-7 for the new order against 1.54e-6 for
the scalar one (1.71e-7 against 1.45e-6 at k = 1152). It also checks the exact
bits of the documented order on AVX2+FMA, the exact scalar bits on x86 without
FMA (`X86_FLAGS=`), and bit-identical output with the thread fan-out forced on
and off. Folding the partials in another order fails the order check on every
shape; dropping the last block fails the distance check (0.78 at k = 32).

Measured on polygon (i5-8500T, 6 cores, gcc 13.3), SUBLITERATUS at `main`
built natively against this tree, Gemma 3 1B IT Q8_0 with `NT_NO_I8=1`, four
QMV and four attention workers, 128 greedy tokens of one prompt, while another
4-thread job ran: 104.1 s and 103.2 s with the scalar kernel, 29.7 s and
20.1 s with this one; the generated text is byte-identical on that prompt.
Other prompts and models can change at the last bit and therefore at a near
tie, so a consumer that treats `NT_NO_I8` as a recorded numerical mode pins
this commit as a new mode.

`make test` on the intel host (clang, macOS) passes every gate except
`test_quantize`'s Q8_0 round trip (2.081e-4 over its 2.067e-4 bound), which
fails identically on untouched `origin/main` there and passes on polygon; that
gate does not call this kernel. The stale comment in `nt_qmatvec` that still
described a 4M-element thread floor now points at the 64K default.

## 2026-09-27 — Isolate SmolLM Unicode numbers before byte-level BPE

The official `HuggingFaceTB/SmolLM2-360M-Instruct-GGUF` Q8_0 exposed a
pre-tokenizer defect: a Unicode/numeric ChatML probe produced 83 IDs instead
of llama.cpp's 84. At index 44, the old path merged a space with the first
UTF-8 byte of Arabic-Indic zero (16936 instead of 216, 164).

Only `tokenizer.ggml.pre=smollm` now isolates each Unicode number before the
existing byte-level splitter. Its 137 inclusive ranges cover category N
(Nd, Nl and No), extracted from the generated Unicode table in reference
llama.cpp `2145525a4081d66ff1a87cf43ef809f95a85ac0c`. UTF-8 reads are bounded;
invalid sequences remain bytes. This is the individual-number stage declared
by SmolLM's tokenizer, not a replacement for every family's regex. Qwen,
default byte-level, SentencePiece and decoder arithmetic are unchanged.

Proof: `make check_smollm_tokenizer BLAS_FLAGS= BLAS_LIBS=` passes 89 checks
using a generated GGUF with deliberately available forbidden merges. It covers
Arabic, Devanagari, fullwidth and supplementary-plane decimal digits, Roman
numerals, superscripts, fractions, adjacent numbers, whitespace boundaries,
capacity limits, malformed UTF-8, and unchanged Qwen/default behavior. Linking
the same gate with the previous tokenizer fails 33 checks. ASan/UBSan on the
tokenizer and test also passes 89 checks (`detect_leaks=0`).

`make test harness BLAS_FLAGS= BLAS_LIBS=` passes the full C suite and compiles
all registered families. Its first attempt stopped at a restored local
`test_vision` ELF lacking execute permission; after restoring that generated
binary's executable bit, the complete rerun passes.

An independent pinned llama.cpp tokenizer comparison on the official 360M file
(revision `593b5a2e04c8f3e4ee880263f93e0bd2901ad47f`, SHA-256
`48ab3034d0dd401fbc721eb1df3217902fee7dab9078992d66431f09b7750201`)
now matches all five actual CLI templates exactly: development 40 IDs,
Unicode/numeric 84, leading-space user 41, teacher-forced answer 49, and
mixed Nd/Nl/No 64. The old failing 83-ID result is preserved separately.

---

## 2026-09-26 — Preserve SentencePiece USER_DEFINED whitespace before escaping

The real Gemma tokenizer oracle found a concrete defect after the decoder gates:
three of six ordinary-text cases diverged on repeated spaces, code indentation
and Unicode text containing space runs. Gemma stores these runs as literal
USER_DEFINED tokens (for example IDs 139/140 are three/four spaces, type 4).
The old SentencePiece early return skipped the added-token splitter, escaped
spaces to `▁`, and consequently could not produce those IDs.

All tokenizer schemes now pass through the existing longest-first USER_DEFINED
split before their own encoding. SentencePiece fragments retain their declared
prefix policy, and the outer sequence adds BOS once. `bpe_encode_raw` uses the
same literal-token handling with BOS and dummy prefix disabled. Byte-level BPE
still uses its existing fragment encoder.

Proof: **6/6** real-model tokenizer cases match the unchanged pinned llama.cpp
oracle exactly (empty, repeated spaces, code indentation, Russian/Hebrew/French,
Unicode spaces and punctuation). The two chat-template probes remain identical:
development **19/19 IDs**, Unicode **28/28 IDs**. The independent comparison is
recorded in `SUBLITERATUS/runs/gemma3-tokenizer-validation.json`. The generated
Gemma gate now passes **42 checks**; linking those tests with the previous
`bpe.c` fails all **3** new whitespace assertions. ASan/UBSan on the architecture,
tokenizer and tests passes 42 checks with LSAN disabled. Residual remains 19/19.
After the fix, `make test harness BLAS_FLAGS= BLAS_LIBS=` passes the full C suite
and rebuilds every registered architecture.

---

## 2026-09-26 — Gemma 3 decoder and literal tokenizer spans

`nt_arch_gemma3` implements the text decoder in a separate packed-weight family.
It follows `llama.cpp` revision `2145525a4081d66ff1a87cf43ef809f95a85ac0c`,
`src/models/gemma3.cpp`, and the converter's norm shift in `conversion/gemma.py`:
scaled embeddings, independent head width, QK norms, local/global NEOX RoPE,
sliding attention, GELU, post-attention and post-FFN norms, and tied/untied output.
The residual callback runs after the complete block and propagates errors before
writing logits. Llama-style saved FFN-down residual biases are refused because
Gemma's post-FFN norm makes them a different operation. Tensor shapes, partial
rotary dimensions and unsupported scaling/pattern metadata are checked at load.
The GGUF metadata cache retains array type markers so an array pattern cannot
masquerade as an absent scalar key.

`bpe_encode` now honors `tokenizer.ggml.add_space_prefix`; `bpe_encode_raw` handles
literal spans with no BOS or dummy prefix, using an immutable per-call view. An
empty SentencePiece span is handled before its merge loop. This is needed for
Gemma chat assembled from special-token IDs with exactly one BOS.

Proof on Linux x86_64: `make check_gemma3 BLAS_FLAGS= BLAS_LIBS=` passes **39 checks**.
Its generated F32 fixture has width 4, two heads of width 4, KV 1, FFN 8, vocabulary
5, six layers and five positions with a two-token window. Independent scalar-double
golden residuals at every layer cover the window boundary and the sixth global
layer. The gate also checks prefill/decode, plain/NULL/observation equality,
mutation, error propagation, untouched logits, restart, malformed norms and
metadata, unsupported saved bias, explicit RoPE scaling `none`, and raw/normal
SentencePiece BOS/prefix/empty-input behavior. A temporary source with the local
window shifted by one token fails **4 checks**; the restored code passes.
AddressSanitizer/UBSan on the architecture, tokenizer and test pass all 39 checks
against the ordinary core archive (`detect_leaks=0`, the workspace's LSAN limit).
`make test BLAS_FLAGS= BLAS_LIBS=` passes the full suite including residual's 19
checks; `make harness BLAS_FLAGS= BLAS_LIBS=` compiles every registered family.
The existing tokenizer script reports **SKIPPED** because its `llama-tokenize`
executable is not installed; the independent model oracle is recorded below.

Real-model numerical boundary: `ggml-org/gemma-3-270m-it-GGUF`, revision
`e7647be17ae1108f2f605ed061ca0608b171afff`, Q8_0 file SHA-256
`0ef57d2c838458a1952664260dcba38e5bdda37494f3af732f06e4add24068e3`
(291,545,600 bytes). The CPU reference is the llama.cpp revision above, two
threads, F32 KV, flash attention disabled, prefill chunks 128, vocabulary 262144.
To isolate decoder arithmetic from activation quantization, the reference reads
an exact F32 dequantization of those Q8_0 tensors (SHA-256
`0ea31103405fd1bf2e1ca430661dd2fa133c4eeef18b4ff46bea490511bc44cc`). Notorch
keeps the original packed Q8_0 file and uses explicit `NT_NO_I8=1`; no default
kernel behavior has changed. Each logit comparison consumes the reference's
previous token, while the separate free greedy run restarts KV and chooses its
own tokens. All prompt token IDs match. The independent helpers are
`SUBLITERATUS/runs/gemma3_reference.cpp` and `gemma3_notorch_dump.c`; commands,
source hashes and per-case results are in that project's
`runs/gemma3-numerical-comparison.json`.

| case | compared steps | max absolute logit error | logit RMSE | minimum cosine |
|---|---:|---:|---:|---:|
| development | 32 | 0.0394268 | 0.00609485 | 0.999998707 |
| Unicode | 30 | 0.0324211 | 0.00548215 | 0.999999852 |
| prompt prefix 511 | 8 | 0.0491867 | 0.00976201 | 0.999999596 |
| prompt prefix 512 | 8 | 0.0503492 | 0.00979952 | 0.999999625 |
| prompt prefix 513 | 8 | 0.0503492 | 0.00827250 | 0.999999625 |

Teacher-forced argmax and free greedy continuation both agree on **86/86 tokens**.
The window probes cross Gemma's real 512-token local-attention boundary. This is
numerical agreement under the stated activation mode, not bit-identical logits.
The default int8-activation path was also measured against llama.cpp's packed
Q8_0 path on the development case: max error **2.48464**, RMSE **0.424155**,
minimum cosine **0.994569**, teacher-forced argmax **30/32**, and a different
free greedy continuation. Disabling notorch int8 activations while retaining a
packed reference still gives max error 1.8334 and 29/32 argmax; the comparison
must name both activation modes. The F32/F32 isolation also yields 32/32 greedy
agreement. Research runs therefore declare `NT_NO_I8=1` explicitly and use the
float-activation parity boundary above.

---

## 2026-09-26 — Widen the residual fixture element count before multiplication

CodeQL on PR #136 reported "Multiplication result converted to larger type" at the
fixture's call to `gguf_write_tensor_f32`: two `int` dimensions were multiplied
before conversion to the writer's `uint64_t` count. Both operands are now widened
before multiplication. This is confined to `tests/test_residual.c`.

On merged main `942540e`, `make check_residual BLAS_FLAGS= BLAS_LIBS=` passes all
19 checks and `make test BLAS_FLAGS= BLAS_LIBS=` passes the full suite. GitHub's
CodeQL result is checked on the follow-up PR after publication.

---

## 2026-09-26 — Optional residual observation and intervention for the llama/Qwen family

`nt_arch.forward_residual` adds a call-scoped callback after each complete decoder
layer. It receives the layer, absolute token positions and writable `[n,width]`
residual; it may observe or mutate in place. NULL preserves ordinary inference,
and a callback error propagates unchanged before logits are written. No callback
state is stored in the model. The remaining families leave this entry NULL;
Gemma4's initializer is now designated to make that optional field explicit.
Consumers must rebuild with the updated `nt_arch` header and archive.

The same family loads an optional `blk.L.ffn_down.bias` with exactly `embed`
elements. It adds the bias after the FFN residual sum and before the callback,
preserving the addition order of a live constant shift when exported to GGUF.
Existing files without this tensor retain their arithmetic.

Proof on the Linux x86_64 workspace: `make check_residual BLAS_FLAGS= BLAS_LIBS=`
reports **RESIDUAL_OK (19 checks)**. The generated F32 Qwen2 fixture has two
layers, width 4, FFN 8, vocabulary 5, GQA 2:1, QKV biases and tied embeddings.
Checks cover NULL/observation byte parity, callback ordering and coordinates,
final residual-to-logit agreement, downstream mutation, live shift vs saved bias
byte equality, selected absolute positions across prefill/decode, error propagation
with untouched logits, ordinary restart, collection without logits and malformed
bias rejection. `make test` includes this gate. The normal build autodetected BLAS
but this workspace lacks `cblas.h`; the overrides use the existing C fallback.

Red hand: compiling a temporary copy of `arch_llama.c` with the callback invocation
replaced by `rc = NT_OK` makes **8 checks fail**. The working source remains intact
and the restored gate passes. AddressSanitizer/UBSan on the changed architecture
and test also pass all 19 checks, linking the ordinary core archive. LeakSanitizer
cannot inspect `/proc` in this workspace and was disabled for that second run.

Integrated `origin/main` at `7ff7046` before committing: both Q5_0 AVX2 additions
and their measurement corrections remain intact. After integration,
`make check_residual harness BLAS_FLAGS= BLAS_LIBS=` rebuilt the library and full
multi-architecture harness and passed all 19 residual checks; rebuilt
`test_qmatmul` passed **46/46**, including the incoming Q5_0 kernels. The full
`make test BLAS_FLAGS= BLAS_LIBS=` suite also passed before this integration.

---

## 2026-09-26 — Q5_0's per-token arm, a ratio that was not one, and a polygon five commits behind

The last scalar arm in the tree. Written against its batched twin: the block reduces to
a scalar and the float add lands where the scalar loop puts it. Its guard wraps only
these two functions — checked before touching it, after yesterday's `#elif` took three
formats off x86 at once — so an `#elif` is safe here and nowhere near the other one.

    test_qmatmul, m=2048 k=4096 n=32
      per-token   20.4 -> 14.6 ms    1.40x
      dtype 6 outputs identical

Perturbing the -16 to -15 reads 40 passed, 6 failed; restoring it reads 46 of 46.

### Yesterday's ratio was wrong, and the correction is the point

The 09-26 Q5_0 entry reports the batched arm at "8.9 -> 5.2 ms, 2.30x -> 3.90x". The
5.2 was one sample and an outlier — three consecutive runs read 9.1, 9.1, 9.6. Worse,
2.30x and 3.90x compare the batched arm against the **per-token** arm inside a single
run. That ratio moves whenever either side moves, and the per-token side had not been
written yet, so most of the "improvement" was the denominator getting slower relative
to nothing at all.

Both commits built and measured back to back, which is what should have happened first:

    before both Q5_0 arms    per-token 20.4 ms    batched 10.0 ms
    after                              14.6                 8.7
                                       1.40x                1.15x

The batched arm is worth **1.15x**. The earlier entry is corrected in place rather than
left to be read as a win. Same error the 09-19 measurement-floor entry warns about,
wearing a different coat: a number that moved for a reason other than the change.

### The polygon was five commits behind

`test_reference` on mamba came back SKIPPED with the marker text the 09-25 repair had
replaced. The repair was in main and on neo; the polygon never got it, because every
sync this week was `scp notorch.c` and nothing else. It sat on `7ea4dc6` while main was
at `62ecdcc` — the gate repair, both Q8_0 arms and Q5_0's batched arm all absent.

So every gate result reported from that machine since 09-25 was taken against a stale
harness. Re-run on a synced tree they all hold — 46/46, 50/50, mamba 0 identical /
3 tie-break / 0 diverged, gemma-4 Q8_0 2/1/0, Qwen3-4B 1/2/0, Qwen3-30B-A3B 3/0/0 —
but they held by luck. One file copied is not a sync. The polygon gets
`git merge --ff-only` before anything is measured on it from here.

Gates, on a synced polygon: notorch_test 50/50 and 73/73, test_qmatmul 46/46 on both
machines and falsified, `NOTORCH_REFERENCE_OK` 0 diverged on four bodies, `JANUS_OK`,
`RESONANCE_OK`, `NOTORCH_PARITY_OK (6 checks)`, `NOTORCH_REPEAT_OK (3 checks)`,
`NOTORCH_CONSUMER_OK (3 checks)`.

**Every packed format now has both x86 arms** — Q4_0, Q4_K, Q5_0, Q6_K, Q8_0, each pair
bit-identical and each gate falsified. Ten kernels, five gates proven able to fail.

---

## 2026-09-26 — Q5_0, the last format with no x86 kernel, and an #elif that took three off at once

Q5_0 was the last packed format with no AVX2 arm anywhere. Its block is 22 bytes: an
f16 scale, a 32-bit mask carrying every value's fifth bit, and sixteen nibble bytes.
The value is `d * (q - 16)` with q in [0,31], so the weight stays unsigned and maddubs
takes it directly — and the -16 lifts out against the per-block activation sum the same
way Q4_0's -8 does, which the scalar arm already relied on.

The mask's low sixteen bits belong to elements 0..15 and the high sixteen to 16..31,
which is exactly how the nibbles split, so both halves go into the two lanes of one ymm
in that order. Spreading one bit per byte is each mask byte broadcast across eight
lanes, an and against a per-lane bit selector, and a compare — against thirty-two
shifts in the scalar loop.

    test_qmatmul, m=2048 k=4096 n=32
      batched against per-token   8.9 -> 5.2 ms    2.30x -> 3.90x
      dtype 6 outputs identical

**Corrected 2026-09-26: the 5.2 ms was an outlier and the 3.90x is not a speedup.**
Three consecutive runs of the same binary read 9.1, 9.1, 9.6. And the ratio compares
the batched arm against the per-token one inside one run, which moves whenever either
side moves — the honest figure is batched against batched, before and after, and it is
1.15x. See the entry above.

**The gate is alive:** changing the -16 to -15 reads 40 passed, 6 failed; restoring it
reads 46 of 46. Fourth dead gate turned live in three days, after test_qmatmul for
dtype 2 and dtype 8 and test_reference for mamba.

### The mistake worth recording

The first attempt hung the new arm off the outer guard as
`#elif defined(__ARM_NEON)`. That guard opens at what is now `notorch.c:8122` and does
not close until 8762, and inside it live the NEON **and** scalar implementations of
Q5_0, Q8_0 **and** Q6_K. Turning it into an `#elif` took all three off x86 in one
stroke; the polygon said so immediately —
`error: 'nt_q8_0_rows_i8n' undeclared`, `'nt_q6_k_rows_i8n' undeclared`. Neo had
compiled it clean, because neo never enters that branch at all.

So the arm sits **inside** the non-NEON branch, in front of the scalar Q5_0 it replaces,
with its own local `#if`. And the edit that places it now checks the directive balance
before it writes the file — three attempts were lost to a `#endif` that closed the
wrong scope while an earlier substitution had silently not applied.

### What is not claimed

There is no Q5_0 GGUF on either machine. The kernel figure above is from
`test_qmatmul`; **no end-to-end number is claimed for this format, because none was
measured.** When a Q5_0 body arrives it goes in the README table with the rest.

Gates: notorch_test 50/50 and 73/73, test_qmatmul 46/46 on both machines and falsified,
`NOTORCH_REFERENCE_OK` 0 diverged on gemma-4 Q8_0, Qwen3-4B, Qwen3-30B-A3B and
mamba-130m, `JANUS_OK`, `RESONANCE_OK`, `NOTORCH_PARITY_OK (6 checks)`,
`NOTORCH_REPEAT_OK (3 checks)`, `NOTORCH_CONSUMER_OK (3 checks)`.

**Every packed format now has an x86 arm.** Q4_0, Q4_K, Q6_K and Q8_0 have both;
Q5_0 has the batched one and keeps the scalar per-token, which is the shape the
one-arm-at-a-time rule leaves behind and the next thing to finish.

Still open: gemma-4 at Q4_0 emits id 108 where the reference emits 106, nine
hypotheses down.

---

## 2026-09-25 — Q8_0's other arm, and a decode that turns out to be finished

The per-token Q8_0 arm was the last scalar one for this format. Written against its
batched twin rather than beside it, which is the whole point of having done them one at
a time: the gate compared something new to something proven, and it passed first try.

Both arms now reduce the block to a scalar and then do `acc += d_w * da[b] * s`, which
is character for character what the scalar loop below them does. `nt_q8_0_dot32` moved
up to sit above its first use and is shared, so the two cannot drift.

    test_qmatmul, m=2048 k=4096 n=32
      per-token   9.6 -> 5.7 ms    1.68x
      batched                4.7   (unchanged)
      dtype 8 outputs identical

    gemma-4-E4B Q8_0, six threads, three passes, 7.57 GiB resident
      prefill  12.9, 14.3, 14.3  ->  13.1, 14.6, 14.6
      decode    5.0,  5.0,  5.0  ->   5.3,  5.3,  5.3     1.06x

**The gate is alive:** perturbing the scale by 1.0000001f in the new arm reads 42
passed, 4 failed; restoring it reads 46 of 46.

### A 1.68x kernel bought 6% of decode, and that is the finding

Not a disappointment — an answer. Q8_0 decode reads every weight once per token: 7.57
GiB resident at 5.3 t/s is **40 GB/s**, which is above what this machine's DRAM
delivers. The format is two bytes per value where Q4_K is half of one, so decode here
is bound by the memory bus and not by the kernel, and no further arithmetic will move
it. llama.cpp reads 5.80 on the same file — 1.09x — and that is not a gap, it is the
same wall seen from the other side.

Prefill is where the arm paid: 8.9 to 14.6 t/s across the two commits, 1.64x, against
the reference's 34.35. Still 2.35x behind, down from 3.86x this morning.

Gates: notorch_test 50/50 and 73/73, test_qmatmul 46/46 on both machines and falsified,
`NOTORCH_REFERENCE_OK` 0 diverged on gemma-4 Q8_0, Qwen3-4B, Qwen3-30B-A3B and
mamba-130m, `JANUS_OK`, `RESONANCE_OK`, `NOTORCH_PARITY_OK (6 checks)`,
`NOTORCH_REPEAT_OK (3 checks)`, `NOTORCH_CONSUMER_OK (3 checks)`.

Still open: Q5_0 has no x86 arm at all, and gemma-4 at Q4_0 still emits id 108 where
the reference emits 106.

---

## 2026-09-25 — Q8_0's batched arm, and the two ULP that were an accumulation order all along

Q8_0 and Q5_0 were the last two formats with no AVX2 kernel anywhere — neither arm,
on either machine. `grep q8_0 notorch.c | grep -i 'avx\|mm256'` returned nothing. The
cost was visible in the table published this morning: gemma-4-E4B at Q8_0 was 3.86x
behind llama.cpp on prefill, the worst number there, and its feed-forward ran at
**6.4 GMAC/s per core against Q4_K's 18** — three times slower for arithmetic that is
strictly simpler, no nibble unpack and no sub-block scales.

### The first attempt, and nine roads closed

Writing both arms at once produced a pair that disagreed by two ULP, and
`test_qmatmul` failed 42 of 46 — correctly. An exact f64 reference sat **between**
them: per-token off by +8.55e-06, batched by -6.71e-06, both arithmetically sound.
Nine hypotheses went down with evidence:

    sign_epi8 on a weight of -128     exact, standalone probe
    quantised activation and da       byte-identical in both paths
    per-block integer sums si         identical in all eight blocks
    the thread pool                   fails the same at 1 thread and pool off
    a one-element array accumulator   does not change the bits
    forbidding FMA contraction        changed nothing, not one bit
    hoisting sign(w,w) out of the tile no change, verified in isolation
    the NT_QMV_ASUM_MAX ceiling       128 blocks against a limit of 2048
    llama.cpp's own shape             arithmetically identical to mine

That last one is worth keeping. `ggml_vec_dot_q8_0_q8_0`
(`ggml/src/ggml-cpu/arch/x86/quants.c:1308`) uses the same |w| against a*sign(w)
identity, the same `madd_epi16(ones, ...)` reduction, and even `_mm256_add_ps` of an
`_mm256_mul_ps` rather than an fmadd. It also asserts `nrc == 1`: **there is no batched
Q8_0 in their AVX2 at all**, so they never have two arms to reconcile. That gate is
ours, not theirs.

### What it actually was

`notorch.c:8514`, the scalar batched arm: `acc[j] += d * da[...] * (float)s`. A scalar
running sum, block by block, left to right. My vector accumulator drained once per row
summed the same contributions in a different order — and Q8_0's block covers 32 values
where the Q*_K family covers 256, so k=4096 is **128 accumulation steps rather than
16**. The order matters four times as much here as anywhere the pattern had been used
before. No amount of forcing or forbidding contraction could have reached it.

So the new arm reduces `si` to a scalar inside the block and leaves the float add
exactly where the scalar arm puts it.

### One arm at a time

Only the batched arm is vectorised. The per-token one stays scalar on purpose: with
both sides new, a disagreement says nothing about which is wrong — which is precisely
how the first attempt burned a day. Now the gate compares something new against
something proven, and a failure names one function.

    test_qmatmul, m=2048 k=4096 n=32
      batched against per-token   8.8 -> 4.7 ms    2.07x, outputs identical

    gemma-4-E4B Q8_0, six threads, three passes in one process, 7.57 GiB resident
      prefill  8.4, 8.9, 8.9  ->  12.9, 14.3, 14.3 t/s      1.61x
      decode   5.0, 5.0, 5.1  ->   5.1,  5.1,  5.1          unchanged

Decode is untouched because n=1 goes to the per-token arm, which is still the scalar
loop. That is the next piece, and it now has a proven partner to be checked against.

**The gate is alive, and that was checked.** Changing `sign(a, w)` to `sign(a, a)` in
the new arm reads 42 passed, 4 failed; restoring it reads 46 of 46. Third dead gate
turned live in two days, after `test_qmatmul` for dtype 2 and `test_reference` for
mamba.

Gates: notorch_test 50/50 and 73/73, test_qmatmul 46/46 on both machines and falsified,
`NOTORCH_REFERENCE_OK` 0 diverged on gemma-4 Q8_0, Qwen3-4B, Qwen3-30B-A3B and
mamba-130m, `JANUS_OK` — Janus ships in Q8_0 and this is its path — `RESONANCE_OK`,
`NOTORCH_PARITY_OK (6 checks)`, `NOTORCH_REPEAT_OK (3 checks)`,
`NOTORCH_CONSUMER_OK (3 checks)`.

Still open: Q5_0 has no arm either, the Q8_0 per-token arm is still scalar, and
gemma-4 at Q4_0 still emits id 108 where the reference emits 106.

---

## 2026-09-25 — the review was right three times, and the repair found two things the first pass missed

The Codex connector raised three P2 findings on PR #130. All three hold against the
tree, and all three cite rules this repository wrote for itself:

1. **`AGENTS.md:41-43`, compare like with like.** The 11.6 t/s the README carried was
   taken on a 53-token prompt (`NOTORCHLOG.md:1341, 1628`); the new figure is a
   61-token one. Calling that the same command and deriving 2.6x compares unlike
   workloads.
2. **`AGENTS.md:107-112`, no throughput number without the memory state beside it.**
   That rule exists because a published figure and three explanations built on it had
   to be withdrawn when the difference turned out to be 1.2 GB of free memory. Six
   figures went out with no residency at all.
3. **`AGENTS.md:38-40`, repeated measurements are part of a number's coordinates.**
   Four of the six rows were single samples, and a 1.10x conclusion was drawn from
   them.

`./notorch -r N` has printed residency before every run since it was written
(`harness/main.c:465`) — exactly what the third and second findings ask for. The
command was there; it was not used.

### Redone

Three passes in one process, median reported, residency on every row, both sides on
the same 61-token prompt. And the baseline rebuilt rather than quoted: `git archive
30651c9`, the commit whose README carried the 11.6, run here on the 61-token prompt:

    30651c9   prefill 11.2, 11.3, 11.1    decode 5.9, 5.9, 5.7    resident 2.38 GiB
    main      prefill 30.1, 30.1, 30.1    decode 10.0, 10.0, 10.0 resident 2.38 GiB

**2.67x on prefill, 1.71x on decode**, measured against the same binary on the same
prompt. The old 53-token figure was worth 11.6 against this 11.2, so the prompt length
was worth three percent rather than an order — but that is a thing discovered by
checking, not a reason the check was unnecessary.

### Two things the single-sample pass had hidden

**mamba decodes nothing on the long prompt.** Greedy, three passes out of three, it
emits its stop token immediately: `<|endoftext|>` is id 0 in that file and is also its
BOS. The 50.9 t/s published yesterday came from temperature 0.8 runs that happened not
to hit it. Not a defect — three greedy passes in one process produce byte-identical
ids and `test_repeat` reads `NOTORCH_REPEAT_OK` — but the number was an accident, and
the table now says so and measures the decode on a five-token prompt instead, with its
42.2 / 51.8 / 81.6 swing printed rather than averaged away.

**The ratios moved.** With medians instead of single samples: decode 1.09x to 1.14x
rather than 1.10x to 1.20x; prefill 1.25x on the mixture, 1.59x and 1.66x on the dense
Q4_K bodies, 2.00x on Q4_0, 3.86x on Q8_0 and 4.30x on mamba. The headline survives —
Q8_0 and mamba are the two worst and the two that matter next — but not one of the six
numbers it was built on was the same.

No code. `README.md` and this entry.

---

## 2026-09-25 — the README table was half the truth and two years old in dog years

`## run a model` claimed Qwen3-4B Q4_K_M at 11.6 t/s of prefill against llama.cpp's
49.63. Both numbers were honest when written. Today the same machine, the same file
and the same command read **29.9** against **47.72** — so the README was understating
its own work by 2.6x while overstating the reference, and "wait for the fucking
parity" was sitting under a table that no longer said what the gap was.

Rewritten from measurements taken today, all six files, both sides, six threads, a
61-token prompt and 24 generated, `llama-bench -p 61 -n 24` against `./notorch -q -n
24`, on the polygon:

    file                    gate                      ours      llama.cpp
    Qwen3-4B      Q4_K_M    1 identical, 2 tie-break  29.9/10.0  47.72/11.12
    Ministral-3B  Q4_K_M    2 identical, 1 tie-break  35.5/11.8  57.88/13.22
    Qwen3-30B-A3B Q4_K_M    3 identical               23.6/ 9.0  30.66/10.78
    gemma-4-E4B   Q4_0      1 DIVERGED of 3           18.1/ 8.1  38.45/ 8.90
    gemma-4-E4B   Q8_0      2 identical, 1 tie-break   8.4/ 5.1  34.35/ 5.80
    mamba-130m    Q4_K_M    3 tie-break              140.4/50.9 604.26/191.43

Qwen3-4B was read three times because one earlier sample said 31.1 and the rest say
29.4, 30.0, 29.9; the outlier is not in the table. mamba's decode swings 45 to 74
across three runs — a 130M model finishes a token in under twenty milliseconds and the
measurement is mostly noise — so its median is what is printed, with the swing said
here rather than smoothed away.

### Which is itself the finding

**Decode is within 1.10x to 1.20x of the reference on everything except mamba.** That
is close, and it has been close for a week without anybody writing it down in a place
a reader would find.

**Prefill is not one number.** 1.30x on the mixture, 1.63x and 1.65x on the dense Q4_K
bodies — and **4.09x on Q8_0** and **4.32x on mamba**. Those last two are worse than
anything chased this month: the 8-row interleave, the k-cut, the q/k/v fusion and the
attention work were all aimed at the 1.6x, while a 4x sat unmeasured in two corners
nobody had put a file through. Q8_0 has an AVX2 arm, so its 4x is not the missing-arm
class that Q4_0 turned out to be; it has not been looked at.

### And the list now says what it covers

The README named ten families as "what runs today". Six files exercise four of them —
`arch_llama.c` through qwen3 and mistral3, `arch_olmoe.c` through qwen3moe,
`arch_gemma4.c` and `arch_mamba.c` entirely — and resonance and janus have their own
gates on neo. That leaves **llama**, **qwen2** and **olmoe** claimed and covered by
nothing at all: no file on either machine carries those arch strings. The README says
so now, in those words, because three names on a list are not three families that
work, and this tree found out the hard way this morning what an unrun family is worth.

No code in this entry. `README.md` only.

---

## 2026-09-25 — the reference gate asked a marker and skipped a model that agreed

`test_reference.sh` refused to judge mamba-130m, and its reason was that the file
declares no `add_bos_token` while the reference prepends one anyway. The reason is
real — it was written after nano_arianna Q8_0, where a forced BOS makes the model
answer `: With::::::::` and the gate called a documented difference a defect.

But the check was not the reason. It read `./notorch -T` for the string
`bos: undeclared` — a **marker** — where the property it meant to establish is
whether the two sides read the same prompt. On mamba-130m those are different
answers. `llama-tokenize` gives `[510, 5347, 273, 6181, 310]` and this tree gives
`510,5347,273,6181,310`: five ids each, no BOS on either side, and
`NOTORCH_TOKENIZER_OK (8 checks)` for the file besides. The gate was skipping a
model it agreed with.

It asks the property now. Where the marker fires and `llama-tokenize` is present, the
two id sequences are compared for the same prompt; where they match, the gate runs;
where they do not, it skips and prints the counts instead of a category. With no
`llama-tokenize` on the machine there is nothing to ask, so the marker is all that is
left and the skip stands — a gate that cannot establish its precondition skips rather
than guesses.

    mamba-130m-hf Q4_K_M    0 identical, 3 tie-break, 0 diverged
                            forced next token 8 of 9        NOTORCH_REFERENCE_OK

**Checked from the other side, because a loosened gate looks exactly like a fixed
one.** nano_arianna Q4_K_M still skips: ours is five ids, the reference's is six —
`[1, 338, 3228, 282, 4135, 313]`, BOS id 1 in front — and the skip now says so with
the numbers. The repair does not let anything through that the marker was holding
back; it lets through the one thing the marker was holding back **wrongly**.

Second dead gate turned live today, after `test_qmatmul` for dtype 2. Both were the
same shape: a check that could not fail, passing.

Five bodies against llama.cpp on the polygon, zero diverged:

    mamba-130m       Q4_K_M   0 identical, 3 tie-break
    gemma-4-E4B      Q8_0     2 identical, 1 tie-break
    Qwen3-4B         Q4_K_M   1 identical, 2 tie-break
    Ministral-3-3B   Q4_K_M   2 identical, 1 tie-break
    Qwen3-30B-A3B    Q4_K_M   3 identical, 0 tie-break

Gates on both machines: notorch_test 50/50 and 73/73, test_qmatmul 46/46, `JANUS_OK`,
`RESONANCE_OK`, `NOTORCH_PARITY_OK (6 checks)`, `NOTORCH_REPEAT_OK (3 checks)`,
`NOTORCH_CONSUMER_OK (3 checks)`.

Still open, unchanged: gemma-4 at Q4_0 emits id 108 where the reference emits 106,
with nine hypotheses refuted in the entry below.

---

## 2026-09-25 — two architectures nobody had ever run, and Q4_0 had no x86 arm at all

`arch_gemma4.c` and `arch_mamba.c` — 880 lines between them — were compiled, named in
the family table, and had never seen a file. Not in `test_reference`, not in
`test_repeat`, not anywhere. In a tree whose rule is that a claim is a measurement,
that is a claim standing on nothing, and it was made publicly in the README.

So: `ggml-org/gemma-4-E4B-it-GGUF` at Q4_0 and Q8_0, and
`mradermacher/mamba-130m-hf-GGUF` at Q4_K_M, onto the polygon.

**Both ran on first contact.** Mamba printed its own geometry — E=768 L=24 d_state=16,
2.67 MiB of state, no KV cache — at 96.1 t/s prefill and 39.7 decode. Gemma 4 E4B
printed a banner matching what its own source comment claims (PLE=256, KV on 24 of 42,
softcap 30, 512-wide heads on full layers and 256 on sliding) and answered "The capital
of France is Paris." That is 880 lines of never-executed code turning out to be right.

Then the gates, which is where it gets useful.

### Q4_0 had no AVX2 arm, per-token or batched

`grep q4_0 notorch.c | grep -i 'avx\|mm256'` returned nothing. Both arms fell to the
scalar `#else` on x86 — which also means `tests/test_qmatmul` was comparing one scalar
implementation against another for dtype 2 and could not fail. Third instance of this
class in a month, after the batched kernels that were never compiled (09-12) and
`dot_f32`, which had only NEON (09-19).

The `-8` comes out of the dot the way Q6_K's `-32` does: `SUM (q-8)*a == SUM q*a -
8*SUM a`, and `SUM a` per 32 is the `asum` the caller already computes and this format
was throwing away with `(void)asum`. So the weight stays unsigned, `maddubs` takes it
directly, and none of the sign choreography is needed. Sixteen packed bytes hold
elements 0..15 in the low nibbles and 16..31 in the high ones, so the two halves go
into the two lanes of one ymm in that order.

    test_qmatmul, m=2048 k=4096 n=32
      per-token  14.1 -> 4.2 ms    3.36x
      batched     9.1 -> 3.2 ms    2.84x

    gemma-4-E4B-it Q4_0, six threads, alternating runs
      prefill  7.0, 7.1  ->  16.1, 18.0 t/s
      decode   3.2, 3.1  ->   6.5,  8.3

**The gate is alive now, and that was checked rather than assumed.** Changing the `-8`
to `-7` in one arm takes `test_qmatmul` to 38 passed, 8 failed; restoring it returns
46 of 46 with every dtype 2 case reading "outputs identical". Before this change that
break was invisible on x86.

### The divergence that is still open

`gemma-4-E4B-it-Q4_0` fails the reference gate on one of three prompts. At the third
position we emit id 108 where llama.cpp emits 106 (`<turn|>`) and stops; our own Q8_0
run of the same model emits 106 and matches. The AVX2 arm did not change it — the new
kernel is bit-identical to the scalar one it replaced, which `test_qmatmul` asserts, so
the Q4_0 matmul is not the cause.

Nine hypotheses refuted, each with its evidence, so nobody has to try them again:

1. **Layer classification.** Our `is_swa` is inferred from tensor shapes, not from the
   file's `sliding_window_pattern` array. Dumped both: q is 4096 wide on layers 5, 11,
   17, 23, 29, 35, 41 and 2048 elsewhere, which is exactly the array, **including** the
   eighteen layers that own no k or v. The inference is correct.
2. **Tokenization.** `test_tokenizer.sh` with `llama-tokenize` built: 8 of 8 identical,
   emoji and Cyrillic included. The gate exists because gemma-4 once tokenized to nine
   ids where llama.cpp made six; that is fixed and stays fixed.
3. **Stop tokens.** The vocab has `<eos>` at 1 and `<turn|>` at 106; `bpe_is_eog` covers
   both, and `spm_bpe` — which gates that function — is set for
   `tokenizer.ggml.model == "gemma4"`.
4. **Softcapping.** `tanh` is monotonic; it cannot reorder an argmax.
5. **Dtype coverage.** `gguf_dequant_row` handles Q4_0, so the per-layer embedding table
   is read rather than silently zeroed by the `memset` fallback beside it.
6. **Integer versus float path.** `NT_NO_I8=1` forces the dequantised path; it produces
   the same ids. So this is not the int8 activation.
7. **Borrowed KV.** The Q8_0 file carries `attn_k`, `attn_v` and `attn_k_norm` for
   layers 24..41 and the Q4_0 file does not — 54 tensors, 666 against 720, which is
   18 + 18x2 and exactly `shared_kv_layers = 18`. We ignore them in both: `owns_kv` is
   `l < n_kv_layers`, so a borrowing layer never computes or writes k and v.
8. **The extra tensors themselves.** Follows from 7 — they change nothing for us.
9. **`dequant_q4_0`.** Byte for byte `d * (nibble - 8)` with the low nibbles as the
   first half, identical to `dequantize_row_q4_0`.

Two probes left in place because they earned their keep: `NT_NO_I8` forces the float
path, and `NT_ECHO_IDS` prints each generated id to stderr. The second is what turned
"our text is longer" into "108 where they have 106".

Not yet gated: mamba. `test_reference` skips it because the file declares no
`add_bos_token` and the reference prepends one anyway, so the two do not read the same
prompt. The model works; the gate cannot see it.

Gates: notorch_test 50/50 and 73/73, test_qmatmul 46/46 on both machines and falsified,
`NOTORCH_REFERENCE_OK` with 0 diverged on Qwen3-4B, Ministral-3B and Qwen3-30B-A3B,
`NOTORCH_TOKENIZER_OK (8 checks)` on gemma-4, `JANUS_OK`, `RESONANCE_OK`,
`NOTORCH_PARITY_OK (6 checks)`, `NOTORCH_REPEAT_OK`, `NOTORCH_CONSUMER_OK (3 checks)`.

---

## 2026-09-19 — instructions are at parity with llama.cpp; the gap is stalls, and cutting k does not close it

`perf` came back on the polygon, and the first thing worth spending it on was the
same comparison that found Q6_K a week ago. Both at one thread on the same
469-token prompt, whole run:

                              notorch     llama.cpp    ratio
      instructions            555.3 G      515.9 G      1.08
      cycles                  249.5 G      192.0 G      1.30
      resource_stalls.any      77.2 G       39.2 G      1.97
      cycle_activity.stalls_mem_any  16.0 G  9.5 G      1.69
      uops port 0 / port 1  115.9/115.7  89.6/89.7      1.29
      uops port 5             123.0 G      121.4 G      1.01
      loads                   218.9 G      180.9 G      1.21

On 09-13 the instruction ratio was 1.68 and the prefill was 106.85 s; it is now
1.08 and 69.49 s. **Work is no longer the gap.** Ports 0 and 1 carry 1.29x more
uops while port 5 is level, and none of the three is saturated — 1.42 uops per
cycle against their 1.57, of three. What is different is the backend filling up:
`resource_stalls.any` is 31% of our cycles against 20% of theirs, with 21% more
loads behind it.

Those loads have one address. The tile loop is outside the row loop, so every row
walks the whole activation slice again — `tile * k` bytes, and `nt_qmm_tile`
already narrows the tile to keep that inside L2. Cutting k instead keeps the slice
small without narrowing the tile, and a narrow tile is the more expensive of the
two, because the weights are read once per tile either way.

### The prototype said 1.16x and 1.24x

`tests/bench_qmatmul.c`, one pinned core, m=4096, n=32, against the shipped kernel
in the same binary. RMS error 0.00e+00 at `kc = k` — one piece means the same
summation order, so the same bits — and 1.5e-07 relative when k is cut, which is
the float re-association and nothing else.

      k=9728    shipped 29.5   tile 32, kc 2048 -> 34.1   1.16x
      k=14336   shipped 26.7   tile 32, kc 2048 -> 33.1   1.24x
      k=2560    shipped 36.8   tile 32, no cut  -> 37.0   1.01x

### The kernel said otherwise

Built into `nt_q4_k_rows_i8n` and `nt_q4_k_rows_i8` — both, and only both, because
`tests/test_qmatmul` compares them bit for bit and a drain per k piece is a
different summation order from one drain per row. It stayed 46/46 and every Q4_K
case still reads "outputs identical", which is the one thing that went right.

Three runs each, one pinned core:

      k=9728    base 29.5    wide tile only 28.7    wide tile + cut 29.4    cut only 29.0
      k=14336   base 26.7    wide tile only 25.4    wide tile + cut 28.0    cut only 28.0
      k=2560    base 36.8                                                   cut only 37.2

The wide tile alone is **-5%** on both large shapes, which says the 09-13 tile rule
was right and should stay. The cut with the old tile is flat at k=9728 and +4.9% at
k=14336. Nothing else moves.

So the whole direction is worth 4.9% on one shape — and k=14336 is the feed-forward
of Llama-3-8B and Mistral-7B, neither of which is on this machine. On the three
bodies that are, it is zero. Reverted.

### The prototype was wrong about itself

Not merely wrong against the shipped kernel: wrong against its own baseline. Inside
the prototype, `kc = k` to `kc = 2048` at tile 32 reads 31.6 to 34.1, +8%. Inside
the real kernel the same pair reads 28.7 to 29.4, +2.4%. Same arithmetic, same
shape, same machine, one in `tests/bench_qmatmul.c` and one in `notorch.c`, and the
delta differs by three times.

I cannot name the cause. What I can name is the pattern, now four for four this
week: a bench prototype has pointed further than the body every single time, and
this is the tightest version of it yet — the comparison was against the same
kernel, not against an end-to-end run. The rule from 09-19 stands and gets harder:
a prototype's ratio is a reason to build the real thing and measure it, never a
number to report.

Tree unchanged: notorch_test 50/50, test_qmatmul 46/46, Qwen3-4B prefill 31.0 t/s.

---

## 2026-09-19 — eight weight rows in eight lanes: the layout is free, the kernel is 0.90x

`ggml_gemm_q4_K_8x8_q8_K` is 65.51% of llama.cpp's 469-token single-threaded prefill
against `nt_q4_k_rows_i8n` at 57.69% of ours — 337.8 G instructions against 499.7 G
for the same arithmetic. Their AVX2 branch holds `acc_rows[16]`, sixteen ymm
accumulators, because eight weight rows sit in the eight lanes of one register and
never touch the stack, where ours holds `accv[NT_QMM_TILE]` on the stack and walks
it twice per (block, column). That looked like the whole of the 1.48x, so it was
prototyped in `tests/bench_qmatmul.c` before anything in the loader was touched.

**The layout works and costs nothing.** A group of eight rows holds `d[8]` and
`dmin[8]` as f16, the eight rows' twelve-byte 6-bit packs, and 1024 bytes of
quants: 1152 bytes, exactly 8 x 144, so the weights do not grow. The round trip —
every nibble of every row of every block, against the source — reads **identical**.
The lane structure is forced by `madd_epi16`: int32 lane L is the sum of bytes
4L..4L+3, so those four bytes are row L's and the activation is the same four
values broadcast eight times.

**It is slower.** One pinned core, m=4096 k=9728 n=32, against the shipped kernel
in the same binary and the same run:

    first cut                          9.6 GMAC/s   0.32x
    scales hoisted out of the columns 24.3          0.80x
    activation interleaved four deep  27.0          0.90x   (27.0, 27.1, 27.0)

RMS error 1.72e-07 of the output RMS, so the arithmetic is right and this is a
speed result, not a correctness one. The first cut unpacked the eight rows' 6-bit
scales inside the column loop — 240 scalar operations per (superblock, column)
against 64 vector ones — which is a prototype defect and worth 2.5x on its own. The
activation interleave, `block_q8_Kx4`'s idea, is worth another 1.11x: one weight
load and its two unpacks serve four columns instead of one.

**Why it still loses, which is the part worth keeping.** With a row per lane the
sub-block scale cannot ride inside `madd_epi16` — the scales differ per row and the
lanes are rows — so it becomes a separate `_mm256_mullo_epi32`, ten cycles of
latency and two uops, eight times per (superblock, column). The shipped kernel gets
that multiply for free because its lanes are value groups and one scale covers all
of them. llama.cpp keeps **both**: eight rows interleaved *and* the scale in the
int16 domain, and reorders the lanes with shuffles afterwards. That reordering is
most of the several hundred lines of their kernel, and it is the part this prototype
did not reproduce.

So the interleave alone is not their advantage. My estimate before building said
1.28x for this shape; it measured 0.90x, wrong by 1.4x, which is the second time
this week an instruction count I derived by hand pointed the wrong way.

Direction closed in this form. The prototype is not left in the tree: a rejected
prototype is a claim nobody re-checks. What would reopen it is the int16 scale path,
and that is a bigger piece than the eight-row layout it sits on.

Not measured, and the reason: `perf_event_paranoid` is back to 4 after the polygon
rebooted three days ago, so the per-symbol instruction split that would have said
where the prototype's extra instructions went was not taken. The wall-clock ratio
above is what decided.

Gates on the reverted tree: notorch_test 50/50, test_qmatmul 46/46.

---

## 2026-09-19 — this tree's prefill measurement has a floor of about 1.3%, and it is code layout

Two controls, run for two different reasons on the same day, agree.

**Control one: a function nobody calls.** On 09-13 adding `nt_qmatvec_i8_multi` to
`notorch.c` cost 2.6% of Qwen3-4B's prefill with the harness still calling nothing
new, which was written up as the change's own cost. A deliberately dead function
of comparable size — same signature, same validation, same allocations, no callers
— reads 30.2, 30.3, 30.2 t/s against a base of 30.3, 30.6, 30.6. About one
percent, for code that cannot execute.

**Control two: a branch nobody takes.** Wiring `qmv3` into the two archs and then
stubbing its body so it never reaches the library reads 2012, 2014, 2066 ms
against a base of 1988, 1987, 2007 — 1.3%. The full version reads 2035, 2013,
2046. So of the harness's 2.4%, 1.3% is the branch and the symbol in a hot
function, not the call.

**What that means for everything measured here below about two percent on
prefill.** Adding code to `notorch.c` or to an arch moves everything after it, and
this machine's prefill is sensitive to that at about 1.3%. Yesterday's entry
reports the q/k/v fusion costing 6% and splits it 2.6% library and 2% harness;
about half of that split is this floor. The finding it rests on — a 512-row matvec
six times slower on six threads than on one — is a 6x measurement and stands
untouched. The 6% does not.

From here: a prefill claim under two percent in this tree needs a layout control
beside it or it is not a claim.

### What was real in the fusion, and what it now measures

The 1.6% that was not layout had a cause and a fix. `nt_qjob_i8` is copied whole
at every worker's entry to the drain, and the multi dispatch added a pointer to
it. `slices`, `multi` and `fnn` cannot be live together, so the first two go in one
union with `rows_each` as the discriminator — non-zero is the expert gather, zero
is the multi dispatch — and the struct does not grow. With that, the library half
costs nothing measurable: 30.6, 30.1, 30.4 against 30.2, 30.7, 30.2.

Measured again on that footing, the fusion is **neutral**, not positive and not
negative. Qwen3-30B-A3B decode, three runs each: `qkv+bias` 744, 730, 783 ms
against 817, 709, 712; wall 2282, 2265, 2267 against 2258, 2296, 2252. Every one
of those differences is inside the floor above.

So it is reverted, again, and for a better reason than yesterday's. An API with no
caller that pays for itself is dead code; the pathology it was built for is still
open and still named.

Tree unchanged: notorch_test 50/50, test_qmatmul 46/46, Qwen3-4B prefill 30.0 t/s.

---

## 2026-09-15 — CodeQL #65: the mel sum adds in the width it already declared

`nt_stft_worker` accumulates the mel filterbank into a `double sum`, but each product
`fft_out[k] * fr[k]` was `float * float` — computed and rounded in `float`, then widened to
`double` only at the `+=`. CodeQL #65 (`cpp/integer-multiplication-cast-to-long`, high) flagged
`notorch.c:9209`: the multiply can overflow or lose precision in `float` before the conversion.
Fix: cast each `fft_out[k]` to `double` before the multiply, so every product and the whole
accumulation run in `double` — the width `sum` was already declared in. Applied to the 4-wide
unrolled body and the tail alike (same bug class), so a later scan finds neither.

Proof: `make test_logmel` → **25/25 PASS** — `nt_stft` vs a direct DFT worst 3.4e-07 (limit
1e-5), log-mel end to end, no NaN/inf, 1-vs-6-thread bit-identical; `libnotorch.a` rebuilds
clean. Closes CodeQL #65. Branch `claude/mel-double-accum`.

---

## 2026-09-15 — the other direction: notorch writes GGUF, and a checkpoint stops being 110 MB of JSON

This library could read GGUF and not produce it. `gguf.c` parses llama.cpp's format down to
Q6_K and maps the tensor block instead of copying it; `tools/gguf_quantize.c` rewrites a file
it was handed. Neither makes a GGUF out of weights that were never in one, and `nt_save`
writes notorch's own `[magic][n][ndim, shape, data]`, which nothing else reads and which
cannot be mapped tensor by tensor. So an organism that trains here and wants a mappable
checkpoint had nowhere to put it.

`gguf_write_*` in `gguf.c`, declared in `gguf.h`, is that. It went in beside the reader
rather than in a file of its own so every target that already compiles `gguf.c` — the
archive, the shared library, the harness, the example binaries and the tools — gets it
without a Makefile change.

### The shape of it, and why it is two phases

A GGUF puts its whole tensor directory in front of the tensor bytes, so no offset is known
until every tensor has been declared. Hence: declare everything, then deliver the data in
declaration order. The first tensor-data call writes the header, the metadata and the
directory and pads to the data section; a `gguf_write_kv_*` after that is refused.

    gguf_writer *w = gguf_write_open(path);
    gguf_write_kv_str(w, "general.architecture", "molequla");        /* also u32 i32 u64 f32 */
    gguf_write_kv_str_array(w, "tokenizer.ggml.tokens", toks, n);    /* bool, i32[], f32[] */
    gguf_write_tensor_decl(w, "token_embd.weight", 2, shape, GGUF_TYPE_F32);
    gguf_write_tensor_f32(w, "token_embd.weight", src, 750 * 224);   /* or _begin/_chunk/_end */
    gguf_write_close(w);

Nothing holds tensor data. The metadata buffer and the directory are kilobytes; tensor bytes
go from the caller's pointer into `fwrite`, and `gguf_write_tensor_chunk` lets a tensor be
produced a window at a time. Measured on phone-1 (Exynos 1580, Ubuntu chroot, `VmHWM` from
`/proc/self/status`, files on f2fs rather than tmpfs so the page cache is not doing the
work): writing the 19 337 632-byte stage-4 set a tensor at a time peaks at **3 984 kB**
against **2 432 kB** before the write — the increment is the 1.34 MB `ffn_up` buffer the
test itself holds, not the file. Writing 91 201 344 bytes through `_begin/_chunk/_end` with
a 256 kB window peaks at **2 816 kB**, an increment of 384 kB. The bigger file costs less
resident memory than the smaller one, which is the whole point of the chunked entries.

F32 goes through untouched. F16 rounds to nearest even through an 8 kB window, so a tensor
converts for 8 kB rather than for half of itself. Packed dtypes are declared and written as
opaque blocks of the size `gguf_type_size` gives them — quantize with `nt_quantize_row` and
hand the blocks over, which is what `gguf_quantize` already does.

Alignment is 32 and is deliberately not an option. `gguf_open` computes the data offset as
`(pos + 31) & ~31` without consulting `general.alignment`, so a writer here that honoured
any other alignment would produce files this library cannot read. 32 is also the GGUF
default, so the key is left unwritten. That the reader ignores `general.alignment` at all is
a separate gap and is not fixed here.

### The gates, and the seven ways they were made to go red

`tests/test_gguf_write.c`, 66 assertions, plus one in each of two RSS modes. Every gate is a
round trip: what the writer put in the file is read back through `gguf_open`, `gguf_dequant`,
`gguf_dequant_row`, `gguf_get_kv` and the `gguf_read_*_array` family. Byte equality where the
format is exact — every F32 tensor, every scalar key, every array — and a half-ULP budget
where it is not, which is F16 and nothing else. The budget is `2^(e-12)` at magnitude
`2^(e-1)` and half of `2^-24` below the normal range, because a flat relative tolerance
calls a correctly rounded subnormal a bug.

A round trip alone can be passed by a writer and a reader wrong in the same direction, so
three things are checked against something other than the reader. Alignment is checked
against the format's rule at element counts of 1, 3, 7, 13, 17, 31, 33 and 255, where a
padding bug cannot hide behind a shape that divides. Eighteen f16 edge cases are checked
against the half the format would choose — both zeros, both smallest normals and subnormals,
65504, a tie that rounds to even, a mantissa that rounds up in the normal range and one that
rounds up among the subnormals, and an overflow to infinity. And the F16 path is checked for
*in*equality against its own input, since a conversion that quietly copied f32 would satisfy
every tolerance in the file.

Seven deliberate breaks, each rebuilt and run:

| break | red |
|---|---|
| `gguf_walign` returns `v` — no padding at all | 8 gates, `gguf_open` first |
| `f32_to_f16` truncates instead of rounding | 4, including `f16[16]: 1.000732421875 -> 1` |
| the duplicate-name scan never matches | 1 |
| tensor data accepted under any name | 1 |
| a short tensor accepted at `_end` | 1 |
| `close` stops checking that every tensor arrived | 2, including the file not being removed |
| one tensor written at another's offset (the recipe the resonator design names) | 6 |

The refusals are gates in their own right and each is also checked for leaving no file:
duplicate tensor name, data out of declaration order, a tensor short of or longer than its
declared size, metadata after the header, a close with a declared tensor undelivered, 48
values of Q8_0 (not a whole number of blocks), an unsizable dtype, a zero dimension, a fifth
dimension, and a name or key long enough that the reader would truncate it. A refused writer
stays refused, so a caller may ignore every return value and still be told at `close` — and
`close` removes the file rather than leaving a partial GGUF behind, because a partial GGUF is
worse than none: it loads.

### Read by the other implementation

The test's own fake stage-4 set is the resonator design's numbers exactly: 53 tensors,
4 834 408 parameters, 19 337 632 bytes of f32, at D=224, V=750, L=5 and an MLP width of 1495
chosen both to close that sum and because it is not a multiple of 32, so the padding is
exercised by the largest tensors in the file rather than only by the toy ones. The file comes
out at 19 341 056 bytes — 3 424 of header, metadata and directory over the tensor data.

`llama-gguf … r` (llama.cpp, Termux, aarch64) on that file reports `version: 3`,
`alignment: 32`, `data offset: 3424`, 7 metadata keys and 53 tensors, resolves every name to
the offset we wrote, and loads all 53 into a ggml context. Its printed floats are the values
the test generated: `output.weight data[:10]` reads `0.976779 0.723837 -0.007674 …`, which is
this test's `gen(51, 0..9)` term for term, and `blk.4.rrpram_b.weight` and
`molequla.growth_gate` match `gen(50, …)` and `gen(52, …)` the same way. On the twelve-key
metadata file it lists all twelve, the string, int32 and float32 arrays among them.

`make test` on phone-1: **350 assertions before, 418 after**, 0 failed, in this tree's own
accounting — 242 counted by the suites that print a total plus 108 `PASS` lines from the
ones that print `Results: all passed`, against 310 plus the same 108. Twenty-one binary
runs before, twenty-four after: the three new ones are `./test_gguf_write`, `rss19` and
`rss91`, and nothing else in the suite changed.

---

## 2026-09-13 — the audio front end comes home: conv1d, STFT and log-mel, and the compiler flag that decides whether a port is exact

A whisper port written on phone-1 (`ears`, commit `c8e711f`) found two holes in this
library and had to fill them itself. There is no 1-D convolution here — `nt_conv2d`
and `nt_im2col` cover images and nothing covers a signal — and there is no fft,
stft, hann or mel symbol anywhere, so the whole log-mel front end was written from
scratch in that repo. Both are now notorch's.

### nt_conv1d, nt_conv1d_f16cols, nt_im2col_1d

`nt_conv1d` is `nt_conv2d` one dimension down and takes its arguments in the same
order: `out, in, weight, bias, Cin, Lin, Cout, K, stride, pad`. Columns are
`[Cin*K, Lout]` with row `(c*K + k)`, which is `nt_im2col`'s tap order with `kH`
collapsed to 1, and the product is the same single `nt_blas_mm` — so the output
lands as `[Cout, Lout]` with no transpose, where the hand-written version in `ears`
had built `[Lout, Cin*K]` columns, called `nt_blas_mmT` and transposed the result
back. That change of GEMM was the risk in this move and it cost nothing: measured
below, the encoder's post-convolution activations are byte-identical across it.

`nt_conv1d_f16cols` is the same op with every unfolded column rounded to f16
before the GEMM. Not an approximation — ggml builds its im2col tensor as
`GGML_TYPE_F16` (`ggml_conv_1d`), so an engine reproducing a ggml graph has to
round where ggml rounds. Weights and accumulation stay f32.

`tests/test_conv1d.c`, 20 assertions, against a triple loop written from the
definition in double precision. The tolerance is `Cin*K * 1e-7` rather than a flat
constant, because the gap between an f32 GEMM and a double reference IS the f32
accumulation of `Cin*K` products: at the whisper stem's second convolution that is
1152 terms, `1152 * FLT_EPSILON` is 6.9e-5 on its own, and a flat 1e-5 would fail
the real shape for being arithmetic. Measured worst cases: `Cin=80 K=3` (240 terms)
1.335e-05 against a 2.4e-05 budget, `Cin=384 K=3` (1152 terms) 2.289e-05 against
1.152e-04. The f16 entry is checked against a triple loop that rounds in the same
place, and separately against `nt_conv1d` for *in*equality — 8.320e-04, since a
half-precision path that quietly did nothing would pass every tolerance in the file.

### nt_stft, nt_logmel, nt_hann_window

The transform is a real-input Cooley-Tukey recursion that splits while the length
is even and finishes an odd length with a direct DFT, indexing one table of
`2*pi*i/n_fft` sines and cosines at a stride. That shape is not a preference. At
whisper's `n_fft` 400 — which is `2^4 * 25` — it runs 400 → 200 → 100 → 50 → 25 and
transforms the 25 directly, and that is the arithmetic ggml performs. A tidier
radix-2 that zero-padded 400 up to 512 would be a correct FFT of a different signal
and would move every number downstream; the padding is not what whisper.cpp does.

`nt_logmel` is the whole front end: reflect-pad, periodic Hann, transform, power,
caller-supplied filter bank, log10 with a 1e-10 floor, clamp to eight decades under
the global peak, then `(x+4)/4`. The bank is deliberately not generated here — a
speech model ships its own inside the weight file, and generating a nominally
equivalent one is how a port stops matching the model it is porting. Frames are
striped across pthreads (`i += n_threads`), so the result does not depend on the
fan-out; `tests/test_logmel.c` asserts that at 1 and 6 threads, bit for bit.

The frame loop does not use `nt_qpool`. That pool dispatches row ranges of packed
weights (`nt_qjob`, `r0`/`r1`, a dtype kernel) and is not a general parallel-for;
bending it around a frame index would have been a larger change than the twenty
lines of pthreads it would replace.

`tests/test_logmel.c`, 25 assertions, run twice at different thread counts. The
STFT is checked against a direct O(n²) DFT computed in double from the definition,
sharing no code and no table with the recursion — worst relative error 3.319e-07 at
`n_fft` 400 against a 1e-5 limit. Lengths cover both paths: 400 and 480 fall through
to the odd-length DFT, 512, 256 and 64 stay radix-2 the whole way. That coverage
earned itself immediately — flipping the sign of the twiddle's imaginary part
leaves 512, 256 and 64 *passing*, because conjugating a real signal's transform
preserves `|X_k|²`, and is caught only at 400 and 480 where the odd-length DFT keeps
the original sign and the two disagree.

The log-mel is gated on an invariant of its own arithmetic rather than a number
copied out of a run: the clamp sets the floor exactly eight decades under the peak
and the affine divides by four, so the output range is exactly 2.0 whenever any
frame reaches the floor — measured 2.0000000.

### The flag that decides whether any of this is exact

The port was byte-for-byte faithful and still did not reproduce `ears`' mel: 1.550e-05
on `jfk.wav`, 2.646e-05 on `ambient_8s`, 1.395e-05 on `speech_air_14s`. Neither the
`-march=armv8.2-a+dotprod+i8mm` this library builds with nor the code was the cause.
Compiling `ears`' *original, unmodified* `mel.c` under `-std=gnu11` instead of
`-std=c11` reproduced the notorch output exactly:

    original mel.c, -std=c11   vs  -std=gnu11        DIFFER
    original mel.c, -std=gnu11 vs  nt_logmel         IDENTICAL

GCC 13.3 contracts multiply-add pairs into FMAs under `-std=gnu11` and does not
under `-std=c11`, and an FMA does not round to the same bits as a multiply and an
add. That is enough, through the butterflies and the mel dot, to move a log-mel by
1.5e-05 and to land an encoder activation an f16 ulp off the oracle — 1.953e-03 on
a value of 1.04.

Contraction is therefore off on the four functions where it changes the answer —
`nt_dft_real`, `nt_fft_rec`, `nt_stft_frame`, `nt_stft_worker` — per function, not
per library. Every other kernel in `notorch.c` keeps its FMAs. Worth stating plainly
because the downstream gate would not have caught this on its own: `ears`'
`gate_mel` compares against whisper.cpp at a 1e-4 tolerance, and 1.5e-05 passes it.
The evidence that the front end is exact is the printed `max|d| = 0`, not the PASS.

### Measured, phone-1, cores 4-7

`ears` switched to these symbols on its own branch and re-run against the same
oracle. Its `mel.c` is now a call and its `conv1d` is a weight dequantisation
around one:

    log-mel, all 80 x n_len values, vs the pre-switch mel.c
      jfk.wav             byte-identical
      ambient_8s.wav      byte-identical
      speech_air_14s.wav  byte-identical
    encoder post-convolution activations [1500 384], jfk/tiny
      vs the pre-switch conv1d            byte-identical

    gate_mel       328000 values  max|d| = 0.000e+00   (unchanged)
    gate_encoder   576000 values  max|d| = 4.861e-02   (unchanged)
    gate_transcript  6 of 6 rows equal token for token (unchanged)

`nt_logmel` on `jfk.wav`, 176000 samples, n_len 4100, best of 10, `taskset -c 4-7`:
45.6 ms at one thread, 21.3 ms at four — 2.14x on four big cores. End-to-end wall is
unmoved, as it should be for a front end that is under 1% of the run: jfk/tiny
0:02.73 before, 0:02.74 after.

Gates shown red on purpose, each with the `cc` line confirmed to have run and the
binary deleted first so a stale link could not answer for the source: im2col tap
offset `-pad` → `+pad` (7 shapes fail, max|d| up to 1.772e+01); the f16 rounding
removed (4 fail, including max|d| = 0.000e+00 against the f32 path); the twiddle's
imaginary sign flipped (4 STFT lengths fail); the clamp moved from 8 decades to 9
(range 2.25 against 2.0); the Hann divisor `n` → `n-1` (2 fail, w[399] = 0).

`make test` 280 assertions over 20 binary runs before, 350 over 23 after.

---

## 2026-09-13 — fusing q, k and v into one dispatch works, and costs more than it earns

The finding from the entry below stands: two 512-row projections a layer, running
at a sixth of what one thread would give them, are a third of the mixture's
decode. The structural answer to a dispatch too small to fill six workers is not a
knob — it is to stop making it a dispatch of its own. q, k and v read the same
vector and run back to back, so one row cursor should walk all 5120 of their rows.

`nt_qmatvec_i8_multi` does that. The three disagree on rows and on dtype — 4096,
512, 512 and Q4_K, Q4_K, Q6_K in Qwen3-30B-A3B, read out of the file rather than
assumed — so the job carries a kernel and a row range per slice and the drain maps
a global row to a slice by a scan over at most eight. They must agree on the
activation layout, which for k divisible by 256 means Q4_K and Q6_K together,
because those two are what `nt_quant_act_for` gives the superblock scale to.
Rows stay disjoint, so it is bit for bit the three calls it replaces.

The premise measured true. Q4_K matvec at k=2048, six threads: m=512 reads 2.0-2.3
GMAC/s and m=5120 reads 40-51.

    Qwen3-30B-A3B decode, 24 tokens
      qkv+bias   772 -> 721 ms      wall  2338 -> 2293 ms

Two percent. The fused dispatch is 10.5 M multiply-adds a layer-token and takes
626 us — 16.8 GMAC/s, where the bench gives 40-51 for the same 5120x2048 shape.
Same 2.7x between bench and body that killed the last three attempts, and the
pathology only moved: qkv against threads inside the model reads 709, 407, 255,
357 ms at 1, 2, 4 and 6, so it still turns over at four while the FFN beside it
goes 2023, 1082, 611, 489 monotonically.

### And it costs prefill

    Qwen3-4B, 61-token prefill, alternating runs
      main                    31.0  31.2  30.9
      library change only     30.3  30.3
      library and harness     29.2  29.3  29.6

Six percent, from a change whose only new path is `n == 1`. Split in half it is
2.6% for the library and another 2% for the harness. Moving the new job field
behind the ones the gathered dispatch fills positionally — the placement the
struct's own comment says was measured against the pool's cache lines — changes
nothing, so it is not that.

Part of the 2.6% may be code layout rather than the change: adding a function to a
nine-thousand-line file moves everything after it, and separating that from the
change costs more than the two percent of decode it would rescue. Which is itself
the answer — reverted, all of it.

Nineteenth negative result of the week, and the fourth on this one pathology after
the spin budget, the thread cap and the yield. It is real, it is named, and every
fix so far pays for it somewhere else. What it wants is for q, k and v to be one
tensor at load time rather than one dispatch at call time, and that is a loader
change, not a kernel change.

Tree unchanged: notorch_test 50/50, test_qmatmul 46/46, Qwen3-4B prefill back at
30.9 t/s.


---

## 2026-09-13 — a 512-row projection is six times slower on six threads, and neither fix helps the body

Decode is where the mixture is furthest behind — 9.5 t/s against llama.cpp's 13.54
— so the profile of its decode, 24 tokens of Qwen3-30B-A3B:

    qkv+bias   738 ms  32.1%      ffn matmul  975 ms  42.4%
    attn proj  206 ms   9.0%      rope+kv      56 ms   2.4%

Per layer-token that is 10.49 M multiply-adds of qkv in 641 us — 16.4 GMAC/s —
against 8.39 M of attn proj in 179 us, 46.9 GMAC/s, through the same kernel at the
same k. The difference is that qkv is three calls and two of them have m=512: this
model has four KV heads, so its k and v projections are 512 rows.

`tests/bench_qmatmul` now takes m, so the shape is measurable on its own. It is
not subtle:

    Q4_K matvec, k=2048, GMAC/s
      m=512   t1 12.2  t2  4.8  t6  2.1
      m=768   t1 12.7  t2  7.4  t6  6.5
      m=1024  t1 12.9  t2  8.6  t6 22.3
      m=2048  t1 13.3  t2 14.7  t6 44.0
      m=4096  t1 13.3  t2 22.6  t6 59.8

**Six threads make a 512-row matvec six times slower than one.** `perf` puts
60.57% of that run in `nt_qpool_i8_loop` — the worker's wait loop — against 2.31%
in the kernel. A worker that has run out of chunks decrements `busy` and then
spins 500000 iterations on the generation counter, and on a 35 W part five of
those take turbo headroom from the one still computing.

### Two fixes, both right in the bench, both wrong in the body

**Yield while a dispatch is in flight.** While `busy` is non-zero the next
generation cannot arrive — the dispatcher holds a mutex until this one drains — so
the spin has nothing to catch. Replacing it with `sched_yield` reads m=4096 t6
31.8 -> 36-43 GMAC/s and m=512 t6 2.3 -> 18.5 in the bench. On the 30B's decode it
reads 2294 -> 2365-2455 ms. Worse.

**Cap the threads by work per thread.** The floor asks whether the whole matvec is
big enough; per thread a 512-row projection at k=2048 hands each worker 175k of
multiply-add, and the turn measured above is at 700k. Capping fixes the bench
exactly — m=512 t6 goes 2.1 -> 12.2, everything above 2048 unchanged — and takes
the 30B's decode to 2497-2533 ms. Worse again, and worse than the yield alone.

Both reverted. Fourth time this week a per-MAC bench has pointed further than the
body would go, and the first time it has pointed the wrong way outright: in the
bench the same matvec runs back to back with nothing else alive, and in the body
the pool's idle workers are competing with the harness's own fan-outs for rope,
silu and attention. `sched_yield` costs more there than the spin it replaces.

The finding stands even though the fixes do not: two 512-row projections a layer,
forty-eight layers, are running at a sixth of the rate one thread would give them,
and that is a third of the mixture's decode. What it needs is not a knob.

### What does survive: two out-of-bounds reads in the bench

`bench_qmatmul` at n=1 died with "double free or corruption". AddressSanitizer put
it in `nt_quant_act_q8_super`, which looked like a library bug and was not: the
probe that asks whether the batched entry accepts Q4_K hardcodes n=2 while `X` and
`O` were allocated for n columns. At the default n=32 it is in bounds; at n=1 it
reads and writes a column that does not exist. Nobody had run this at n=1 before
today. Both buffers are sized for at least two columns now, and ASAN is clean at
n=1, 2 and 32.

Gates on the reverted tree: notorch_test 50/50, test_qmatmul 46/46.

---

## 2026-09-13 — Q6_K rebuilt its weights once per column because a minus thirty-two was in the way

The profiles say where to look. Same 469-token prefill, one thread, symbol shares
against each run's own instruction count:

                       notorch            llama.cpp
      Q4_K matmul   57.69% = 499.7 G    65.51% = 337.8 G    1.48x
      Q6_K matmul   27.57% = 238.8 G    16.37% =  84.4 G    2.83x

Q6_K is the worse ratio and a quarter of our time, and `test_qmatmul` had been
printing the symptom for a while: batched against per-token at n=32, Q4_K reads
1.96x and Q6_K read **1.09x**. The batched path was barely beating thirty-two
matvecs.

The cause is one subtraction. A Q6_K quant is stored unsigned in [0,63] and means
the value minus 32. Subtracting the 32 during reconstruction makes the weight
signed, `maddubs` wants its left operand unsigned, so every group paid two
`sign_epi8` — and, worse, the eight reconstructed vectors plus those two signs do
not fit sixteen registers, so the whole reconstruction stayed inside the column
loop where the compiler could not lift it. 104 operations per (block, column)
against sixteen that do arithmetic.

Left unsigned it fits, and the offset becomes its own term:

    SUM sc[s]*(w-32)*x  ==  SUM sc[s]*w*x  -  32 * SUM sc[s]*(SUM x)

The second sum is one `maddubs` against a vector of ones and one `madd` with the
same scale vector, in the same lane structure — two operations per group bought
for three, and the eight-vector reconstruction now happens once per block instead
of once per block per column. Roughly 48 operations per (block, column) instead
of 104.

Everything stays int32 until the single `fmadd`, so this is **the same number bit
for bit**. `test_qmatmul` says so directly: every Q6_K case reads "outputs
identical", not "within tolerance".

    test_qmatmul, m=2048 k=4096 n=32
      dtype=14 batched against per-token   1.09x -> 1.63x

    469-token prefill, six threads
      Qwen3-4B   25.75 -> 28.1 t/s

    61-token prompt, six threads, alternating runs
      Qwen3-4B       prefill 28.05 -> 30.6   decode 10.1 -> 10.05
      Ministral-3B   prefill 33.7  -> 34.6   decode 11.9 -> 11.8
      Qwen3-30B-A3B  prefill 23.95 -> 25.35  decode unchanged within noise

Decode is untouched because n=1 goes to the matvec arm, which still carries the
old shape. That arm is the obvious next thing and it is not done here.

Q6_K's share of the single-threaded profile falls 27.57% -> 20.51%. Against
llama.cpp it was 2.83x on instructions and is now roughly 2.1x; their
`ggml_vec_dot_q6_K_q8_K` is still ahead and the remaining difference has not been
read.

Gates: notorch_test 50/50 and 73/73, test_qmatmul 46/46 on both machines,
`NOTORCH_REFERENCE_OK` 0 diverged on all three bodies, `NOTORCH_REPEAT_OK` on each
of the three and on neo, `JANUS_OK`, `RESONANCE_OK`, `NOTORCH_PARITY_OK (6 checks)`,
`NOTORCH_CONSUMER_OK (3 checks)`.

Where the machine stands, 61-token prompt, six threads, against llama.cpp on the
same polygon: Qwen3-4B 30.6 / 10.1 against 47.32 / 11.26, Qwen3-30B-A3B
25.35 / 9.5 against 42.70 / 13.54.

---

## 2026-09-13 — two ways to make attention faster, both measured, both worse

The x86 arm took attention from 32.6% of a single-threaded prefill to 9.6%, and
left it at 1.15 MAC per cycle against the eight the machine issues. Two obvious
directions from there. Neither survives, and the reasons are worth more than the
attempts.

**Blocking four queries against one loaded key row.** The queries of a prefill
chunk all walk the same K and V rows, so reading each row once for four of them
should divide the traffic by four. It divides the section by 1.24 and multiplies
the prefill by 1.04.

    469-token prefill, six threads, three runs each
      attention   1797 1826 1849  ->  1473 1464 1519
      wall       18992 18739 19630 -> 19722 19769 19910

The section is genuinely faster and the body is genuinely slower. Four score rows
per head instead of one takes the scratch from 256 KB to 1 MB, and that MB is
resident in a 9 MB L3 that the FFN matmul is streaming 22 MB of weights through.
Attention wins 350 ms and the matmuls lose more than that. A section timer cannot
see this; only the wall can.

**Software prefetch on the row walk.** A key row is KVD floats from the next —
4096 bytes for this model, exactly a page — and the L2 streamer does not prefetch
across a page boundary, so in principle every one of the eight lines a head
occupies is a demand miss with nothing fetching ahead of it. Naming the next row
should fix that:

    prefetch distance   1     2     4     8     16    (none)
    attention (ms)      1747  1723  1753  1759  1778   1794

Flat. The page-boundary story is either wrong or not the binding constraint, and
one instruction per row of `__builtin_prefetch` buys nothing at any distance.

What the two together do say: the loads are about a third of what attention costs,
since removing three quarters of them bought 1.24x. The other two thirds are not
prefetch-shaped and not bandwidth-shaped. 127 million calls each of `dot_f32` and
`axpy_f32` per prefill, 128 elements apiece, is the remaining shape — a real
tiled kernel that keeps a block of queries and a block of keys in registers and
never returns between them, which is what `flash_attn_ext_tiled` is and what this
would have to become. Not a loop change.

No code in this entry. Both attempts are reverted; the tree is `9d4aa1a` plus this
log.

---

## 2026-09-13 — attention had no x86 arm at all, and two entries below this one are wrong

Two corrections first, both from `perf record` on `llama-cli` rather than from
reasoning:

**The repack IS what pays for their prefill.** The entry two below says
`GGML_CPU_REPACK=0` reads the same speed as with it on, and concludes their path
here is the plain per-(row,column) `vec_dot`. The profile says otherwise:
`ggml_gemm_q4_K_8x8_q8_K` is **65.51%** of a 469-token single-threaded run, with
`repack_q4_K_to_q4_K_8_bl` at 1.65% beside it. The environment variable is not the
switch; the eight-row interleaved GEMM runs. That is what their per-core rate is
made of, and the 09-12 "two rows through one activation load" negative result
stands corrected too — the idea was right and the layout was wrong.

**My attention MAC count was off by a thousand.** Earlier today I wrote that
attention is 902 G MACs of a 469-token prefill and therefore "near f32 peak at 21
GMAC/s". It is 32.5 G MACs — 8192 per token per layer times the triangle, times
36 layers — which is **1.9% of the prefill's arithmetic**. It was taking 32.6% of
the time.

### What that turned out to be

`dot_f32` and `axpy_f32` in `harness/runtime.c` had a NEON arm and nothing else.
On x86 they ran the scalar tail: 128 multiply-adds down one dependency chain at
four cycles of FMA latency each. 0.27 MAC per cycle measured, against the eight
the machine issues. Same class as the AVX2 kernels that were never compiled on
this machine until 09-12 — an arm that was simply never written.

Four accumulators for the dot, width and unrolling for the axpy, both behind
`__AVX2__ && __FMA__`:

    469-token prefill, six threads
      attention section   7091 -> 1794 ms      3.95x
      prefill             19.8 -> 25.8 t/s

    61-token prompt, six threads, alternating runs
      Qwen3-4B       prefill 26.0 -> 27.6    decode  8.4 -> 10.1
      Ministral-3B   prefill 31.85 -> 33.05  decode 10.25 -> 11.95
      Qwen3-30B-A3B  prefill 22.55 -> 24.1   decode  7.5 -> 9.8

Decode gains more than prefill, which is what should happen: decoding a token is
one narrow matvec per weight plus a full walk of the KV cache, so attention is a
much larger share of it. It was 20% of Qwen3-4B's decode and 31% of the mixture's,
sitting in a function with no arm for the machine it was running on.

Not finished. 1794 ms for 32.5 G MACs on six threads is 3.0 GMAC/s per core, 0.87
MAC per cycle — still an eighth of what the machine issues. Two reasons left: a K
row is strided by KVD, so each 128-float dot touches eight cache lines four
kilobytes apart, and there are still 127 million calls of each function per
prefill. Blocking the queries so a loaded K row serves more than one of them is
the next thing, and their `flash_attn_ext_tiled` — 3.56% of their profile — is
what it looks like done properly.

Gates: notorch_test 50/50 and 73/73, `NOTORCH_REFERENCE_OK` with 0 diverged on all
three bodies, `NOTORCH_REPEAT_OK` on each of the three separately and on neo,
`JANUS_OK`, `RESONANCE_OK`, `NOTORCH_PARITY_OK (6 checks)`,
`NOTORCH_CONSUMER_OK (3 checks)`.

### One more negative result, and why it was never going to work

Hoisting the Q4_K nibble unpack out of the column loop, with `sv[8]` dropped to
free the registers it needed — the pairing that 09-12's negative result #1 lacked.
One pinned core, medians of three: k=9728 30.2 -> 28.7, k=2560 37.2 -> 34.4,
k=768 33.0 -> 32.7. Worse or flat everywhere.

The reason is in the disassembly: `objdump --disassemble=nt_q4_k_rows_i8n` counts
**twelve** `vpand`/`vpsrlw` before the change and twelve after. The compiler had
been hoisting it all along — the unpack is loop-invariant in `j` and it saw that.
Whole-run instruction count moved 96.73 G to 96.37 G, four tenths of a percent.
Reverted. Worth the hour: "the compiler already did it" is a fact that closes the
direction, where "measured to nothing" would have left it open a third time.

---

## 2026-09-13 — prefill made its own threads for every matmul; the MoE was paying 864 times a token

Went back to `ggml/src/ggml-cpu/ggml-cpu.c` to see what else is different.
`chunk_size = 16` in **both** dimensions there — `nchunk0` over rows, `nchunk1`
over columns, claimed out of one atomic `threadpool->current_chunk` — against our
rows-only split. But the thing underneath it is bigger: their pool is created once
for the graph. `nt_qmatmul_i8_pre` called `pthread_create` on every invocation.

    strace -f -c -e trace=clone3, Qwen3-4B, 61-token prefill
      3610 clone3, 20047 voluntary context switches

Decode has had a persistent pool for months — `nt_qpool_i8_run`, generation
counter, pulled row chunks, spin then park. Prefill never used it, because the
job struct carried the matvec kernel's signature and nothing else. It now carries
the batched one too, in two fields at the end of the struct, and
`nt_qmatmul_i8_pre` offers the job to the pool before falling back to what it did
before. clone3 drops to 1090, all of it `nt_par_for` for rope, silu and attention.

### Which made it slower, and why

    Qwen3-4B 25.5 -> 23.65    Ministral 30.85 -> 29.2    Qwen3-30B 12.95 -> 12.15

Removing 2520 thread creations cost 7%. The pool's spin budget is 500000
iterations, chosen for matvecs: between two matvecs of one token the gap is
microseconds and the spin catches the next dispatch without a futex. A batched
matmul dispatch is 14.8 ms, and for most of it five workers that have run out of
chunks are spinning at full clock, taking package power from the one still
computing on a 35 W part. Qwen3-4B prefill against the budget: 24.1 at 500000,
26.1 at 100, 26.5 at 1000, 25.8 at 0.

One budget cannot serve both, so the pool publishes the budget with the job:
`nt_qmm_spin()` for a batched dispatch, `nt_qmv_spin()` for a matvec. Both wait
loops read it as one relaxed load of a field published before the generation bump,
which is not the `pthread_once` round trip the hoisting comment was about.

    Qwen3-4B       prefill 26.2 -> 26.5    decode 8.4 -> 8.4
    Ministral-3B   prefill 30.65 -> 31.8   decode 10.3 -> 10.25
    Qwen3-30B-A3B  prefill 13.0 -> 22.35   decode 7.0 -> 7.45

**1.72x on the mixture.** Its feed-forward dispatches eight experts times three
matrices times thirty-six layers, so it was paying the thread creation 864 times
per forward where a dense body pays it 252. Decode is untouched on all three,
which is the separate budget doing its job.

Same continuation from both binaries on the 30B at 24 tokens, checked because a
1.72x jump is the shape of work being skipped. Gates: notorch_test 50/50 and
73/73, test_qmatmul 46/46 both machines, `NOTORCH_REFERENCE_OK` 0 diverged on all
three bodies, `NOTORCH_REPEAT_OK` on Qwen3-4B, Ministral and the 30B separately,
`JANUS_OK`, `RESONANCE_OK`, `NOTORCH_PARITY_OK (6 checks)`,
`NOTORCH_CONSUMER_OK (3 checks)`.

Caught before it shipped: the two new fields went in the middle of `nt_qjob_i8`
first, and the gathered-expert dispatch initialises that struct positionally, so
`slices` landed in `fnn`. Both test suites passed anyway — 46/46 and 50/50 — and
only a compiler warning about incompatible pointer types said anything. The fields
are last now, with a comment saying why they have to be.

Where the machine stands against llama.cpp on the polygon, 61-token prompt, six
threads:

                       notorch      llama.cpp
      Qwen3-4B         26.5 / 8.4   47.32 / 11.26
      Qwen3-30B-A3B    22.35 / 7.45 42.70 / 13.54

Still rows-only on the split. Their 16x16 two-dimensional chunking is the next
thing this entry did not do.

---

## 2026-09-13 — the activation tile is chosen from L2, and the bench overpromises by four

The tile loop is outside the row loop, so a pass over a row range costs each row's
own weights plus a walk over the whole activation slice. At `NT_QMM_TILE` 32 and
k=9728 that slice is 311 KB against 256 KB of L2 on the i5-8500T, so every row
fetched it from a shared L3 again — 4096 rows times 311 KB is 1.27 GB per matmul,
and the matmul takes 14.8 ms. 86 GB/s through one L3 that six cores share, which
is the shape of the 4.09x-of-5.56x pool scaling recorded yesterday.

`nt_qmm_tile(k)` halves the tile until `tile * k` fits under 200 KB. One threshold
from the cache, not a table. Six threads, m=4096, n=32, median of three:

           k=9728  k=14336  k=2560  k=2048  k=768
      8     132.2    131.7   131.1    62.9   78.9
      16    144.9    128.2   141.6    63.6   87.2
      32    121.4    113.8   140.9    64.6   90.3
    picks     16        8      32      32     32

Every pick is the best column. The tile stayed a compile-time array bound — only
the loop bound moved, at twelve sites, one line each.

Alternating builds, medians of three:

    k=9728   125.1 -> 141.2   1.13x
    k=14336  111.1 -> 129.1   1.16x
    k=2560, k=2048, k=768: unchanged, as the rule intends

### And the body gets a quarter of it

    Qwen3-4B       prefill 25.3 -> 25.5    decode 8.4 -> 8.4
    Ministral-3B   prefill 30.45 -> 30.7   decode 10.2 -> 10.2
    Qwen3-30B-A3B  prefill 13.0 -> 12.95   decode noisy, 6.6-7.8 either side

Section timings say where it went: `ffn matmul` 1557 -> 1499 ms, -3.7%, while
`qkv+bias` (369 -> 368) and `attn proj` (198 -> 196) do not move, which is correct
— their k is 2560 and the rule leaves their tile at 32.

3.7% where the bench said 13%, and the reason is the half of the trade the bench
cannot see: a tile of 16 against n=32 reads each row range's weights twice. In the
bench those 22 MB are hot from the previous repetition; in the body they are a
cold layer, read once per prefill and never again. The L3 saving is real and the
doubled DRAM read eats three quarters of it.

That is the third time this week a per-MAC benchmark pointed further than the body
would go — first m=4096 mistaken for an expert shape, then `NT_PREFILL_CHUNK`,
now this. The pattern is the same each time: the bench holds weights still and
measures arithmetic, the body streams weights and measures memory. It is still the
right instrument for choosing between two kernels on one shape; it is not an
instrument for predicting a body.

Nothing regressed and the gates hold: notorch_test 50/50 and 73/73, test_qmatmul
46/46 on both machines, `NOTORCH_REFERENCE_OK` with 0 diverged on all three bodies,
`NOTORCH_REPEAT_OK`, `JANUS_OK`, `RESONANCE_OK`, `NOTORCH_PARITY_OK (6 checks)`,
`NOTORCH_CONSUMER_OK (3 checks)`.

Left where it is: `NT_QMM_TILE_F`, the f16 path's own tile, is a fixed 8 and its
activation is four bytes a value, so at k=9728 its slice is the same 311 KB this
entry is about. Same rule would apply; not measured, not touched.

---

## 2026-09-13 — a frozen parameter took a slot it never had, and the step loops counted it

`nt_tape_param_frozen()` registers a parameter with `is_param = 1`, no grad and, by
design, no optimizer slot: `n_params` is not advanced and `adam[]` is not touched
(`notorch.c`, the INTENTIONAL comment in that function). The five loops that walk the
tape and address optimizer state — the two diagonal steps, `nt_tape_chuck_step`,
`nt_tape_accum_grads`, `nt_tape_apply_accum` — walked it with a running counter and
advanced that counter on every param without a grad ("keep slot alignment"), frozen or
not. So a frozen entry pushed every trainable parameter registered after it one slot to
the right: the first of them read the moments of its neighbour, the last one fell past
`n_params` and was never updated. molequla freezes two RRPRAM gates per layer through
this API, which means its low-rank factors after each gate were trained on foreign
moments from the child stage up, and the deepest ones not at all. The CUDA norm batch
in the Chuck step counted with its own, dense counter and disagreed with the update
loop by the same amount whenever a param had no grad.

Fix: the entry now carries its slot. `nt_tape_entry.slot` is the index into `adam[]` /
`chuck_params[]`, set by `nt_tape_param()` to the slot it allocates, `-1` by
`nt_tape_param_frozen()`, by every `nt_tape_record*` site and by `nt_tape_clear()`. All
five loops read `e->slot` and skip anything without one; the CUDA norm batch is indexed
by slot with NULL/0 for slots that have no grad this step (`gpu_nrm2_batch` already
skips those). `nt_tape_freeze_param(idx)` keeps taking the tape index and finds the
per-slot frozen flag through `e->slot` instead of reusing the tape index as a slot
index, which was only ever right when the parameter was the first entry on the tape.

Gate: `tests/test_notorch.c`, `frozen_param_keeps_chuck_slots` — W1 (slot 0), G frozen
(no slot), W2 (slot 1), gradient only to W2. On the unfixed tree it reads
`FAIL: W2 after a frozen param is updated (line 269)`, 49 passed, 1 failed; on the
fixed tree 50 passed, 0 failed, and W2's step counter advances in slot 1 while slot 0
does not move. `tests/test_rrpram_broadcast.c`, the one in-tree user of
`nt_tape_freeze_param`, passes with 0 fails. Strict `-Wall -Wextra -Werror` build of
`notorch.c` is clean. Measured on phone-1 (Galaxy A56, aarch64, OpenBLAS). The CUDA
path is edited for the same indexing and not compiled here; no CUDA host on this node.

Not changed in this entry, recorded for the next: optimizer slots outlive
`nt_tape_clear()` on purpose (a re-registration of the same shape inherits moments and
step count), so a test that compares `adam[i].t` must compare deltas; and
`nt_tape_destroy()` frees moments in a loop bounded by `n_params`, which a preceding
`nt_tape_clear()` has already zeroed, so a clear-then-destroy sequence abandons every
moment tensor.

---

## 2026-09-13 — rope and silu join the machine, and the chunk that looked right in the bench was wrong in the body

Went and read what Gerganov actually does, which was the right instinct. Two
things came back. `ggml/src/ggml-cpu/repack.cpp` carries `block_q4_Kx8` and
`ggml_gemm_q4_K_8x8_q8_K`: eight rows of weights interleaved into one block so a
single pass produces eight rows against one activation load. That is negative
result #7 from 09-12 — "two rows through one activation load", which lost by 30%
— done the way it has to be done. It lost because row-major weights make
multi-row blocking a strided-load problem; they changed the layout, not the loop.
Second thing: on this machine it does not matter. `GGML_CPU_REPACK=0` reads
47.56 t/s against 47.07 with it on, so their prefill here is the plain
`vec_dot_q4_K_q8_K` path, called per (row, column).

Which made the real comparison possible, thread by thread, Qwen3-4B Q4_K_M,
61-token prompt:

    threads    llama.cpp    notorch
      1           9.54        6.2
      2          18.83       11.1
      4          36.09       18.8
      6          47.67       23.7
    scaling      5.00x       3.82x

Two deficits, and they multiply to 2.01x, which is exactly the measured gap.

### The serial sections, closed

Amdahl on 3.82x gives a serial fraction of 11.4%; the single-threaded sections of
the profile — rope+kv 147 ms, silu 97 ms, rmsnorm 21, residual 7, of a 2540 ms
prefill — are 10.7%. Close enough to act on. Both loops are per token and touch
nothing shared, so both go through `nt_par_for` behind the same work gate
attention uses.

    rope+kv    147 -> 42 ms    silu    97 -> 36 ms

Qwen3-4B prefill 23.6 -> 24.65, Ministral 28.5 -> 29.5, both alternating runs.
Decode unchanged at 8.4 and 10.2 — the gate keeps n=1 on one core. The same rope
fan-out in `arch_olmoe.c` takes Qwen3-30B-A3B from 12.7 to 12.9 and its rope from
146 to 47 ms. Its silu is left alone deliberately: the grouped path calls it with
`cnt * FFN` around 3072 elements, 24 us a call, 4608 calls a prefill — six
`pthread_create`s would cost more than the work.

### And the negative result that matters more than the win

The bench says the column count decides the kernel's rate. Six threads,
m=4096, three runs, medians:

    k=9728    n=16  148.4    n=32  122.8      1.21x
    k=14336   n=16  129.1    n=32  113.3      1.14x
    k=2560    n=16  130.5    n=32  142.7

So a smaller column chunk should be worth a fifth of the FFN. `NT_PREFILL_CHUNK`
swept end to end says the opposite, monotonically:

    32 -> 25.0 t/s    20 -> 24.3    16 -> 23.0    12 -> 21.5    8 -> 18.0

The bench normalises by MACs and hides what the body pays: 61 tokens in chunks of
16 is four passes over 2.3 GB of weights instead of two. The rate per MAC went up
and the weight traffic went up faster. A per-MAC benchmark cannot answer a
question about a whole pass, and this is the second time this week a bench number
pointed the wrong way — the first was measuring m=4096 while believing it was
measuring an expert.

What the bench numbers do say is that the loss is cache blocking on one dimension.
The pool splits rows only, so a worker holds 42 rows of weights (230 KB) and the
whole activation slice (304 KB at n=32, k=9728) against 256 KB of L2 per core.
Blocking both dimensions — a row chunk small enough that its weights stay in L2
while the columns loop inside it — is the fix, and it is a change to the kernel's
loop nest rather than a constant. Named, not done.

Where the machine stands after this: pool scaling on a pure matmul is 4.09x of a
5.56x ceiling (the clock drops 3.44 -> 3.19 GHz from one thread to six), against
llama.cpp's 5.00x on the whole body.

Gates: notorch_test 49/49 and 73/73, `NOTORCH_REPEAT_OK` on both machines,
`NOTORCH_REFERENCE_OK` with 0 diverged on all three bodies, `JANUS_OK`,
`RESONANCE_OK`, `NOTORCH_PARITY_OK (6 checks)`, `NOTORCH_CONSUMER_OK (3 checks)`.

---

## 2026-09-13 — the Q4_K min term is a vector now: a fifth of every instruction gone, and one body that got slower for it

The two AVX2 Q4_K arms computed the min term as eight scalar multiplies, eight
adds and one `fmaf` per (block, column), to produce one float. At nb=56 and a
tile of 32 that is thirty thousand scalar operations per row against sixty-six
thousand vector ones — a third of the kernel's instructions for a scalar. ggml
has done it in four SSE operations for years, and the shape is available to us
for the same reason the main term's was: the mins are 6-bit and the per-32
activation sums fit int16 by construction, 32 values of at most 127 being 4064.
One `madd_epi16`, and the float accumulator stays a vector to the end of the row
the way `accv` already does.

Both arms changed together, because `tests/test_qmatmul` memcmps them: 46 of 46.

    kernel, one pinned core, i5-8500T
      m=4096 k=14336 n=8      22.0 -> 27.2 GMAC/s
      m=4096 k=14336 n=32     20.1 -> 25.6
      m=768  k=2048  n=8      24.0 -> 29.6      (a 30B expert's gate/up)
      m=2048 k=768   n=16     24.9 -> 32.0      (its down)
      m=2048 k=2048  n=16     26.0 -> 34.9

Faster at every shape measured, and at n=8 on one core the kernel is now ahead of
llama.cpp's on the same machine and the same shape: 27.2 against their 24.9
(`test-backend-ops perf -o MUL_MAT`, `taskset -c 0`).

### What it does to the bodies, including the one it hurts

61-token prompt, six threads, two runs each, alternating binaries:

    Qwen3-4B Q4_K_M        prefill 21.9 -> 23.9   decode 8.4 -> 8.4
    Ministral-3B Q4_K_M    prefill 27.3 -> 28.7   decode 10.2 -> 10.2
    Qwen3-30B-A3B Q4_K_M   prefill 13.4 -> 12.7   decode 6.95 -> 7.1

The MoE loses 5% of prefill and it is not noise: eight alternating runs in both
orders, 13.3-13.6 against 12.6-12.7, no overlap. Splitting the change in half
put it on the batched arm — a build with the new per-token arm and the old
batched one runs exactly at the old number.

What the counters say about the whole MoE run, old against new:

    instructions   137.4 -> 109.8 G    -20%
    uops executed  159.1 -> 134.7 G    -15%
    loads           39.7 ->  32.6 G    -18%
    cycles           66.4 ->  61.8 G    -7%
    resource_stalls.any  16.0% -> 19.7% of cycles

Everything the kernel is charged for went down. The one thing that went up is
backend occupancy, and it is not the store buffer (1.57 -> 1.38 G) and not
memory (`cycle_activity.stalls_mem_any` flat). The reading that fits: the new
inner loop carries two dependent accumulator chains where the old one carried a
vector chain beside scalar work on idle ports, and the 30B's down-projection has
k=768 — three blocks per row, nothing to hide the latency behind. The dense
bodies have k=9728 and k=14336 and do not care.

Four fixes tried and rejected, measured on the polygon:

1. **Thread count.** 1, 2, 4 and 6 threads all give 13.3 old / 12.7 new. Not the
    pool.
2. **Spin budget.** `NT_QMV_SPIN` at 500000 and 4000000: unchanged.
3. **Chunk granularity.** `NT_QMV_CHUNKS` at 4, 16, 32: 12.7, 12.7, 12.6.
4. **Register pressure.** Dropping `sv[8]` from the batched arm, so eight
    architectural registers stop being held across the column loop and the scale
    broadcast is rebuilt inline the way the per-token arm does it: MoE 12.6-12.7,
    dense 23.7-23.8. Exactly nothing.

The fix that would settle it — holding the row's mins in registers instead of a
stack array indexed by column — needs an array sized by `nb` in the hot kernel,
and that is a bigger restructuring than this change is. Left open and named.

### What it costs in bits

`harness/test_reference.sh` against llama.cpp on the polygon, both binaries, same
machine, same reference build:

    Qwen3-4B Q4_K_M       2 identical, 1 tie-break  ->  1 identical, 2 tie-break
    Ministral-3B Q4_K_M   1 identical, 2 tie-break  ->  2 identical, 1 tie-break
    Qwen3-30B-A3B Q4_K_M  3 identical, 0 tie-break  ->  3 identical, 0 tie-break

Zero diverged in all six. The min term's summation order moved by one ULP, one
greedy path per model crossed a tie, and it crossed in both directions.

Gates: notorch_test 49/49 and 73/73, test_qmatmul 46/46 on both machines,
`NOTORCH_REFERENCE_OK` on all three bodies, `NOTORCH_REPEAT_OK`, `JANUS_OK`,
`RESONANCE_OK`, `NOTORCH_PARITY_OK (6 checks)`, `NOTORCH_CONSUMER_OK (3 checks)`.

Still owed, unchanged: the NEON arms keep the per-32 shape and take none of this.
Noted in passing and not touched: `nsub` has been unused in the per-token AVX2
Q4_K arm since before this change.

---

## 2026-09-13 — attention was the one part of a layer not using the machine

Re-profiling after the three kernel changes moved the target. The FFN's share of
prefill fell from 62.3% to 55.3%, and attention rose from 9.1% to 15.1% — not
because it got slower, but because it never got faster. 357 ms then, 353 ms now,
while everything around it halved.

Then the number that named the cause: 414 million multiply-accumulates in 353 ms
is 1.17 GMAC/s, against roughly fourteen that one core of this machine can do in
f32. It was not slow arithmetic. **It was running on one core while every matmul
in the same layer ran on six** — the matvec pool owns the quantized work and
attention is f32 over the KV cache, so nothing owned it.

`nt_par_for` in `harness/runtime.c` is a pulled-chunk pthread fan-out for work
the matvec pool does not cover, and attention now goes through it per head. Heads
are independent and write disjoint slices of the output, so this changes no
arithmetic at all — and the reference agrees: 2 identical / 1 tie-break on
Qwen3-4B, 1 / 2 on Ministral, 3 / 0 on the mixture, the same verdicts to the
letter as before the change.

    attention in prefill   353 ms -> 84 ms      15.1% -> 4.0%

    prefill / decode, 53-token prompt, six threads, i5-8500T
      Qwen3-4B Q4_K_M       19.3 / 8.7   ->  22.0 / 8.7
      Ministral-3B Q4_K_M   24.2 / 10.6  ->  27.7 / 10.5
      Qwen3-30B-A3B Q4_K_M  12.3 / 7.7   ->  14.0 / 7.9

Against llama.cpp on the same machine, prefill is now 2.26x, 2.19x and 2.29x
behind, from 2.6x, 2.5x and 2.6x.

**Threading decode was a regression and the first version shipped it.** At one
row per head the work is a single dot over the cache, and waking five threads
thirty-six times per token cost more than it saved: decode went 8.8 to 6.9 t/s.
The gate is now the work — `n * (pos0 + n) * HD` against 65536 — and not the head
count, which is always 32 and therefore always looked like enough.

Also measured and worth keeping as a number rather than a belief: the same
attention loop was doing a `calloc` and a `free` per (position, head), 61
thousand allocations in one prefill. Removing them moved 359 ms to 353 — within
noise. The allocator was not the problem; it just looked like it.

Gates: `test_qmatmul` 46/46 on both machines, notorch_test 49/49 and 73/73,
`NOTORCH_PARITY_OK (6 checks)`, `NOTORCH_REPEAT_OK (3 checks)`, `JANUS_OK`,
`RESONANCE_OK`, `NOTORCH_REFERENCE_OK` on all three bodies.

---


## 2026-09-12 — the 2.4x is the activation layout, and a prototype of the reference's puts 1.37x of it on the table

Seven attempts at the kernel measured to nothing or worse. Reading
`ggml_vec_dot_q4_K_q8_K` in the reference — `ggml/src/ggml-cpu/arch/x86/quants.c`
— said why, and it is not instruction selection.

**Their quantized activation carries one float scale per 256 values; ours carries
one per 32.** `block_q8_K` is `{ float d; int8 qs[256]; int16 bsums[16]; }`;
`nt_quant_act_q8` writes a scale every 32. That single difference decides the
whole shape of the kernel:

    llama.cpp                            notorch
    p16 = maddubs(q4, q8)                p16 = maddubs(q4, q8)
    p16 = madd_epi16(scale, p16)   <---  madd_epi16(ones, p16)
    sumi += p16                          hadd tree -> 8 scalars
    ...once per block:                   ...per sub-block:
    acc = fmadd(d*dy, cvt(sumi), acc)    8 scalar FMAs with 8 float scales

With one activation scale per superblock the sub-block scale can be an int16
inside `madd_epi16`, so the scaling costs nothing extra and a whole 256-weight
block drains with one `cvtepi32_ps` and one `fmadd`. With eight activation scales
per superblock, eight different floats have to multiply eight different sums, and
they have to come out to scalars first — which is the hadd tree and the eight
FMAs that `perf` has been pointing at all along, correctly, while every attempt
to remove them in place made things slower.

### Prototyped and measured

`tests/bench_qmatmul.c` now carries a q8_K-style activation and a kernel in that
shape, beside the shipped one, on the same weights:

    m=4096 k=14336 n=8, one thread     14.0 -> 19.7 GMAC/s   1.37x
    m=4096 k=2048  n=32, one thread    14.8 -> 20.2 GMAC/s   1.37x

The error is what a coarser activation scale costs and not a defect: RMS 5.99
against an output RMS of 994, so 6.0e-03 relative at k=14336 and 4.4e-03 at
k=2048. (An earlier reading of "worst relative 604" was a near-zero denominator
on random weights, which is why the metric is now against the RMS.)

Two of the 1.37x are separable and both were needed: the integer-domain scale is
worth about 1.20x, and keeping the float accumulator a vector across the whole
row — one horizontal sum per (row, column) instead of one per block, 56 of them
saved at k=14336 — is the rest.

### What it would cost, and what it would not

It is 1.37x of a 2.4x gap, so it does not close it; something else is worth the
remaining 1.75x and is not yet identified.

It changes numbers. Every Q4_K matmul would move by ~5e-3 relative, which means
every model's output bits move. `test_qmatmul` compares batched against
per-token and stays green if both change together. `test_reference` against
llama.cpp is the real arbiter, and moving toward their layout should not hurt
that — but that is a prediction and it would have to be measured on all three
bodies before the change is worth anything.

It does not touch the goldens. Resonance's file is F16, which the integer entry
refuses, so it runs the exact path; Janus's gate builds with
`JANUS_EXACT_MATVEC`, which forces the same. Restricting the change to Q4_K
leaves Q8_0 — and therefore Janus's shipped path — alone as well.

Nothing is changed in the shipped kernels. This is a measurement and a decision
to put to the maintainer: 1.37x for 5e-3 of relative error on one dtype.

---


## 2026-09-12 — two quantizations looked like a broken kernel and the tokenizer had done it

The reference gate re-anchors on the reference's own text, and text handed back as a prompt is
tokenized again. That caveat was written into the file when the gate was built. It came true
the same day, and it did not look like a tokenizer problem at all: `qwen05b_q4km` reported
DIVERGED with the forced next token agreeing at only 1 of 3 points, and a probe at nine points
along the same answer put it at 4 of 9 — while the same organism in Q4_0 sat at 9 of 9. That is
a clean accusation against the Q4_K path, and it was wrong. Q5_0 of the same organism measured
3 of 9 on that prompt, which no story about K-quants explains.

What the two failing runs had in common was the character in the reference's answer. Ours and
the reference split `" \u2460"` differently — 2858,239,254 here against 220,48312,254 there —
while the same codepoint alone splits identically in both. The space is the whole difference.
That codepoint is Unicode category No, a number; this tree's pre-tokenizer treats everything
above 0x80 as a symbol, and the qwen2 alternative for a run of symbols may absorb a preceding
space where the one for numbers may not. It is the `\p{L}` and `\p{N}` gap that PR #70 wrote
down as the blocker for the last two qwen2 divergences, now with a two-character reproducer.

So the gate checks it. Before asking whether two implementations compute the same thing, it
asks whether they were handed the same thing: the anchor goes through both tokenizers and a
mismatch reports TOKENIZER, which is neither colour and points at the real difference instead
of accusing the kernel. The cross-check needs `llama-tokenize`; without it the gate still runs
and says in its output that anchors are not cross-checked, because a gate that quietly drops a
check is worse than one that never had it.

With it, the same two files read 0 diverged and 2 inconclusive. Across five models and ten
prompts: 28 identical, 19 tie-break, 0 diverged, 3 inconclusive, 53 of 57 forced points agreed.
Not loading Qwen3's QK norm still turns all ten DIVERGED with 0 of 30 forced points, so the new
verdict hides nothing.

A first reading blamed the Q4_K changes that arrived from the other machine the same morning.
Building this tree's previous revision and running the same case produced byte-identical output
to the current one, which ended that theory before it reached a commit message.

---

## 2026-09-12 — correcting the 1.89x: per core it is 2.4x, and the bench was timing its own setup

The entry below reports the kernel as 1.89x behind llama.cpp's and concludes
that more than half the end-to-end gap lies outside the matmul. The first number
is wall throughput at unequal core counts and I published it without checking
the second axis. Corrected here.

`bench_qmatmul` spent most of its life building weights — one `rand()` per byte,
single threaded, 33 MB at the larger shapes — so `time -v` was reporting a CPU
percentage that belonged to the setup rather than the kernel. It now probes one
call and picks a repetition count that puts two seconds of work in the timed
region, which makes the percentage mean something.

    MUL_MAT q4_K, m=4096 k=14336 n=8, i5-8500T, same machine
      llama.cpp   132 GMAC/s at 370% CPU   =  35.7 GMAC/s per core
      notorch      70.7 GMAC/s at 475% CPU =  14.9 GMAC/s per core
      1.85x on the wall, 2.4x per core

Both numbers are true and they say different things. The wall figure is what a
caller sees when the pool can have the machine; the per-core figure is the
kernel's own efficiency, and that is the one that was 1.4x in the earlier reading
because our CPU percentage was contaminated. Their figure does not move with
`GGML_N_THREADS` or `OMP_NUM_THREADS` — 264 GFLOPS at 4 and at 6 alike — so it is
whatever `test-backend-ops` sets internally, and the comparison is per core
rather than per configuration.

**What survives from the earlier conclusion, and what does not.** With matmul at
roughly 85% of our prefill and a 2.4x kernel, a perfect thread engagement would
put us near 27 t/s against llama.cpp's 49.63 — so there is still something
outside the kernel, but it is smaller than "more than half" and I cannot split it
cleanly without profiling their graph the way I profiled ours. The honest
statement is: the kernel is 2.4x behind per core, that does not account for all
of 3.58x, and the remainder is not yet measured.

Also removed: `bench_qmatmul` the binary, which a `git add -A` had committed. The
rule against generated binaries is in this repository's agent rules; the polygon
found it as `Exec format error` on a checkout that had never built the file.

---


## 2026-09-12 — the kernel is 1.9x behind llama.cpp's, not 3.6x, and seven ideas about the difference were wrong

The end-to-end gap on prefill is 3.6x and it had been standing in for the kernel's
gap, which nobody had measured. `test-backend-ops perf` benchmarks one ggml
operation at a time, so the comparison exists and only had to be run.

    MUL_MAT q4_K, m=4096 k=14336 n=8, i5-8500T, same machine
      llama.cpp   261.94 GFLOPS = 131 GMAC/s
      notorch      69.2 GMAC/s
      1.89x

So **more than half the end-to-end gap is outside the matmul**. The profile puts
62.3% of prefill in the FFN and that is where the attention has been, but a
kernel 1.9x behind cannot account for a body 3.6x behind. The rest is in
attention, the projections, the rope, and whatever else the graph does between
them — none of which has been looked at.

### Seven negative results, in order

Everything below was built, measured on the polygon, and reverted. They are
worth as much as the two that worked, because each one closes a direction.

1. **Hoisting the nibble unpack** out of the column loop, eight vectors held
   across the tile. 11.6 t/s before, 11.6 after.
2. **A wider tile.** `NT_QMM_TILE` at 32, 64, 128 reads 11.6, 11.6, 11.3.
3. **Dropping the bit-exact float tail** for an independent sum, which would have
   cost `test_qmatmul` its memcmp. 11.6 t/s. There was no trade to offer.
4. **Removing the hadd tree**, keeping sub-block sums in a float vector and
   draining once per row. 0.81x, and the prototype was also wrong.
5. **Converting SUM(qa) to float once per column** instead of once per row —
   `perf` had put 23.7% of the kernel in two `vcvtsi2ssl`. 14.8 -> 13.8 GMAC/s.
6. **Four accumulators in the tail**, breaking the FMA dependency chain that
   `perf` put at 24.49%. 14.8 -> 12.4 GMAC/s.
7. **Two rows through one activation load**, the textbook register-blocking move,
   bit-exact against the shipped kernel and measured twice: 0.70x, and 0.60x
   after the prototype's own scale unpack was hoisted where the shipped kernel
   has it.

Five and six are the interesting pair: `perf annotate` attributed 48% of the
kernel to those instructions and removing either made it slower. On an
out-of-order core a sample lands where the stall resolves, not where it started —
the conversions were filling issue slots and the FMA chain was not the thing
being waited on. I read the profile as a cause and it was a symptom, twice.

Seven is the one that should have worked. Activations are two thirds of the loads
in the inner loop and do not depend on the row; sharing them across a pair is the
standard answer. It loses by a third, bit-exactly, at every shape tried.

### What did work, and what is left

The two wins today were both structural and both removed something rather than
rearranged it: a software f16 conversion that was a function call on hardware
with the instruction, and two arrays that lived on the stack because a variable
index made them addressable. 12.1 -> 14.8 GMAC/s, 9.7% -> 13.2% of the ISA
ceiling.

`tests/bench_qmatmul.c` now takes `n` and `k` so any shape can be put beside
`test-backend-ops`, and carries no prototypes — the two it held were measured and
rejected, and a rejected prototype in the tree is a claim nobody re-checks.

The next thing is not the kernel. It is the 62.3% figure: if the FFN matmul went
to zero, prefill would go from 13.9 t/s to about 36, and llama.cpp is at 49.63.
Whatever explains the rest is in the part of the graph nobody has profiled
against a reference.

---


## 2026-09-12 — perf found in one pass what four guesses had missed: a software f16 and a spilled array

`perf_event_paranoid` went to 1 on the polygon and the counters opened. IPC on
the batched matmul is 1.98 on a four-wide core with 860k cache misses in a
one-second run, so nothing is waiting on memory — it is instruction count, which
is what callgrind had already said. What the counters and `perf annotate` added
was *which* instructions.

### Two findings, both the same shape as the AVX2 one

**The f16 conversion was software, on hardware that has the instruction.**
`nt_f16_to_f32` had an aarch64 arm using the FCVT the chip has had since armv8,
and everything else fell to a twenty-instruction shift chain with a loop in it
for subnormals. x86 has had `vcvtph2ps` since Ivy Bridge and every AVX2 part
carries F16C, so that chain was running on machines that could do it in one
instruction — and being *called*, not inlined, because a function that size is
past the inliner's budget. The disassembly of `nt_q4_k_rows_i8n` had
`call nt_f16_to_f32` in it twice per weight block: 65536 calls in one
4096×2048 matmul that should have been 65536 instructions. `nt_get_scale_min_k4`
was a call for the same reason, eight more per block.

`-mf16c` joins `-mavx2 -mfma` in the host detection, both helpers are inline, and
the kernel's disassembly has no calls left but the stack-protector check.

**The eight sub-block sums were living on the stack.** `perf annotate` on the hot
loop:

    vmovdqa (%rsi), %ymm6
    vpand   (%rsi), %ymm4, %ymm0      <- reloads what is already in ymm6
    vpmaddubsw -0x20(%rax), %ymm0, %ymm0
    vpmaddwd   %ymm3, %ymm0, %ymm0
    vmovdqa %ymm0, -0x40(%rcx)        <- spills the sum
    ...
    vphaddd 0x2a0(%rsp), %ymm7, %ymm1 <- and the drain reads it back

`__m256i s8[8]` and `__m256i qsv[4]` are arrays written through a variable index,
so the compiler made them addressable and put them in memory — sixteen memory
operations per (block, column) that exist only because of the index. Unrolled
into named variables: eight live vectors plus temporaries fit sixteen registers,
the arithmetic and its order are unchanged, and the disassembly now has zero
spills and zero hadds reading the stack.

### What it bought

    kernel, one thread, i5-8500T at 3.5 GHz
      12.1 -> 12.5 GMAC/s   f16c + inline
      12.5 -> 14.8 GMAC/s   unrolled
      9.7% -> 13.2% of the 112 GMAC/s ceiling

    prefill / decode, 53-token prompt, six threads
      Qwen3-4B Q4_K_M       12.4 / 6.2  ->  13.9 / 7.4
      Ministral-3B Q4_K_M   15.5 / 7.4  ->  17.3 / 9.0
      Qwen3-30B-A3B Q4_K_M   9.6 / 6.3  ->  10.6 / 6.9

Decode gained more than prefill from the f16 change and nothing from the unroll:
the per-token kernels have no column loop and the compiler was already keeping
their arrays in registers — checked, zero spills in both `nt_q4_k_rows_i8` and
`nt_q6_k_rows_i8`. That trick is spent.

Against llama.cpp on the same machine and threads: prefill 3.6x behind where it
was 4.3x, decode 1.5x where it was 1.6x. Where this session started, on the same
file and machine, was 3.3 and 2.2 t/s.

`test_qmatmul` 46/46 on both machines — the equality with the per-token kernel
survived all of it, which is what says none of this changed the arithmetic.
notorch_test 49/49 and 73/73, `NOTORCH_REFERENCE_OK` on Qwen3-4B and on the 30B,
neo unmoved.

---


## 2026-09-12 — the kernel is at ten percent of the instruction set, and four guesses about why were wrong

End-to-end timings say prefill is 4.3x behind llama.cpp and cannot say where it
goes, because they carry attention, the router and the memory system with them.
`tests/bench_qmatmul.c` asks the narrower question: how much of the machine does
the batched packed matmul actually use. The ceiling in it is arithmetic rather
than a guess — one `_mm256_maddubs_epi16` takes 32 int8 pairs and one
`_mm256_madd_epi16` folds them, so a sub-block of 32 weights costs two vector
instructions, and the bench divides by cores × clock × 32.

    q4_k batched  m=4096 k=2048 n=32, one thread, i5-8500T at 3.5 GHz
      10.8 GMAC/s — 9.7% of the 112 GMAC/s the instruction set allows

So the kernel is a long way from the machine, not near it. Threading is not the
problem: six cores give 49.2 GMAC/s, 4.6x of one.

### Four hypotheses, measured, all wrong

**The nibble unpack.** `lo` and `hi` were rebuilt per column — 32 times per block
at a tile of 32. Hoisted them into eight vectors held across the column loop:
11.6 t/s of prefill before, 11.6 after. The compiler was already doing it, or the
ALU work is free beside the loads. Branch deleted.

**The tile width.** At 53 tokens a tile of 32 reads the weights twice. `NT_QMM_TILE`
at 32, 64 and 128 reads 11.6, 11.6 and 11.3 t/s. Wider is not better; 128 is worse.

**The bit-exact float tail.** Eight dependent scalar FMAs per block are forced by
`test_qmatmul`'s memcmp against the per-token kernel, and I expected to be putting
a trade to Oleg. Replaced with an independent sum that breaks the equality: 11.6
t/s. **The contract costs nothing.** There is no trade to offer.

**The hadd tree.** Six dependent horizontal adds and two permutes drain eight
sub-block dots per (row, column, block), and the scale is a scalar, so the sum is
distributive and the drain is avoidable: convert each sub-block's lanes to float,
multiply by its coefficient, accumulate in a float vector, drain once per row. The
prototype ran at **0.81x** — slower — and was also wrong (worst relative 11.2, a
defect in the prototype's own half-float read). Slower and wrong; the idea is not
salvaged by fixing the second.

### What the instruction count says

`perf` is closed on that machine (`perf_event_paranoid` is 4, and lowering it is
root's decision), so callgrind, which needs no privilege:

    nt_q4_k_rows_i8n   1,132,513,899 instructions   32.75% of the run
      => 216 instructions per (block, column), for 256 MACs

Sixteen would do the MACs. So it is instruction count, not stalls, and there are
thirteen instructions of overhead for every one that multiplies.

One of them was visible immediately. The tail recomputed `d * ls[s]` and
`dmin * lm[s]` inside the column loop — sixteen int-to-float conversions and
sixteen multiplies, redone for every one of 32 columns against the same block of
weights. They do not depend on the activation. Hoisted into two arrays built once
per block, through a helper that takes the products already formed, so the
rounding is unchanged and the memcmp holds: `test_qmatmul` 46/46.

    kernel      10.8 -> 12.1 GMAC/s      9.7% -> 10.8% of the ceiling
    Qwen3-4B    11.6 -> 12.4 t/s prefill
    Ministral   14.1 -> 15.5
    Qwen3-30B    9.4 ->  9.6

Decode is untouched at 6.2, 7.4, 6.3 — the per-token kernel has no column loop to
hoist out of. `NOTORCH_REFERENCE_OK` on both bodies checked, notorch_test 49/49
and 73/73, test_qmatmul 46/46, neo unmoved.

Seven percent for two lines, and the number that matters is the other one: 216
instructions per block-column, now somewhat fewer, against 16. The rest of that
is measurable the same way and has not been looked at yet.

---


## 2026-09-12 — the mixture's prefill, second attempt: 7.8 to 9.4, and a correction

**First, the correction.** The entry below this one says the expert grouping was
reverted. It was reverted on the branch, by a reset, and the commit that carried
it — `04d1996` — had already reached `main` through the merge. So `main` has been
running the 3.3 t/s version since, and the log said otherwise. A reset is not a
revert once someone else has pulled, and "reverted" is a claim about the tree
rather than about a branch.

The repair is the thing itself rather than a revert, because the diagnosis was
right and the fix was one entry point away.

`nt_qmatmul_i8` is now two halves. `nt_quant_act_batch` quantizes a tile of
activations into buffers the caller owns; `nt_qmatmul_i8_pre` is the batched
matmul with that setup lifted out. The old entry is those two plus the mallocs,
so the paths cannot drift, and everything else in the tree sees no change:
notorch_test 49/49 and 73/73, test_qmatmul 46/46 on both machines, and
`test_quantize` still failing Q8_0 at 2.081e-04 over 2.067e-04 on this laptop —
verified against `684e6f0` without the split, which fails at the same number.

The mixture then quantizes its layer input once and hands every expert a gather
of the columns that chose it. A column is `k` bytes plus two small arrays; the
matmul that follows dwarfs it. What used to cost three mallocs and a
re-quantization of two positions per expert now costs a memcpy and a dispatch.

    Qwen3-30B-A3B Q4_K_M prefill, 53-token prompt, six threads, polygon
      no grouping          7.8 t/s
      grouping, per-call   3.3 t/s
      grouping, shared     9.4 t/s

Decode is untouched at 6.3, which is expected: at one position there is nothing
to group and the path is not taken. The dense bodies are untouched too —
Qwen3-4B still 11.6 t/s of prefill. Correctness holds where it matters:
`NOTORCH_REFERENCE_OK (3 identical, 0 tie-break)` on the 30B, which is what says
the contributions are still summed in slot order after being computed out of it.

Against llama.cpp's 31.99 the mixture is 3.4x behind where it was 4.1x. Not
measured and worth naming: whether a wider prefill chunk helps. At 53 tokens the
whole prompt is one chunk at 64 and at 128 alike, so the two read the same 9.4
t/s and the question is still open.

---


## 2026-09-12 — the mixture's prefill: grouping by expert, measured, and 2.4x slower

The batched kernels moved the dense bodies and left the mixture at 7.8 t/s of
prefill against llama.cpp's 31.99, because a mixture reads a different eighth of
the layer per position and a tile of activations has nothing in common to hoist.
The known answer is llama.cpp's `ggml_mul_mat_id`: invert the loop, collect the
positions that chose each expert, read that expert once for all of them.

Built and measured rather than assumed. Routing runs for the whole chunk first,
each position's eight results are kept apart and summed afterwards ascending by
slot — the order the per-position path adds them in, so the arithmetic is the
same float. It is: `NOTORCH_REFERENCE_OK (3 identical, 0 tie-break)` on the 30B
with the grouping in.

**And prefill went from 7.8 t/s to 3.3.**

The reason is dispatch, not arithmetic. With 32 positions choosing 8 of 128
experts there are about two positions per expert, and every expert costs a full
`nt_qmatmul_i8` call: a malloc for the quantized activation, a malloc for the
scales, a malloc for the block sums, and a wake of the thread pool. Three calls
per expert, up to 128 experts, 48 layers — against 320 dispatches for the whole
chunk before. The fixed cost of a call is larger than two positions of work.

Reverted. The measurement is the deliverable: **grouping by expert does not pay
until the activation quantization is shared across the group.** What that needs
is an entry this library does not have — a batched matmul that takes activations
already quantized, so a chunk is quantized once and every expert reads its own
columns out of that. `nt_qmatvec_i8_rows` takes pre-quantized input but is a
single row range with no tile, and rebuilds the block sums per call besides.

Named and not attempted here. It is the same shape of work as the two batched
arms added today, one level lower down.

---


## 2026-09-12 — prefill: the batched kernels were all NEON, so x86 read the weights once per position

Every `*_rows_i8n` in this file — the batched entry points, the ones that carry a
tile of activations through one pass over the weights — was written under
`#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)` with a scalar
fallback. There was no x86 arm at all. So on Linux, decode had a vector kernel
and prefill walked the scalar loop, streaming the whole weight matrix once per
position, which is the thing `nt_qmatmul_i8` exists to avoid.

Profiled first, on the AVX2 build so the decode work was already vectorised:
prefill on a 53-token prompt spent 69.5% in the FFN matmul, 13.0% in qkv, 6.8%
in the attention projection, 6.6% in attention itself. Nowhere else to look.

Two arms added, Q4_K and Q6_K, each modelled on the per-token AVX2 kernel beside
it. What is hoisted is what the per-token kernel repeats per position: for Q4_K
the four nibble loads and the eight 6-bit (scale, min) unpacks, for Q6_K the -32
bias reconstruction. The loaded halves stay in registers across the column loop
and the derived weight vectors are rebuilt per column rather than held — holding
them spills on sixteen registers, and an AND plus a shift is cheaper than the
reload that spilling costs.

The float tail in both is the per-token tail unchanged: same helper, same
ascending sub-block order, per column. `tests/test_qmatmul` compares batched
against per-token with `memcmp`, and folding a pair of sub-blocks into one add is
exactly what put seven Q6_K cases red earlier today. Red hand on the new arm:
folding the pair returns those same seven failures; unfolded, 46 of 46.

Prefill on the polygon, same 53-token prompt, six threads, second run in one
process, i5-8500T:

    Qwen3-4B Q4_K_M       6.3 -> 8.6 (Q4_K arm) -> 11.6 t/s   1.84x
    Ministral-3B Q4_K_M   7.5 -> 10.0           -> 14.1 t/s   1.88x
    Qwen3-30B-A3B Q4_K_M  6.8 -> 7.5            ->  7.8 t/s   1.15x

**The mixture barely moved, and that is the next thing rather than a
disappointment.** Its feed-forward does not go through the ordinary batched
dispatch: eight experts are chosen per token out of a hundred and twenty-eight,
so the weights are gathered through the `slices` path, and a tile of activations
that each picked different experts has nothing in common to hoist. Whatever the
answer is, it is not this kernel.

Against llama.cpp on the same machine and the same six threads, `llama-bench`
`pp32`: 49.63 for Qwen3-4B, 60.68 for Ministral, 31.99 for the 30B. Prefill is
now 4.3x behind on the dense bodies where it was 7.9x, and 4.1x on the mixture.
Decode is unchanged by this — 6.3, 7.2, 6.3 t/s against llama.cpp's 11.10, 13.14,
13.12.

`NOTORCH_REFERENCE_OK` on all three afterwards, unchanged from before the
kernels: 2 identical and 1 tie-break on the two dense bodies, 3 identical on the
mixture.

Gates: polygon `make test` all green, `test_qmatmul` 46/46. neo unmoved —
`NOTORCH_PARITY_OK (6 checks)`, `NOTORCH_REPEAT_OK (3 checks)`,
`NOTORCH_CONSUMER_OK (3 checks)`, `JANUS_OK`, `RESONANCE_OK`, notorch_test 49/49
and 73/73, test_qmatmul 46/46, `test_quantize` still red at Q8_0 2.081e-04 over
2.067e-04 on this laptop and green on the polygon.

---


## 2026-09-12 — the AVX2 kernels had never been compiled, and turning them on found a Q6_K that had never been run

`notorch.c` carries an AVX2+FMA integer kernel for every quantized dtype, each
guarded by `#if defined(__AVX2__) && defined(__FMA__)`. Neither macro is defined
by default on x86-64, and the flags that define them appeared only in the SIMD
test and bench targets — never in `CFLAGS`. So on every Linux machine this
library has ever run on, it shipped its scalar fallback, and the kernels written
for those machines were compiled out of the binary. The ARM side has detected
its host's features since it was written (`Makefile:49`); x86 was never asked.

Measured before anything was changed, Qwen3-4B Q4_K_M on the polygon, an
i5-8500T with six cores and no AVX-512, two runs in one process so the first
one's page faults are not in the number:

    scalar     prefill 3.3 t/s   decode 2.2 t/s
    -mavx2 -mfma   prefill 5.2       decode 6.9

A profile of the scalar decode says why there was nowhere else to look: FFN
matmul 59.9%, head 21.6%, qkv 10.9%, attention projection 5.9% — 98.3% of the
wall clock inside the quantized matvec.

The Makefile now detects AVX2 and FMA from the host and then from the compiler,
the way the ARM block does, because `-mavx2` on a pre-Haswell machine produces a
binary that dies on its first vector instruction. `X86_SIMD=0` skips it.

### And it turned seven cases red

With AVX2 on, `test_qmatmul` went to 39 of 46: every Q6_K case in the i8 pair,
`nt_qmatvec_i8` against `nt_qmatmul_i8`, failing a `memcmp`. Reproduced on
`origin/main` with the flags passed by hand, so it is latent and not new — it
had simply never been possible to see, because nobody had built the library with
AVX2.

The cause is one expression. On x86 the batched Q6_K kernel is the scalar one,
and the per-token kernel with AVX2 folded a pair of sub-blocks into a single
add:

    acc += d * dab[...] * (sc[j0] * t[g] + sc[j0+1] * t[g+4]);

where the scalar walks sub-blocks one at a time through `nt_q6k_acc`. Same
arithmetic, different order, different last bit. Measured on the test's own
weights at m=128 k=512 n=32: 3138 of 4096 outputs differ, worst absolute
7.32e-04 on values near 1294, worst relative 3.79e-04. That is ordering, not
error — and equality remains the right bar precisely because it is reachable:
without AVX2 the two agree exactly.

Unfolded into two sequential `nt_q6k_acc` calls in the same ascending order. The
activation scale is shared by both halves of a pair — `j0` is even, so `j0/2`
and `(j0+1)/2` are both `n/32 + g`, which is the index `dab` already had. Red
hand: putting the paired add back returns exactly seven failures, all dtype=14.

It costs about three percent: decode 6.9 t/s with the fold, 6.7 without it. Paid.

### Where the three bodies stand against llama.cpp

Same machine, six threads on both sides, temperature 0. notorch is the second
run in one process; `llama-bench` is its own repetitions.

    Qwen3-4B Q4_K_M      notorch  prefill 5.3   decode 6.7    llama.cpp  49.63   11.10
    Ministral-3B Q4_K_M  notorch  prefill 6.8   decode 7.9    llama.cpp  60.68   13.14
    Qwen3-30B-A3B Q4_K_M notorch  prefill 4.3   decode 7.1    llama.cpp  31.99   13.12

Decode is now 1.5x to 1.9x behind where it was 5x. Prefill is 7x to 9x behind and
is the next thing: `qmm` reaches a batched kernel for f16 and for the ARM i8mm
path, and on x86 it walks the per-token kernel once per position.

The 30B holds 17.32 GiB resident of 28.70 available.

One honest change in the output: Ministral read 3 identical against llama.cpp on
the scalar build and reads 2 identical, 1 tie-break on the AVX2 one. Different
last bits are enough for one prompt to part and agree again from the reference's
own context. `NOTORCH_REFERENCE_OK` on all three either way.

Gates: polygon `make test` all green including `test_qmatmul` 46/46 and
`test_quantize` 3 of 3 — that last one fails on this laptop at Q8_0 2.081e-04
over 2.067e-04 and passes on the polygon, which says the bound is tighter than
one of the two BLAS backends and is not chased here. neo unmoved:
`NOTORCH_PARITY_OK (6 checks)`, `NOTORCH_REPEAT_OK (3 checks)`,
`NOTORCH_CONSUMER_OK (3 checks)`, `JANUS_OK`, `RESONANCE_OK`, notorch_test 49/49
and 73/73, test_qmatmul 46/46.

---


## 2026-09-12 — Qwen3-MoE: thirty billion parameters, byte-identical to llama.cpp

`Qwen3-30B-A3B-Base.Q4_K_M` — 48 layers, 128 experts per layer, 8 used, 18.5 GB
on disk — now runs, and against `llama-simple` it reads **3 identical, 0
tie-break, 0 diverged**. Tokenizer identical on all eight strings. 17.31 GiB
resident of 29.43 available on the polygon, prefill 2.4 t/s and decode 2.7 t/s
on an i5-8500T with no AVX-512.

It lives in `arch_olmoe.c`, for the reason qwen3 lives in `arch_llama.c`: the
tensor names are the same to the letter, and what differs is two switches read
at load. Both of those turned out to be load-bearing, and neither is visible in
the output.

**The QK norm is per head, not per projection.** OLMoE normalises Q and K whole
with a `[q_dim]` weight; Qwen3-MoE ships `[head_dim]` and normalises each head,
the shape qwen3 already uses. That is read off the tensor's own length rather
than off the name, and a length that is neither is a refused load. Red hand:
forcing the whole-projection reading gives **3 diverged of 3**, forced next
token 1 of 9.

**The chosen weights are renormalised.** llama.cpp passes `norm_w = true` for
this family at `src/models/qwen3moe.cpp:144` and `false` for OLMoE. Nothing in
either GGUF records it, so the name decides and the reference line sits in the
comment. Red hand: taking the probabilities as they stand gives 1 identical, 1
tie-break, 1 diverged, forced next token 2 of 6 — which is exactly the shape of
a defect that a single prompt would have called a pass.

One more thing the file forced: `qwen3moe.feed_forward_length` is 6144, the
dense-equivalent width, while an expert is 768
(`ffn_gate_exps ne=[2048,768,128]`). The expert's own key wins where the file
carries one. This would not have been silent — the stack-geometry check
already in the loader would have caught 6144 × 128 against the real rows — but
it would have blamed the expert count for a feed-forward mistake.

The expert-count keys are now read as `<arch>.expert_count` rather than
`olmoe.expert_count`, because this loader answers to two names and a hardcoded
prefix reads as "no experts" on the other one.

Gates: on the polygon `NOTORCH_REFERENCE_OK (3 identical, 0 tie-break)`,
`NOTORCH_REPEAT_OK`, `NOTORCH_TOKENIZER_OK (8 checks)` on the 30B; on this
laptop `NOTORCH_PARITY_OK (6 checks)`, `NOTORCH_REPEAT_OK (3 checks)`,
`NOTORCH_CONSUMER_OK (3 checks)`, `JANUS_OK`, `RESONANCE_OK`,
`NOTORCH_TOKENIZER_OK (8 checks)`, notorch_test 49/49 and 73/73, test_qmatmul
46/46. `test_quantize` still FAILs Q8_0 at 2.081e-04 over 2.067e-04, unchanged
since `cd659e8`.

Not measured: llama.cpp's own throughput on the same file on the same machine.
The numbers above say what this tree does on this box and nothing about how it
compares.

---


## 2026-09-12 — the polygon: parity with llama.cpp on qwen3 and mistral3, and three gates that had only ever run on a Mac

First run on `polygon` — Ubuntu, i5-8500T, six cores at 2.1 GHz, no AVX-512, 31 GB
with 29 free, OpenBLAS, gcc 13.3. Three GGUFs were already on the disk, so
nothing was downloaded: Qwen3-4B-Base Q4_K_M, Ministral-3-3B-Base Q4_K_M, and
Qwen3-30B-A3B-Base Q4_K_M. llama.cpp was there too, built, just not on `PATH`,
which is why `command -v` said it was absent.

### What the harness got right on someone else's weights

Qwen3-4B Q4_K_M, one day after the family landed, against llama-simple:
**2 identical, 1 tie-break, 0 diverged**, forced next token 3 of 3. Tokenizer
identical on all eight strings. That also closes a check that could not be made
on this laptop: every GGUF here has an undeclared BOS, so nothing here proved
`test_reference.sh` still exercises a file that declares one. Qwen3 declares
`bos: 151643` and the gate gave a verdict instead of skipping.

The registry refused what it does not implement, out loud and on real weights:
`no architecture handles 'qwen3moe'`, `no architecture handles 'mistral3'`. That
is `32ffc9e`'s strictness meeting files it was not written against.

### mistral3, and why it was not one line

Ministral-3-3B is the llama shape exactly — 236 tensors, 26 layers of
attn_norm / attn_{q,k,v,output} / ffn_norm / ffn_{gate,up,down}, no bias, no QK
norm, tied embeddings, GQA 32/8 with `q_dim` 4096 over `embed` 3072.

But `rope_neox` was written as `strcmp(arch,"llama") != 0`, and under that rule a
new name gets the rotation by coin-flip. **Both polarities produce fluent text**:
interleaved says `Paris. It is located in the north of the country, on the banks
of`, halves says `Paris. The capital of France, Paris is the largest city in the
country of`. Neither reads as broken, which is the whole reason this repository
does not accept fluent text as evidence.

The reference decides it. Interleaved: **3 identical, 0 diverged**. Halves:
1 identical, 1 tie-break, 1 diverged, `NOTORCH_REFERENCE_FAIL`. One prompt agreed
on the wrong rotation, so a single-prompt check would have shipped it. The rule
is now a named list of families rather than a negation of one.

### Two reds on Ministral, and only one of them is ours

`test_parity.sh` fails on it, and the harness is the side that is right:
`examples/infer_llama.c:234` carries the same `strcmp(arch,"llama") != 0` and so
rotates halves for a Mistral file. Against llama.cpp the harness reads 3
identical on that file and the example does not. `mistral3` therefore stays off
the parity gate's list, with the line number of the reason in the script.

`test_tokenizer.sh` fails 1 of 8, on `def fibonacci(n):\n    return n if n < 2`:
ours `...4990,4244,1010,1293...` where `llama-tokenize` says `...4990,3640,1293...`.
That is the open `bpe_encode` finding — it splits on spaces where the reference
applies the GPT-2 regex — now with a second witness on a second family. Not
repaired here; named.

### Three gates that had only ever run on one machine

`mktemp -t` wants a template ending in `XXXXXX` under GNU coreutils and does not
under BSD, so `test_consumer_link.sh`, `test_repeat.sh` and `test_resonance.sh`
all died on `mktemp: too few X's in template` before their first check.

Under that, one that would not have announced itself: the build chain in
`test_repeat.sh` and `test_resonance.sh` was Accelerate, then nothing — so on
Linux the first line fails and the gate compiles with no BLAS at all and still
says PASS. OpenBLAS now sits between the two.

And `test_consumer_link.sh` passed `-framework Accelerate` on Darwin and nothing
anywhere else, so the consumer it builds had no BLAS and the gate died on
`undefined reference to cblas_sgemm` from inside `libnotorch.a`. It probes for
`-lopenblas`, then `-lblas`, then nothing.

Three in one afternoon, all the same shape, all written by the same hand on the
same laptop. A gate is a claim about the code; a gate that has run on one machine
is a claim about one machine.

### Numbers, with the machine attached

Qwen3-4B Q4_K_M on polygon: prefill 3.0 t/s, decode 2.2 t/s, 2.35 GiB resident
of 29.55 available. Ministral-3B Q4_K_M: prefill 3.8–4.0 t/s, decode 2.5 t/s.
Both single runs on a cold process, both unpinned, and llama.cpp was not timed on
the same files — so these say what this machine does, and nothing yet about how
it compares.

Gates: `NOTORCH_PARITY_OK (6 checks)`, `NOTORCH_REPEAT_OK (3 checks)`,
`NOTORCH_CONSUMER_OK (3 checks)`, `JANUS_OK`, `RESONANCE_OK`, notorch_test 49/49
and 73/73, test_qmatmul 46/46 on this laptop; on the polygon
`NOTORCH_REFERENCE_OK` on both new families, `NOTORCH_REPEAT_OK`,
`NOTORCH_CONSUMER_OK`, tokenizer 8/8 on Qwen3 and 7/8 on Ministral.
`test_quantize` still FAILs Q8_0 at 2.081e-04 over 2.067e-04, unchanged since
`cd659e8`.

Open and named: `qwen3moe` is on that disk at 18.5 GB and has no family here —
it routes its feed-forward to experts and belongs beside `olmoe`.

---


## 2026-09-12 — the reference gate called a documented difference a defect

Qwen3 and the audit repairs met in one tree, and the meeting turned up something
neither had touched. `harness/test_reference.sh` on nano_arianna Q8_0 reports
`NOTORCH_REFERENCE_FAIL (3 of 3)` — every prompt DIVERGED. It does so at
`30ae5fa`, at `claude/qwen3`, and on the merge, so it belongs to none of them.

The reference is reading a different prompt. `llama-simple` echoes
`<s> def fibonacci(n):` and writes `: With::::::::::::::`; this tree, given the
same text, writes `the pattern of resonance that is not possible, but the field
that is the source`. The file declares no `add_bos_token`, the reference prepends
one anyway, and forcing the same token in front here degenerates this model in
the same way — `6coding the fibrous structure the fibrous structure`. That is the
09-10 entry, the one where following the reference's default cost this model its
voice, arriving back as a red gate.

So the gate now checks that first, reusing the signal `test_tokenizer.sh`
already prints, and skips with the reason instead of reporting three defects
that are not there.

**Unverified, and named rather than left to be discovered:** every GGUF on this
machine has an undeclared BOS, so nothing here proves the gate still exercises a
model that declares one. That check waits for a file that does.

Merged in the same commit: Qwen3, which turned out not to be a family — two
optional per-head norms and two lines in the rotation loop, in `arch_llama.c`
rather than a file of its own — and the coin-flip gate's re-anchoring rewrite.
Both are Defender's, both survive the new call contract unchanged: `q_norm` and
`k_norm` load through the optional path, so the strict loader added hours
earlier does not refuse a file that lacks them.

Gates on the merged tree: `NOTORCH_PARITY_OK (6 checks)`,
`NOTORCH_CONSUMER_OK (3 checks)`, `NOTORCH_REPEAT_OK (3 checks)`,
`NOTORCH_TOKENIZER_OK (8 checks)`, `JANUS_OK`, `RESONANCE_OK`,
`NOTORCH_REFERENCE_SKIPPED` on the only model this machine can offer it,
notorch_test 49/49 and 73/73, test_qmatmul 46/46. `test_quantize` still FAILs
Q8_0 at 2.081e-04 over 2.067e-04, unchanged since `cd659e8`.

---


## 2026-09-12 — the coin-flip gate was wrong twice before it was right

Yesterday's entry below describes a gate that re-anchors on the single word where this tree and
the reference part, and calls agreement from there a tie-break. Qwen3 broke it within an hour
of arriving, and the two repairs are worth more than the original.

**One word of help is not enough, because ties cluster.** Qwen3 0.6B parted twice on two
prompts of ten and stayed apart after one word, so the gate said DIVERGED for a model whose
arithmetic is sound. **And a longer anchor is not the fix either.** Handing back the reference's
whole answer and comparing what each writes next moved the count from one DIVERGED to three,
because a free run from any context collects ties of its own. Lengthening the rope does not
help when the rope is the problem.

The question that separates the two cases has to be asked in a way that cannot accumulate:
given identical context, does the **next token** agree? That is one argmax over one forward
pass. A model computing the wrong thing gets it wrong wherever you ask; a tie is one coin
landing. It is asked at three points along the reference's answer rather than one, since a
single position can itself be a tie, and two of three must agree.

The separation is not a matter of threshold. On Qwen3 0.6B with ten prompts:

    sound build          6 identical, 4 tie-break, 0 diverged   —  11 of 12 forced points agreed
    QK norm not loaded   0 identical, 0 tie-break, 10 diverged  —   0 of 30 forced points agreed

Across six models and ten prompts: 38 identical, 22 tie-break, 0 diverged, 62 of 66 forced
points agreed.

**What it cannot see, stated because it was measured.** Dividing rmsnorm by n-1 instead of n —
a 0.05 percent error at n=1024 — passes. Both builds report OK on SmolLM2, and the forced points
agree 9 of 9 under the defect. The older, noisier version of the gate did flag it, so this is a
trade and not an improvement in every direction: the new rule stops crying wolf and in exchange
stops seeing perturbations below the tie threshold. Something that small only moves which
near-ties fall which way, and catching it needs logits, which the reference does not print.

One more shape it now names rather than fails on. A reference answer that is the prompt and a
few newlines — OLMoE on a Cyrillic prompt — gives nothing to anchor on, and the gate says
INCONCLUSIVE, which is neither colour.

---

## 2026-09-12 — Qwen3, which turned out not to be a family

`general.architecture = qwen3` is Qwen2's shape plus two tensors. It drops the qkv bias Qwen2
carries, which was already optional in this tree, and adds an RMS norm over each head of q and
of k before the rotation — `attn_q_norm.weight` and `attn_k_norm.weight`, both `[head_dim]`,
both applied with the model's own epsilon. Before the rotation, not after: RoPE mixes lanes
within a head, so a norm taken afterwards is a different function.

So it lives in `arch_llama.c` behind two optional weights and two lines in the rotation loop.
`arch.h` asks whether a family can be added without editing `runtime.c`; the question before
that is whether it is a family at all, and a separate file would have been 280 lines copied to
hold two tensors. `qwen3moe` is a different answer — it routes its feed-forward to experts and
belongs beside olmoe.

One trap was already closed and worth recording as closed. Qwen3 0.6B has `head_count = 16` and
`embedding_length = 1024`, which divide to 64, while the file's `key_length` is 128 and
`attn_q.weight` is `[1024, 2048]`. Anything deriving head_dim as embed/n_heads gets this model
wrong. This tree reads it off the q tensor, has since before Qwen3 arrived, and the same
arithmetic is what makes Mistral Nemo work.

Qwen3 0.6B Q8_0, ten prompts against llama.cpp: 6 identical, 4 tie-break, 0 diverged, with the
forced next token agreeing at 11 of 12 points. Tokenizer identical on 8. Not loading the QK
norm turns all ten DIVERGED and every one of 30 forced points wrong, which is how you can tell
the two lines are doing the work and not decorating it.

Speed on four big cores, Q8_0, 0.6B: prefill 79.6 t/s, decode 26.3.

The same file now also takes SmolLM2 and DeepSeek-R1-Distill-Qwen-1.5B without a line of code —
both are this shape already, and both were verified rather than assumed.

---
## 2026-09-12 — the harness answers an audit: forward can refuse, and the archive stops lying

An independent audit at `781f135` returned eleven findings and deliberately
withheld its commands, so every one of them was a hypothesis here until a tool
said otherwise. Nine were reproduced and repaired, one was already fixed, and
one turned out to have a different cause than the one it was filed under. What
follows is the reproduction, not the report.

### The archive kept members the build had dropped

`ar rcs` adds and replaces; it never deletes. Take `arch_mamba.o` out of
`HARNESS_LIB_OBJ`, rebuild, and `ar t` still lists it with `_nt_arch_mamba`
still exported — a consumer links a family the build no longer contains and the
link test passes. Worse, and not in the report: without `Makefile` in the
prerequisites the archive is newer than every surviving object, so make answers
`Nothing to be done` and the stale member is never even given the chance to be
overwritten. Both archives are now removed before they are written and both
depend on the Makefile. Red hand: with `arch_mamba.o` dropped, `ar t` no longer
lists it and `nm` no longer exports it, from a list change alone.

This went first, ahead of everything else in the repair order, because every
later fix is verified through these archives.

### forward returned void, and had three ways to not do what it said

A scratch allocation could fail, two families stopped quietly at the end of the
cache while three ran past it, and any caller could hand in a token id the model
has no row for. In all of them the caller got its buffer back unchanged and no
way to know.

`nt_arch.forward` now returns a code — `NT_OK`, or one of `NT_E_ARG`,
`NT_E_TOKEN`, `NT_E_CAPACITY`, `NT_E_CACHE`, `NT_E_MEMORY`, `NT_E_STATE` — and
on a refusal the output buffer is not written at all rather than half written.
`nt_check_call` in the runtime holds the checks no family should be writing for
itself, and a forward's first line is a call to it. The per-family bounds checks
in `arch_janus.c` and `arch_resonance.c` are gone: the boundary is one place now
and it refuses before the call instead of truncating inside it. Every caller in
the tree checks the code, the CLI included.

Measured, all seven cases, logits pre-filled with a sentinel to see whether
anything touched them:

    id == vocab          rc=2  token id outside the vocabulary    logits untouched
    id negative          rc=2  token id outside the vocabulary    logits untouched
    n = 0                rc=1  bad argument                       logits untouched
    pos0 negative        rc=1  bad argument                       logits untouched
    pos0+n one past      rc=3  sequence does not fit the cache    logits untouched
    pos0+n exactly fits  rc=0  ok                                 logits WRITTEN
    the good call        rc=0  ok                                 logits WRITTEN

### kv_new returned a cache with no storage

Both `calloc` results went unchecked, so a request too large for the machine
came back non-NULL with the right dimensions in its fields and NULL where the
memory should be. `kv_new(1, INT_MAX, INT_MAX)` printed
`kv_new=NONNULL k=NULL v=NULL max_seq=2147483647`. It is all-or-nothing now,
and non-positive dimensions are refused before the multiplication rather than
after: `kv_new=NULL (atomic)`.

### A model missing one weight loaded, ran, and answered

`arch_llama.c` threw away every `wt_load` result in the per-layer loop and
checked only `token_embd` and `out_norm`. Reproduced by renaming
`blk.7.attn_q.weight` to `blk.7.attn_Q.weight` in a copy of nano_arianna Q8_0 —
one byte, same length, same file size. Before: the Accelerate build exited 255
inside `cblas_sgemm` with `Parameter number 9 ... had an invalid value`, and the
scalar build exited **0** and answered `the Arianna, the city of the Arianna`
where the intact file says `the cathedral of the French language`. Same file,
same source, two platforms, one silent and one fatal.

Now both exit 1 with `llama: required tensor 'blk.7.attn_q.weight' missing or
unreadable` and write nothing to stdout. Gemma 4 gets the same treatment, with
one difference the file forces: `attn_k` and `attn_v` exist only on layers that
own a cache slot, so the requirement is per-layer rather than blanket. **That
loader could not be exercised here** — no Gemma 4 GGUF is on this machine — so
the change is reasoned from `arch_gemma4.c:366`, where the forward reads those
two only when `l < n_kv_layers`, and it is untested until a file arrives.

A refused load also used to leak: `free(m)` dropped the struct and left every
tensor already expanded behind. Both loaders now go out through their own free.

### Janus ate the previous prompt

Its running low-rank sum is model-owned, and nothing cleared it. Two identical
`forward(pos0 = 0)` calls on one model came out `0.492908299` apart on the
logits and the next pair `0.502647579` apart — accumulating, not settling — with
the argmax unchanged, which is why every gate stayed green. The comment above
`janus_state` had claimed for weeks that a new run started the sum over; the
code reallocated `vr` and left `mid` holding the last prompt.

Isolated before fixing: clearing `mid` alone drives both numbers to exactly 0,
so the `vr` clear that was in the first version of the patch is not there — `vr`
is position-indexed and every position is written before it is read.

`make test_repeat` is the gate that would have caught it, over every model on
the machine, two runs sharing a cache and a third on a fresh one, and the
invariant is exact equality rather than a tolerance. Red hand: with the reset
removed it prints `janus same-cache 0.492908299 (id 310) new-cache 0.526572466
(id 13431) FAIL`.

**And the gate's own first version was wrong in the way this log spent the
morning fixing.** The probe exits 1 on drift and 3 when it cannot run, and the
script collapsed both into SKIPPED — so the red-hand run reported the drift as
"skipped". A gate written hours after `test_parity.sh` was repaired for exactly
that shipped with exactly that. It separates the two now.

### One finding had a different cause than the one it was filed under

The report said the two archives do not close their own symbols in the
documented order. They do: `cc ... ./libnotorch_harness.a ./libnotorch.a
-framework Accelerate -lm` links at rc=0, and so does the `-l` form. The
undefined `_gguf_read_f32_array` came from a `libnotorch.dylib` dated **22
August** sitting in the working tree — `-lnotorch` prefers a shared library over
a static one, so three weeks of kernel changes were silently replaced by a file
that predates them. Real, and worse than an ordering bug, because nothing in the
output points at it. `make clean` now removes the dylib along with everything
else this Makefile can produce, and the README says which way the linker
resolves.

The documented link command was genuinely incomplete: no `-L`, no backend flag.
Both are there now, with the reason.

Also reproduced and not reproduced: the report has the scalar build's output on
a broken model as byte-identical to the intact one. Here it is different text,
not identical text. The platform fork is real; that detail is not, and it
changes how the failure looks in production — not "quietly the same" but
"confidently different".

Gates: `NOTORCH_PARITY_OK (6 checks)`, `NOTORCH_CONSUMER_OK (3 checks)`,
`NOTORCH_REPEAT_OK (3 checks)`, `NOTORCH_TOKENIZER_OK (8 checks)`, `JANUS_OK`,
`RESONANCE_OK`, notorch_test 49/49 and 73/73, test_qmatmul 46/46.
`test_quantize` still FAILs Q8_0 at 2.081e-04 over 2.067e-04, unchanged since
`cd659e8`.

---


## 2026-09-12 — telling a coin-flip from a defect, because the coin flips constantly

`harness/test_parity.sh` compares this tree against its own example. That catches a harness
that drifted from the arithmetic it was lifted from, and cannot catch the arithmetic being
wrong in both. For the families llama.cpp supports, an outside reference can — and comparing
text against one fails for a reason that is not a defect.

Greedy decoding takes an argmax. Our summation order is not the reference's, so wherever the
top two logits sit within float noise the two implementations pick differently, and everything
after that follows from the one token. A single tie-break reads as a completely different
answer. In one afternoon: SmolLM2 360M Q8_0 parted on one prompt of three,
DeepSeek-R1-Distill-Qwen-1.5B Q4_K_M on two of three, qwen05b Q4_K_M on two of three, and
qwen05b Q4_0 on one of three. Every one of them, handed the reference's own token at the point
of disagreement, produced byte-identical text for the rest of the run.

`harness/test_reference.sh` does that re-anchoring itself and reports three outcomes:
IDENTICAL, TIE-BREAK, DIVERGED. A defect does not survive re-anchoring — a model computing the
wrong thing goes on computing the wrong thing. Across every model on this machine:

    12 identical, 6 tie-break, 0 diverged, 1 skipped

The skip is Qwen3, which this tree does not load and which therefore reports SKIPPED rather
than either colour.

**It was built by breaking it, and the breaking taught two things.** Dividing rmsnorm by n-1
instead of n turns one prompt DIVERGED with both continuations printed, and the script exits
1; restoring the line returns 0. But the other two prompts stayed IDENTICAL under that same
defect, so three prompts is a thin net — `NT_REF_PROMPTS` widens it, and a new family should.
And multiplying rmsnorm's epsilon by ten changed no output at all, because eps sits five orders
below the mean square. Not every wrong number is a detectable one.

A third thing, about method rather than code: the first version of the comparison piped both
answers into awk and matched them with NR==1/NR==2, which silently compared only their first
lines. Model answers are routinely several. On a Python prompt it found a shared head of
nothing and re-anchored on a fragment of a word, then reported TIE-BREAK — the right verdict
for the wrong reason, which is the failure mode a gate is least likely to be caught in. Both
strings now arrive through the environment, uncut.

Two things this does not do. It cannot say how close a tie was, because llama-simple prints no
logits; TIE-BREAK is evidence and not proof. And it is an oracle only for the families the
reference implements — the Method's own architectures have no outside reference by
construction and keep the Method's own goldens.

Along the way, one finding that is not about the gate: DeepSeek-R1-Distill-Qwen-1.5B declares
`tokenizer.ggml.pre = deepseek-r1-qwen`, a third pre-tokenizer family beside the gpt2 and
qwen2 ones this tree knows, and fails one tokenizer check of eight on indented code. The model
runs and its parity is sound; the whitespace rule is not this file's.

---

## 2026-09-12 — README promised a fallback that had been removed under it

`32ffc9e` made an unclaimed architecture a refusal instead of a trip through the
llama forward, and updated `harness/archs.h` to say so. The README section
describing the harness as a linkable surface, written hours earlier, still said
`llama` was the fallback and carried a code sample commenting
`nt_pick_arch` as `never NULL`. A body written against that sample would
dereference NULL on the first file the table does not claim.

Two lines, no code. What makes it worth an entry is where the lie lived: the
header and the implementation were changed together and correctly, and the
document a caller reads first was not, so the surface was consistent everywhere
except at its front door.

---


## 2026-09-12 — the scan walks in order; the projections around it never did

`mamba_layer` was written per token, and the note above it said so on purpose: the scan is
sequential by construction, token t's state is token t-1's output, so a batched version would
have to walk them in order and prefill must cost what decode costs. Half of that is true. The
scan walks in order and the convolution walks in order. The four projections around them do
not look across positions at all, and they are where the weights are — a 350-token prompt was
streaming the whole file 350 times to compute what a handful of passes could.

The layer now takes a chunk. Each projection runs once for it through `qmm`; the scan and the
convolution keep their loops over positions, ascending as before.

Measured on mamba-130m-f16, 350-token prompt, three interleaved pairs of the two binaries:

    prefill  40.1 / 41.0 / 40.8   ->   74.0 / 78.1 / 78.3 t/s
    decode   36.4 / 35.4 / 35.5   ->   37.8 / 36.2 / 35.8

Parity with the reference is unchanged: byte-identical on three short prompts and on the
350-token one, which crosses eleven chunk boundaries. Nothing about the arithmetic moved —
`qmm` is bit-identical to `qmv` per row, and both sequential loops visit positions in the same
order.

The profile says where the win came from and what is left:

    per token   qkv 4675 ms   out 1950   scan 1868   total 8672
    per chunk   qkv 2144 ms   out 1003   scan 1457   total 4684

The projections halve, and the scan drops a fifth it was not asked for — the same arithmetic
reading its inputs in chunk order instead of walking a scratch buffer per token. The
projections are still two thirds of the time, but they are no longer memory-bound: 7.9 GB of
weight traffic in 3.1 seconds is 2.5 GB/s where this machine gives 18. The cost that remains
is the conversion and the FMAs, at about a quarter of what four cores can retire.

**Three things measured wrong along the way, and the wrong numbers are here because they were
believable.** A first A/B compared the chunked build against itself — the two binaries had the
same md5, which is the check that should have come first, and it said chunking bought nothing.
A per-call `calloc` looked like the reason the first pass of a repeat read twice what the next
ones did; holding the buffer changed nothing and the real cause was thread affinity in the
pool, a floor below this file. And a tile-width sweep taken on this model at this hour read
78, 82, 72 and 87 for widths 8, 12, 16 and 24 — not a curve, and the same build read qwen
fp16 at 28 where it had read 42 earlier in the day. The tile stays at the width that was
measured cleanly. The sweep is open, not answered.

The reference reads 329 t/s of prefill on this file, so a quarter of the way.
## 2026-09-12 — the public registry stopped guessing Llama

The newly linkable harness exposed `nt_pick_arch`, and an independent consumer
asked it for an architecture that does not exist. It returned Llama. That made
the public surface contradict the repository's own rule: an unfamiliar GGUF
must not be repaired by silently pretending it is Llama.

The Llama-family implementation now explicitly claims the two architecture
names whose distinct paths it actually carries: `llama` (interleaved RoPE) and
`qwen2` (NEOX RoPE). Unknown and NULL names return NULL, so the caller refuses
the file before any model-family arithmetic runs. The installed consumer gate
checks both positive names and both refusals before opening its real GGUF.

Red hand: at the harness-library pin `e4c553d`, the independent strict lookup
probe exits 2 with `unknown architecture silently selected a family`. With the
fix it prints `STRICT_ARCH_OK`; the real installed consumer remains
`arch=llama tokens=5 vocab=32000 argmax=264`, and the archive with `archs.o`
removed still fails to link on `_nt_archs` and `_nt_pick_arch`.

---

## 2026-09-12 — a prefill that halved after the first answer

The pool gave each of its threads one core of its own and pinned it there, including the
thread that starts it. That arrangement is ten days old — `79950c9`, 2026-09-02, "the method
gives each thread a core instead of a promise" — and two things follow from it that were
never measured.

A pinned thread cannot be moved off a busy core onto an idle one, so a pool thread waking for
one matvec preempts whatever the scheduler had put there rather than going somewhere free.
And on Linux a new thread inherits its parent's affinity mask — so from the first decode
onward, every fan-out a batched matmul opened was born onto the single core the pool had
pinned its parent to. The prompt was processed by one core with three idle beside it.

Which reads as a prefill that drops by a third or a half after the first answer: every turn of
a conversation but the first. A 350-token prompt, three passes in one process,
`taskset -c 4-7`:

    qwen05b Q4_0    96.7  47.5  47.8   ->   104.4  98.2  96.8
    qwen05b Q4_K_M  89.0  36.0  35.7   ->    83.3  84.2  83.5
    mamba-130m-f16  92.8  47.5  47.0   ->    85.6  94.2  95.8

Decode, the thing the narrowing was for, measures the same or better on every model here:
gemma-4 Q4_0 10.8 against 10.8, qwen Q4_0 51.0 against 56.9, mamba f16 36.2 against 38.7.
Nothing was traded. The core *selection* is untouched and still worth what it was measured at
— `NT_QMV_PIN=0` gives that up and remains the way to.

**Two explanations were tried first and both were wrong.** The allocator: a new per-call chunk
buffer had just been added elsewhere, and calloc over recycled heap writes every byte where
calloc over fresh kernel pages does not — holding the buffer across calls changed the numbers
by nothing. Heat: the die reads 55-57 C either way, and under `NT_QMV_PIN=0` the same three
passes at the same temperature stay flat. What named the cause was deleting the caller's pin
outright and watching the collapse go, then putting it back and watching it return.

Widening only the fan-out was tried too and was not enough: the caller drains chunks as well,
so a worker that cannot leave one core holds the whole call. Holding every thread to the whole
chosen set is the change; there is no wrapper around the batched entries.

`tests/test_affinity.c` asserted the old arrangement — "the driving thread holds one core of
its own" — which is the bug written down as a requirement. It now asserts the set, and carries
the consequence as its own check: a thread created after the pool exists must see every core
the plan chose. Restoring one-core pinning turns both red, and the child's mask in the failure
reads `cpus 4` where four were expected.

Gates: 17 suites green, tokenizer identical on 24, harness parity OK, ThreadSanitizer clean on
both pools.

---

## 2026-09-12 — prefill stopped reading the file once per token, for f16

`nt_qmatmul_i8` has said since it was written that a prompt of n tokens streams the weights n
times if nobody batches, and the unpacked formats had nobody. `qmm` asked the int8 entry, was
refused, and fell to the per-token loop — so every f16 model here ran its prefill at decode
speed. `nt_qmatmul` is the other half: one pass over an f16 row against a tile of activations,
no activation quantization, since f16 weights meet float activations directly.

qwen05b_fp16, 350-token prompt, two runs each, `taskset -c 4-7`:

    prefill  20.1-20.6  ->  41.9-42.0 t/s

Per (row, activation) the walk over k is the same eight-wide two-accumulator shape as
`nt_f16_rows` with the scalar tail added in the same order, so batched and per-token agree bit
for bit. `tests/test_qmatmul.c` grew eleven f16 cases asserting equality rather than a
tolerance, including three where k is not a multiple of eight — dropping the tail turns exactly
those three red, which is how you can tell they are there on purpose. Writing the result
through a factor of 1.0000001 turns nine red. Restoring gives 46 passed, 0 failed.

Tile width, measured where it is used: four gives 36.4 t/s, **eight 41.9**, sixteen 39.2, and
the int8 path's thirty-two collapses to 25.7-28.9 where the register spills start. Eight
activations need sixteen vector registers for partial sums plus two for the converted weights,
against thirty-two that exist.

**The first version of that table measured nothing.** It was taken on mamba-130m-f16, which
walks its prompt one position at a time — so the kernel under test never ran, and four, eight
and sixteen read 37.3, 40.2 and 39.6, which is the spread of an idle measurement. A tile width
has to be measured where the tile is used.

Which names the next piece rather than hiding it. `mamba_forward` loops positions and calls
`qmv` inside each, because the scan is a recurrence — but only the scan is. The projections
around it do not look across positions and could go through this kernel for the whole chunk at
once, which is what the reference does and why it reads 309 t/s of prefill where this tree
reads 40.

F32 is deliberately not batched. Its tensors in every file on this machine are norms and
biases — 121 of them in qwen05b_fp16, none large — so there is no traffic to save, and writing
the kernel would take the summation order away from the compiler for nothing.

Gates: 17 suites green, tokenizer identical on 24, harness parity OK on Q4_0, both f16 models
byte-identical to the reference on three prompts, and qwen05b_fp16 byte-identical on the
350-token prompt that actually exercises the new path.

---

## 2026-09-12 — the goldens re-derived, and the harness made linkable

Two things that both come down to the same question: does the thing everyone is
about to build on actually hold.

### The goldens had one witness, and it was us

`tests/resonance_golden_v3.txt` and `tests/janus_golden_v4.txt` are the only
reference for the Method's own two families — llama.cpp refuses both with
`unknown model architecture`, so there is no outside oracle. Three green gates
hang off two text files, and the header of each says where its numbers came
from. Nobody had ever run that recipe back.

Both were re-derived from `arianna.c`'s own forwards, with drivers written from
scratch rather than recovered, and both were re-derived a second time with the
entire substrate swapped for `arianna.c`'s vendored notorch — a different
`notorch.c` by 3867 lines and a different `gguf.c` by 353.

- **Resonance** comes back with a worst distance of **7.15e-06** on this tree's
  substrate and **8.58e-06** on the vendored one, against a 1e-3 tolerance. The
  two substrates sit **3.34e-06** apart, so on this path our kernels and the
  ones the model was actually run with are not covering for each other.
- **Janus** comes back **bit-identical** on both, all eight logits to the
  printed digit.

Three things the exercise turned up that the headers did not say.

The Janus recipe as written **does not run**. That file is Q8_0, dtype 8, and
the reference's packed path takes F16 only: `not F16 (packed path needs F16;
use YENT_DENSE=1)`. `YENT_DENSE=1` is required and was never recorded, which
also means the reference runs dense F32 there while the port runs packed — the
tolerance measures dequantization and the exact integer matvec against dense
arithmetic, not one packed path against another.

The reference forward applies a low-rank delta mid-block, and it loads that
delta by a path **relative to the working directory**
(`weights/arianna.delta.r`, inside `resonance_load_gguf`). It is absent here —
rank 8, alpha 0, `sum|A| = 0` — so the goldens are clean, but a driver run from
a directory where that file exists would have frozen a different model with no
sign of it. Both headers now say so.

And the number that had been asserted in a comment is now measured: the shipped
integer-matvec build sits **1.240e-01** from the reference on those eight ids,
8 of 8 matched. The exact-matvec build, which is what the tolerance gate
compares, sits at 3.338e-05.

The drivers stay out of this tree. They include `arianna.c` headers, and a
build here that reaches into a sibling repository is the contamination rule.
What travels is the number and a recipe that has now been run.

### The harness became a linkable surface

`libnotorch.a` was `notorch.o` and `gguf.o`, nothing else, and `make install`
shipped four headers, none of them the harness's. A body wanting to run a GGUF
through this tree had two options: copy `harness/*.c` into its own build, or
link `main.c` and inherit its `main()`. The first is a fork; the second is not
a library. Yent's inference is being rebuilt on this harness, so it needed a
third option.

The family table and its lookup moved out of `main.c` into `harness/archs.c`
behind `harness/archs.h` — `main.c` had kept everything else `static`, so that
table was the only thing a caller needed and could not reach.
`libnotorch_harness.a` now carries the six families, the runtime, the KV cache
and the tokenizer; `make install` adds it and four more headers under
`include/ariannamethod/harness/` and `.../examples/`. Two archives and not one,
because the split is real: `libnotorch` is the substrate anything can use,
`libnotorch_harness` is family code that only means something to a caller
running models.

`harness/test_consumer_link.sh` installs into a throwaway prefix and builds
`tests/consumer_link.c` against it with `-lnotorch_harness -lnotorch` and no
notorch source on the command line — `arch=llama tokens=5 vocab=32000
argmax=264`. It runs the negative case in the same pass and requires the build
**without** `-lnotorch_harness` to fail, because a link test that would pass
without the archive is testing nothing. Red hand: dropping `archs.o` from the
archive puts the gate straight into `Undefined symbols: _nt_pick_arch`.

Gates unmoved by the split: `NOTORCH_PARITY_OK (6 checks)`, `JANUS_OK`,
`RESONANCE_OK`, `NOTORCH_CONSUMER_OK (3 checks)`, notorch_test 49/49 and 73/73,
test_qmatmul 34/34. `test_quantize` still FAILs Q8_0 at 2.081e-04 over
2.067e-04, unchanged since `cd659e8`.

---


## 2026-09-12 — the parity gate could not run, and said FAIL

The agent rules in this tree carry "a gate that cannot run must report neither
green nor red" as one of four things already paid for. `harness/test_parity.sh`
had never been brought up to it, and it had all three failure directions at once.

Against Janus Q8_0 the reference exits 1 with `llama: missing critical weights`
and the gate printed **three FAILs** with an empty `example:` line under each —
a red about the harness produced by a reference that never loaded the model. That
is the same shape as the eight tokenizer "mismatches" from 09-10, in the script
next to it.

Against a truncated GGUF neither binary loads, `A=$(./notorch ...)` fails, `set -e`
kills the script, and it printed **nothing at all**: no verdict line, rc=1. A
wrapper reading stdout for `NOTORCH_PARITY_*` sees neither.

And with both sides empty the comparison is `"" = ""`, which is **PASS**. Proved
rather than argued: the same script with the two capture lines forced empty prints
`NOTORCH_PARITY_OK (3 checks)` under the old condition and `NOTORCH_PARITY_FAIL (3)`
under the new one.

Each model is now offered to both binaries before anything is compared, and one
that will not load is `SKIPPED` with the reason taken off stderr — the first line
that reads like an error, since the first line is the shape banner, and the last
line said before it gave up when nothing matches. `NOTORCH_PARITY_OK` now carries
its check count and is unreachable at zero: every model skipped prints
`NOTORCH_PARITY_SKIPPED`. An empty harness side is a failure even when the
reference side is empty too.

One thing this cost twice: `set -e` kills a function at `OUT=$(cmd)` when the
command exits non-zero, so the first version of the reason lookup silently
returned nothing at all — the truncated file reported `SKIPPED — ` with the reason
missing. A pipeline hides it (the status is the last stage) and a bare assignment
does not.

Janus, the truncated file and a path that does not exist all skip with a real
reason at rc=0. `make test_harness` unmoved: 6 PASS, `NOTORCH_PARITY_OK (6 checks)`.
Mixed input skips Janus and still compares nano_arianna, 3 checks, rc=0.

---


## 2026-09-12 — the wrapping moves into the file, and two guards that were never guarding

`NT_CHAT` proved the mechanism and left the ids in the operator's hands, which is
the wrong place for them: they belong to the weights. `tools/gguf_add_tokenizer`
now takes `--chat "before|after|stop"` and writes `notorch.chat.{before,after,stop}`
into the file as INT32 arrays, and the harness reads them when `NT_CHAT` is unset.
The environment still wins when it is set, because trying a different wrapping is
how the right one is found in the first place.

Janus v4 Q8_0 with `32759,32760|32761,32762|32763` baked in, no environment at all,
against the same weights driven by `NT_CHAT`: byte-identical continuation, the
harness reporting `chat: 2 ids before, 2 after, 1 stop (file)` where the other says
`(NT_CHAT)`. The file grew 128 bytes and kept all 247 tensors. The original, read
with no environment, prints no `chat:` line at all.

**Both refusals in that tool were decoration.** The guard against writing a second
tokenizer and the guard against writing a second wrapping both asked `gguf_get_kv`,
and `gguf_open` does not parse array-valued keys — so the table answers "absent"
for a key that is sitting in the file. Writing twice produced a GGUF carrying
`notorch.chat.before` twice, with no rule about which copy a reader takes. This was
found by running the refusal rather than by reading it: `--chat` on an
already-wrapped file returned 0 and wrote the file. Both guards now go through the
path readers, `gguf_read_str_array` and `gguf_read_i32_array`, which do parse
arrays. The second wrapping is refused; the second tokenizer is refused and now
says how many tokens the file already has. The comment three lines below the dead
guards had stated the reason the whole time — the fix is to read the comment next
to the code you are trusting.

A `--chat` id outside the vocabulary the file declares is refused at write time as
well as at read time: `--chat "32759|99999|32763"` against a 32768-token Janus exits
1 and writes nothing.

Gates: `NOTORCH_PARITY_OK` on six checks, `JANUS_OK` worst 3.338e-05 against 1e-3
plus 8 greedy tokens identical on both matvec paths, `RESONANCE_OK` worst 4.290e-06,
`NOTORCH_TOKENIZER_OK` on 8 checks. Nothing moved for a file with no chat keys:
nano_arianna Q8_0 still encodes `The capital of France is` to `338,3228,282,4135,313`
and still answers `the cathedral of the French language, the most important document
in the world.`

---


## 2026-09-12 — a chat template made of ids, because the strings are not always there

Some families were trained with the prompt wrapped in tokens of their own, and
fed a bare prompt they do not fail — they drift. Janus v4, same weights, same
question, decoded through its own merge table:

    without the wrapping:  "The Method of the Method of the Method of"
    with it:               "I sense the resonance of the field: the field"

That is the whole argument for the feature, and it was measured before anything
was built.

`NT_CHAT="<before>|<after>|<stop>"` takes three comma-separated id lists: what
goes ahead of the user's text, what goes behind it, and what ends the turn. For
Janus that is `32759,32760|32761,32762|32763` — open, user turn, hand over to the
model, stop when it hands back.

**Ids and not strings, deliberately.** The ids are what the weights were trained
on, and the strings that spell them are not always recoverable: Janus carries
nine special ids above what its merge list reconstructs and only five of them
are named anywhere on this machine. A template expressed as text would need
those names, a template engine to interpolate them, and a tokenizer able to
round-trip them. A template expressed as ids needs none of the three and works
on a file with no tokenizer at all — which is exactly the file that needs it.

The wrapping goes around whatever the tokenizer produced, so it composes with
the byte-level fallback as well as with a real vocabulary, and the byte path's
own BOS steps aside when a wrapping is active rather than fighting it. Ids
outside the vocabulary are refused at parse time instead of indexing a row the
model does not have. In chat mode every turn is wrapped, which is what a
multi-turn conversation with such a family requires.

Nothing changes without `NT_CHAT`: nano_arianna Q8_0 encodes to the same
`338,3228,282,4135,313` and answers "the cathedral of the French language, the
most important document in the world" exactly as before.

One thing the tracing turned up that is worth stating rather than filing away.
Driving Janus by hand a position at a time and driving it through the harness
disagree on the second generated token, and the cause is not a defect: the
harness prefills the prompt as a group, and this family's smear only runs over a
group — the asymmetry inherited from its own engine, where the per-token path
carries a TODO where the smear should be. So `harness/test_janus.sh`, which
steps position by position, exercises the path without the smear, and a prompt
run through `notorch` exercises the path with it. Both are the reference's
behaviour. Which one the model was meant to have is a question for whoever
trained it.

This is the mechanism. Storing a file's own wrapping inside the file, so nobody
has to type ids, is the step after it — and the deep body coming later will want
roles per turn rather than one fixed pair, which this shape can grow into
without becoming a template language.

---

## 2026-09-12 — Janus, three attentions in one block, and a prefill that is not causal

`harness/arch_janus.c` runs Janus v4 176M — E=640, H=10, D=64, FFN=1664,
V=32768, 20 blocks, ctx 1024, rrpram rank 64. The second of the Method's own
families to come home, and the first architecture here that needs state the
shared cache does not carry.

A block blends three attentions per head by a softmax over three learned
logits: ordinary content attention, RRPRAM, and Echo. RRPRAM is not Resonance's.
Its low-rank state accumulates across positions — `mid[r] += Σ_e norm(x)[e]·wr_a[h,e,r]`
— and it reads its values through a projection of its own, so the cache holds
three tensors and not two. Around the blocks sit a smear that mixes the previous
token's embedding in through a gate on 24 dimensions, a per-layer remix
`resid_lambda·x + x0_lambda·x0`, a mid-depth snapshot subtracted at the end, and
a soft cap of `15·tanh(l/15)` on every logit.

**The source's two paths are two models, not two implementations.** Its batched
prefill sums the RRPRAM state over *every* position of the prompt and hands that
to all of them, so row 0's scores carry tokens that come after it; its per-token
path accumulates, which is causal. They answer differently on the same prompt —
8.84566784 against 8.80177402 for the same argmax — and the smear is in the
first and marked TODO in the second. The port takes the causal reading and says
so in the file; the asymmetry is measured rather than quietly repaired.

**The divergence that took the longest was not a bug in the port.** Logits sat
6.278e-01 apart with the argmax agreeing, and the bisection put it inside block 0
after the blend: `cat` matched to 1.050e-05, and the residual after the output
projection differed by 2.148e-01. The cause is that Janus ships Q8_0 weights and
`qmv` prefers `nt_qmatvec_i8` where this family's own engine calls the exact
`nt_qmatvec`. Building the port with the exact matvec closes it to **6.103e-05**
on the full vector. Resonance never showed this because its weights are F16 and
there is no integer kernel for those.

That is a difference between two engines, not a defect, and every quantized
family in this harness has been taking the integer path since D0 — which is why
parity with `examples/infer_llama.c` holds: the example does the same. So the
harness keeps its convention, and the gate asks the question that matters
instead of inventing a tolerance around the approximation: eight greedy tokens
are identical on both matvec paths.

`harness/test_janus.sh` is therefore two assertions with no grey zone. The
exact-matvec build against the reference's eight largest logits, frozen in
`tests/janus_golden_v4.txt`, worst 3.338e-05 against 1e-3. And the shipped build
generating the same tokens as the exact one.

Red hand on both halves of the block, and the second is why this gate reads
logits rather than text — the third time in three ports. Rotating adjacent pairs
instead of the split halves this family uses moved the argmax 575 → 5593 and the
logits by 8.783e+00. Pointing RRPRAM at the ordinary value cache instead of its
own projection **left the argmax at 575** and moved the logits by 3.688e+00.

Adding the family changed no line of `harness/runtime.c` and no line of the
interface beyond one `extern`. It is the first one to keep private state — a
second value cache and the running low-rank sum, both owned by the architecture
and sized against the cache it is handed, rather than widening `kv_cache` for
one family.

Open, and the same shape as Resonance's: the file carries no tokenizer, and this
one cannot simply be baked. Its merge list makes 32759 ids where the file says
32768; the nine above are special, and only five of them are named anywhere on
this machine — 32759 BOS, 32760 and 32761 the user turn, 32762 and 32763 the
assistant turn. The generated text is degenerate for a reason the source states
outright: this family was trained with its prompt wrapped in those tokens, and
a raw prompt produces off-voice salad. The harness has no notion of a chat
template, and the deep body coming after this one will need the same thing in a
different dialect.

---

## 2026-09-12 — one work contract for every agent in the tree

`AGENTS.md` makes the repository's existing engineering discipline explicit for
Codex, Claude, Gemini, and any later routed agent. It keeps the branch-only rule,
the measured-claim rule, red-hand verification, the split between README and
this log, and the Method commit format. It also records what the new harness has
made load-bearing: architecture arithmetic stays behind `arch.h`, standard
families earn tokenizer/logit/output parity against the reference, Metal remains
a first-class backend, and DoE must not make the single-body path lie.

This changes no arithmetic. The proof for the change is therefore structural:
the instructions name only files and targets that exist in the current tree,
and their branch, test, and logging rules agree with `CLAUDE.md` rather than
creating a second process for another agent.

---

## 2026-09-11 — the format nobody optimized, because nobody ships it

`nt_f16_rows` was a scalar loop over one half at a time, and so it read 9.02 GiB/s on
[50304, 2048] where the Q8_0 kernel beside it read 18.90 — half the rate for the format that
has the least to do, since f16 unpacks nothing. Eight halves a step through two FCVTLs and two
f32 accumulators brings it to 17.92-18.74 across three runs, which is Q8_0's rate and therefore
the machine's, so the matvec has nothing further to give. `taskset -c 4-7`, Exynos 1580,
`make bench_dtype`.

End to end on the two f16 files here, prompt and length fixed, four interleaved pairs of old
binary against new so the machine's drift falls on both sides:

    qwen05b_fp16.gguf   decode 8.1-8.4 -> 14.7-15.3 t/s    prefill 10.7-10.9 -> 19.3-20.7
    mamba-130m-f16      decode 21.4-23.6 -> 39.2-40.0      prefill 24.7-30.3 -> 41.0-45.7

Interleaving is not decoration. The first attempt at the qwen numbers ran all three old passes
and then all three new ones, and reported the new kernel *slower* — 6.6 against 8.3 — with
prefill swinging from 2106 ms to 734 ms inside one process. The file was 100 percent resident
both times, checked with `mincore`, so the usual suspect was not it. Alternating the two
binaries produced four consecutive agreeing pairs instead.

Which leaves a fact about this machine worth writing down, because it will mislead the next
person who looks: **load average here is permanently around 14 and means nothing.** Thirteen
kernel threads — `tz_worker_thread/0` through `/7`, `ree_time`, `tz_iwlog_thread` and their
neighbours — sit in uninterruptible sleep forever. Linux counts D state toward load, so the
number reads as an overloaded machine while no core is contended.

Why it matters beyond one format: f16 is what a model is before anybody quantizes it. Mamba's
whole decode is f16 because that is the only checkpoint published, the first download of
anything is f16, and a dtype with no packed kernel falls back to it.

**The gate is new and the first two versions of it were worthless.** `tests/test_f16_matvec.c`
compares against a double accumulation across every k from 1 to 40 — every remainder of the
vector step several times over — plus long rows where a dropped tail would be a small fraction
of the answer. Version one used tidy values on both sides: every partial sum was exact in f32
and the worst error came out a clean zero for every k, which is not a strong result, it is a
measurement that cannot see the thing that changed. Version two gave the activation a full
mantissa and went red on correct code, because it normalised the error by the answer — and a
dot product of 2048 signed terms cancels, so a sum of magnitude one over terms of magnitude
one divides by nearly nothing. Normalised by the sum of the magnitudes it reports what it
means. Red-hand: dropping the scalar tail turns 37 checks red and the binary returns 1;
restoring it returns 0.

The tolerance is one part in a hundred thousand, set by the machine without a vector path
rather than this one — a serial sum of 2048 terms drifts by about the square root of that many
epsilons. The vector path measures 2.5e-8 against it.

`bench_dtype` grew F16 and F32 columns, which is how the gap was found in the first place.

Gates: 17 suites green, tokenizer identical on 24, harness parity OK on Q4_0, and both f16
models byte-identical to the reference on three prompts each.

---

## 2026-09-11 — a family with no attention, and the interface holds a fifth time

`harness/arch_mamba.c` runs Mamba. Everything this tree had run until now keeps a KV cache and
looks back at every token; Mamba carries a fixed-size state instead — a four-wide convolution
window and sixteen numbers per channel — and each token updates it and reads an answer out.
The file declares a context of 1048576 and means it, because context length is no longer a
memory question.

Parity with the reference is exact on three prompts at the first attempt. The arithmetic came
from ggml's own kernels rather than from a description of the architecture:
`ggml_compute_forward_ssm_conv_f32` and `ggml_compute_forward_ssm_scan_f32`, with the layer
assembled in `models/mamba-base.cpp`. Two details would have been wrong from the paper alone —
softplus carries a threshold at twenty, above which it returns its input unchanged, and the
decay factor is per state element, which is Mamba-1; Mamba-2 has one per head and is a
different family.

**What it cost the interface: nothing, and one parameter is meaningless.** `arch.h` says that a
family which cannot be added without editing `runtime.c` means the interface is lying. It did
not have to be edited. But `kv_cache` has nowhere to go here, so the state lives in the model
and resets when `pos0` is zero — which the harness's `-r` mode makes load-bearing, since a
second run of the same prompt would otherwise answer with the first one still inside it. Two
runs in one process produce identical text, which is the check for that.

**A reader bug fell out of the bring-up, and it was not about Mamba.** `gguf_dequant_row`
returned success on a row that is not a whole number of blocks, and filled the tail with
whatever followed in memory: 48 values of Q8_0 decoded as the 34 bytes of one block, the last
sixteen floats uninitialised, one of them reading -3.2e28. The guard was `rb == 0`, which only
catches a row shorter than a block — `gguf_dtype_nbytes` divides, so the remainder vanished.
Every embedding lookup in this tree goes through that function. Fixed by checking the block
size directly; the file that exposed it is a Mamba checkpoint whose `ssm_dt` rows are 48 wide,
which current llama.cpp refuses to load at all.

Speed, warm, against `llama-bench` on the same f16 file: decode **21.4 / 23.6 t/s against
58.64**, prefill 24.7 / 30.3 against 309.74. The profile says where, and it is not where the
architecture would suggest: the scan with its exponential per state element is 10.5 percent,
the convolution 1.3, and the projections 46 with the head at 21.5. The model is f16 and this
tree's fast kernels are for the packed formats — 257 MB a token at 23.6 t/s is 5.6 GiB/s where
Q4_0 reaches 17. The reference manages 14 on the same file. So the gap is an f16 matvec
question rather than a Mamba question, and it belongs to every f16 model here.

---

## 2026-09-11 — what stands between this tokenizer and qwen2, named exactly

The two whitespace shapes Qwen still disagrees on were attempted and the attempt is reverted.
It is worth the entry because it found the blocker, which is not where anyone would look for it.

qwen2's pattern, read from llama-vocab.cpp rather than remembered:

    (?:'[sS]|…)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+

Implementing its whitespace alternatives faithfully — a run ending in newlines goes whole, any
other run gives up its last character, and the word after it may take a character of any kind
rather than only a space — fixed both cases that failed and broke two that passed. Not a
mistake in the implementation. The alternative that decides those two is the fourth one,
` ?[^\s\p{L}\p{N}]+[\r\n]*`: **a run of punctuation swallows the newlines that follow it**,
and it is tried before any whitespace rule. `def f():\n` is `def`, ` f`, `():\n` — the
reference has one token for `():Ċ` where a whitespace-first reading produces `():` and `Ċ`.

The crude rule this tree carried before — scan to the next space — reproduced that by accident,
which is why space-indented code always matched and tab-indented code never did.

So the blocker is not whitespace at all. To know where a run of punctuation ends, one has to
know what `\p{L}` and `\p{N}` are over Unicode, and this gate has Cyrillic in it and an
emoji: letters and symbols land in different alternatives of that pattern, and "anything above
0x80 is a letter" gets the Cyrillic right and the emoji wrong. Approximating character classes
is how the previous attempt in this file became a regression, so no third approximation was
built.

What it would take, stated so the next person does not rediscover it: codepoint category
tables for L and N, which is what llama.cpp's unicode.cpp carries, and then the alternatives
in their written order. Until then Qwen keeps two known divergences, both in this log with
their ids, and OLMoE has none.

---

## 2026-09-10 — one pre-tokenizer where the reference keeps several

The byte-level splitter treated `' '` as the only whitespace. Everything else — tab, newline,
carriage return — fell through to the branch that scans for the next space, so `x\n\t\tdeep`
became `x` and `\n\t\tdeep` where the reference reads `x`, `\n\t`, `\t`, `deep`. Space-indented
code agreed by luck, which is why it went unseen through twenty-four gate checks.

The rule GPT-2 actually uses: `\s+(?!\S)` takes a whitespace run whole when nothing follows and
otherwise gives up its last character, and what happens to that character is decided by the
alternatives after it — ` ?\p{L}+` and its siblings begin with an optional *space*, not with
optional whitespace. A trailing space joins the word; a trailing tab or newline stands alone.

Correcting that alone was a regression, and the measurement said so before it was committed:
Qwen went from passing every whitespace shape in the battery to failing four of them. The
reference does not have one pre-tokenizer. It has a regex per family and picks by
`tokenizer.ggml.pre`, a key every file here carries — `olmo` for OLMoE, `qwen2` for the Qwen
checkpoints, absent for Gemma 4, which takes a different path anyway. qwen2's word may absorb
one preceding character of any kind rather than a space, and a run of newlines is a single
piece; those are different rules, not a better or worse version of the same one.

So both are kept and the key chooses. The qwen2 branch is what this tree has always done, now
named rather than assumed; the other is GPT-2's rule, and a file with no key or an unrecognised
one gets it, which is where llama.cpp falls back too.

Twelve whitespace shapes against `llama-tokenize`, before and after:

| | before | after |
|---|---|---|
| OLMoE (`pre=olmo`) | 3 differ | **none** |
| Qwen 0.5B (`pre=qwen2`) | 2 differ | 2 differ, the same two |

Not a claim that the tokenizer is right — a claim that it is right in one more family and no
worse in the other. The two Qwen cases are qwen2's own rules, still unimplemented, and they are
written down rather than left to be rediscovered:

    x\n\t\tdeep      ours 87,198,298,32880        reference 87,198,197,197,32880
    one\n   \n  two   ours 603,198,256,715,220,1378 reference 603,58958,220,1378

The first is a word taking a tab; the second is `\s*[\r\n]+` swallowing a whole mixed run.
Both need the qwen2 pattern rather than an approximation of it.

Also in this entry, from the same pass: three warnings this tree gained with the Q4_K work are
gone. Two were an `sub_o` left unused when the accumulate moved, and one was a positional
initializer that stopped mentioning `nt_qjob_i8`'s new fields — which is the shape of a bug
this file has had before, so it is spelled out with designators now. `notorch.c` compiles
without a warning again.

---

## 2026-09-10 — the opening token, and the default that was costing a model its voice

The harness prepended a beginning-of-text token for Gemma 4 and for nothing else. The
other two encoders — SentencePiece and byte-level — did not read the key at all, so on
a llama-family file the model was reading a prompt whose first position was not the one
it was trained to see. `llama-tokenize` on nano_arianna Q8_0 answered
`1,338,3228,282,4135,313` where this answered `338,3228,282,4135,313`, every id after
the first identical, on all four texts that ran.

**The obvious fix was wrong and the model said so.** Following the reference — prepend
for SentencePiece when the file does not declare — gave, at temp 0 on the same prompt,
`the pain,  there there there there there there there` where the same model without a
prepended `<s>` says `the cathedral of the French language, the most important document
in the world.` "Resonance is" degenerated to whitespace. Three prompts, three
degenerations. This model was not trained with an opening marker, and the file does not
record that.

**So the rule is the file, and silence means nothing rather than a guess.** Every
foreign model on this machine states the key outright: Ministral-3-3B `true`,
Qwen3.5-0.8B, Qwen3-4B, smallcoder-303M, wtforacle and doe-coder all `false`. The only
file that omits it is one of ours. Ministral is the one that matters twice, because it
is a *byte-level* file that wants the marker — so "byte-level means no BOS" is not a
safe default either. The key is the answer; the scheme is not.

Gemma 4 keeps its default of one, because that default was measured rather than assumed:
without the marker it answers a different question. That is a statement about that
family and it does not spread.

Where that leaves the gate, across four families: nano_arianna 8 of 8, Qwen3 8 of 8,
**Ministral 8 of 8** — the last is the check on the other half of the rule, a foreign
file that declares `true`, now prepended and identical to the reference. smallcoder
stays at 7 of 8 on the pre-tokenizer split already recorded below, unchanged by any of
this.

The disagreement that remains is declared rather than hidden. `notorch -T` says on
stderr whether the file asked, and the gate prints `identical after the reference's
undeclared bos 1` instead of either a green that conceals a difference or a red for a
question the file never answered.

And the fork this looked like it needed did not exist: the fix landed in
`examples/bpe.c`, which `examples/infer_llama.c` shares, so the example prepends where
the file asks too and `test_parity.sh` stays green — no second reference, no third
binary, and the runs made through the example get the same correction.

---

## 2026-09-10 — the vocabulary goes into the file, and three things the gate found on the way

`tools/gguf_add_tokenizer.c` writes a byte-level BPE vocabulary into a GGUF
that has none. Resonance 200M was one: 243 tensors, eleven architecture keys,
and a vocabulary that lived in its trainer's source as 16128 integer merge
pairs — readable by the AML program it was written for and by nothing else.

The integers are ids in the space the weights were trained in: id *i* is byte
*i*, id 256+*k* is the *k*-th merge. GGUF wants strings, so each id is spelled
in the GPT-2 byte-level alphabet and the merges are those spellings in pairs.
Order is the weights' order, not the alphabet's: sorted differently, the
tokenizer addresses different rows of the embedding table and the model answers
fluently and wrongly.

Nothing in the tensor data moves. The header is rewritten with three more keys,
the existing keys are copied as bytes — `gguf_open` skips array-valued ones and
cannot give them back — the tensor directory is re-emitted with its offsets
unchanged, and the data section goes across whole. 398 408 608 bytes in,
398 908 384 out.

**The tool's own check caught the tool's first bug.** Reading "every integer in
the file" is the obvious way to parse the merge list and the wrong one: the
trainer's C header also states its vocabulary size and merge count in its
`#define`s and comments, which added four pairs and made a vocabulary four rows
longer than the model has. `resonance.vocab_size` in the file said 16384
against the 16388 those merges produced, and the run stopped. Integers now
count only inside brackets when the file brackets them.

After: `make test_bpe` on the new file reads a byte-level scheme with 16384
tokens and passes all seven round-trips, and `notorch <file> "The field is"`
tokenizes, runs and prints *"not a fixed point, but a living field where every
wave is a wave in the air, a"* — the same text the reference produces from ids,
now from one file with nothing beside it.

**Three findings, in falling order of how much they matter.**

*The harness never prepends BOS.* Pointing `test_tokenizer.sh` at a
SentencePiece model for the first time made it visible: on nano_arianna Q8_0
the reference answers `1,338,3228,282,4135,313` where we answer
`338,3228,282,4135,313`, and every id after the first is identical on all four
texts that ran. The file carries no `add_bos_token` key and `bos_token_id = 1`;
the reference's rule is the key when present and otherwise the tokenizer's
default, which is true for llama/SPM and false for gpt2 — smallcoder-303M says
`add_bos_token = false` explicitly, which is why byte-level models passed. So
for most llama-family files the model has been receiving a prompt without the
token it was trained to see. Not fixed here, and the reason is a fork rather
than an omission: `examples/infer_llama.c` does not prepend either, so adding
it breaks `test_parity.sh` by construction. The example is the wrong reference
for this question and `llama-tokenize` is the right one, but retiring a frozen
reference is a decision, not a patch.

*`bpe_encode` splits on spaces where the reference applies a regex.* On
smallcoder-303M, an indented multi-line text diverges at one position: ours
`...711,203,264,442...` against theirs `...711,284,442...`, one of their tokens
against two of ours, everything before and after identical. A newline followed
by indentation is one merge in their pre-tokenizer and two symbols in ours.
Seven of eight texts pass; this is the eighth. Same shape as the OLMoE
added-token find — the gate was not weak in its texts, it was weak in its
corpus, and Qwen and Gemma happen to split this text the same way we do.

*llama.cpp cannot load `resonance` at all* — `unknown model architecture` — so
parity against the reference engine is unavailable for the Method's own
families by construction. It reads the file, reports its format and size, and
stops at the architecture table. Worth knowing before a campaign that plans to
hold llama.cpp beside every model: Resonance and Janus are measured against the
Method's own forward, and only the standard families get Gerganov.

**Three gate defects fixed in passing, all exposed by running it here.** A
model the reference cannot load is now SKIPPED with the reason printed instead
of reporting eight mismatches against an empty answer. Zero checks now report
SKIPPED rather than a green with nothing behind it — the same lie as the red
with nothing behind it. And the reference's output is read under `LC_ALL=C`,
because the awk macOS ships aborts on a multibyte character it cannot convert
and two of the gate's texts are Cyrillic and emoji; those two now compare and
pass.

---

## 2026-09-10 — Resonance comes home, and the file's shapes are written backwards

`harness/arch_resonance.c` runs Resonance 200M — E=768, H=12, D=64, FFN=2048,
V=16384, 20 blocks, ctx 2048, rrpram_rank 48. It is the Method's own
architecture and the first one here that was already running somewhere else:
the forward has lived in `arianna.c/tools/resonance_forward.h`, behind an AML
program, since long before this harness existed.

A block runs two attentions over one set of values. The first is the ordinary
content attention. The second, RRPRAM, never looks at a key: it maps the
normalised input through a learned low-rank basis, `temp[r] = Σ_e xn[e]·wr_a[h,e,r]`,
and scores position *j* against a second learned basis, `Σ_r temp[r]·wr_b[h,r,j]`.
One is addressed by content and the other by position, over the same V, and a
per-head sigmoid decides the mix. The second basis carries the context length
in its shape — `wr_b` is [H, R, T] — so past T the model has no basis at all.

**The port was wrong and the gate said where.** Not the architecture: the
shapes. This file writes `ne` outer dimension first, the reverse of the ggml
convention `wt_load` reads. `mlp.w_gate.weight` is `ne=[2048,768]` where a
llama-family file would write `ne=[768,2048]`, and `wr_a` is `ne=[12,768,48]`,
which only reads as [H,E,R] outer-first. Square matrices hide it completely —
`wq/wk/wv/wo` come out identical either way — and every other tensor comes out
transposed, which is fluent, confident, wrong text. The shapes now come from
the architecture's own config, the way the reference always took them; the
dtype still comes from the file.

Finding it took a bisection rather than a reading. Position 0 was the lever:
there the softmax is over one score, so both attentions reduce to V exactly and
the blend is V whatever the gate says, and RoPE at pos 0 is the identity. That
left embedding, norms, projections and MLP — and the residual stream matched
bit for bit at the entry to block 0 and differed by 4.39 at block 1, so the
fault was inside one block with two thirds of it already excluded. Dumping the
blend narrowed it to what came after.

**What the comparison measures now.** Logits, not text, against the reference
forward built standalone against this tree: at one position the two agree bit
for bit, 0.000e+00 across all 16384; from two positions on, 1.3e-05 to 1.8e-05
absolute against a mean |logit| of 1.589. That residue is named rather than
tolerated — rebuilding the port with `-U__ARM_NEON` gives 0.000e+00 at two,
three and twelve positions, so it is exactly the four-lane accumulation in
`dot_f32`/`axpy_f32` against the reference's scalar loops. Twenty greedy tokens
are identical: "The field is not a fixed point, but a living field where every
wave is a wave in the air, a".

Red hand on both halves of the block, and the second one is why this gate reads
logits. Swapping content and rrpram inside the per-head gate moves the argmax
from 432 to 262 and the logits by 4.8. Transposing `wr_a` **leaves the argmax at
432** and moves the logits by 5.6 — a text comparison would have called that a
pass. `harness/test_resonance.sh` holds the reference's eight largest logits in
`tests/resonance_golden_v3.txt` at a 1e-3 tolerance, and reads 4.29e-06.

Adding the family needed no change to `harness/runtime.c` or to the interface —
one file, one line in the table, and one local loader that overrides the shape
convention for this file.

Still open, and it is what stops this being finished: **the GGUF carries no
tokenizer.** No `tokenizer.ggml.tokens`, no merges, no scores — 243 tensors and
eleven architecture keys. The vocabulary lives in `arianna.c`'s source as 16128
integer merge pairs, so neither this harness nor llama.cpp can read the file on
its own, and the gate above had to be driven by ids. The canonical tokenizer on
the Hub confirms what those integers mean: all 16128 merge pairs match its
string pairs exactly, and its `idmap` shows the model's id space is byte-order
— id *i* is byte *i*, id 256+*k* is merge *k* — while the Hub's JSON is in
`tokenizers`' own codepoint-rank order. Baking the vocabulary into a copy of
the file, in byte-order, is the next piece.

---

## 2026-09-09 — Q4_K keeps four running sums, and stops being the slow format

Q4_K read 13.0 GiB/s where Q4_0 read 17.3 on identical byte counts — 144 bytes per 256 values
in both. The difference was never memory; it was eight scalar unpackings of a six-bit (scale,
min) pair and eight scalar float accumulates per super-block, where the block format has one
cheap accumulate per 32 values and nothing to unpack.

Both are now vector work. `nt_q4k_scales4` produces all eight pairs from the twelve packed
bytes without leaving the vector file — fifteen operations for what `nt_get_scale_min_k4` does
in about six per pair — and `nt_q4k_acc4` spends them four sub-blocks at a time into four
running sums, added together once at the end of a row.

Measured, warm, three runs each:

| | before | after |
|---|---|---|
| kernel alone, [50304, 2048] | 13.1 / 13.3 / 11.7 GiB/s | **17.5 / 17.8 / 15.6** |
| decode, a 100% Q4_K model | 9.4 / 8.7 / 8.9 t/s | **11.3 / 10.8 / 10.7** |
| prefill, same model | 6.0 / 5.4 / 5.4 t/s | **9.8 / 9.0 / 8.9** |

Q4_K now reads at the rate Q4_0 does. Prefill gains most because the batched and SMMLA kernels
got the same treatment, which they had to: **four running sums is a different order of
additions from one, and `tests/test_qmatmul.c` compares the per-token and batched kernels by
bit pattern rather than by tolerance.** Changing one kernel alone turned that gate red, and the
only honest way forward was to move all three together — per-token, batched sdot, and the
SMMLA pair — so lane *i* carries the sub-blocks whose index is *i* mod 4, ascending by block,
in every one of them. The gate is green again and it means what it always meant.

What is genuinely different from before this change: every Q4_K result now rounds in a new
place, and numbers recorded in this log before today will differ in their last bit. The oracle
in `tests/test_qmatvec.c` — an independent dequantise-then-BLAS path — puts the packed kernel
at relative error 1.5e-06 and the integer one at 0.0049 against a tolerance of 2e-2, which is
where they were. Greedy text on a Q4_K model is identical to the reference.

Two things found on the way. `gguf_quantize` skips 3-D tensors entirely, so requantising a
mixture leaves its experts untouched — OLMoE came back 6.9 percent Q4_K with 93 percent still
Q4_0, and the tool is unusable for mixtures until that is fixed. And `qwen05b_q4km.gguf`, which
this repo has treated as its Q4_K model, is 6.1 percent Q4_K: at n_embd 896 almost nothing
divides by 256, so the quantizer's documented fallback sent it to Q5_0. Measurements of "a
K-quant model" taken on that file measured Q5_0.

Also: `test_qgather`, a 146 KB binary, was committed by accident and is untracked now —
`.gitignore` does not reach a file that is already in the index.

---

## 2026-09-09 — where the K-quant kernel loses its quarter, and two ways of not getting it back

`bench_dtype` put Q4_K at 13.0 GiB/s against Q4_0's 17.3 on identical byte counts — 144 bytes
per 256 values in both formats, so the difference is arithmetic and not memory. This entry is
what that quarter is made of and two attempts at it that made things worse, which is the useful
half.

**Where it goes.** Replacing `nt_get_scale_min_k4` with a wrong-but-cheap substitute takes
Q4_K from 13.1 GiB/s to **15.4**. That is not a fix — the arithmetic is nonsense — but it is an
honest clock: unpacking eight (scale, min) pairs out of twelve packed 6-bit fields is roughly
eighteen percent of this kernel. Everything else it does, Q4_0 does too.

**First attempt: fold the eight sub-block totals with a pairwise tree.** The AVX2 body has done
this since it was written; the NEON one still drained each of the eight with its own `vaddvq`,
which leaves the vector unit for a scalar register with the next drain waiting behind it. Six
`vpaddq` instead of eight `vaddvq` measured **11.7 to 13.1 GiB/s against a 12.6 to 13.8
baseline** — no better, probably worse. Collecting the partials into an array to fold them
appears to cost more than the drains it removes.

**Second attempt: hoist the unpack above the dot products,** so the scalar work overlaps the
vector work rather than sitting between each dot and the multiply that consumes it. The AVX2
body does this too. Measured **10.9 to 11.6** — clearly worse. Two small arrays of eight bytes
are enough to spill.

Both attempts were structural changes that the compiler was already handling better on its own,
and both are reverted. The tree is unchanged by this entry; only the knowledge is new.

**What would capture it, and why it is not done here.** The unpack has to become vector work
feeding a vector accumulate, with nothing round-tripping through memory in between. That means
reordering the float sum inside a super-block — and `nt_q4k_acc` exists precisely to stop that:
it spells out both fused operations so that the per-token, batched and SMMLA kernels round in
the same place, and `tests/test_qmatmul.c` compares them by bit pattern rather than tolerance.
The three would have to move together, and the results would differ in the last bit from every
number this tree has recorded. That is a decision about what the library guarantees, not an
optimization, and it belongs to whoever makes such decisions rather than to whoever noticed the
eighteen percent.

---

## 2026-09-09 — eight experts, one fan-out, and a smaller number than the one predicted

`nt_qmatvec_i8_gather` takes one activation and a list of weight bases and dispatches them as
one matrix: the activation is quantized once instead of once per slice, the pool is woken once
instead of once per slice, and a worker's run of rows is as long as the whole gather rather
than one expert. The experts stay where they are — a mixture's chosen eight are scattered
through sixty-four and copying them adjacent would cost exactly the bandwidth this is meant to
save. The pool's row cursor walks the slices as if they were one matrix and maps each claimed
chunk back, splitting it where it straddles a boundary.

What it is worth, warm, six runs: decode **18.2 / 19.0 / 18.8 / 18.8 t/s against 18.4 / 18.1 /
18.4 / 18.2**, and in the profile the expert matmuls go **717 ms to 662** for the same 24
tokens — 432 MiB a token at 13.25 GiB/s before, 15.3 after.

That is two or three percent of decode, and the estimate that justified building it said
fifteen. The estimate was wrong in a way worth writing down: it priced all 432 MiB of expert
weight at the 17.3 GiB/s the attention weights already reach, but only gate and up share a
token's activation and can be gathered — 288 of the 432. `down` takes a different vector from
each expert and is not the same operation. Two thirds of the bytes, moved most of the way, is
the whole of it.

Kept regardless, for two reasons that are not the speed. Parity is bit-identical — the output
is the same floats, which `tests/test_qgather.c` checks against the loop it replaces rather
than trusting, at five dtypes and at shapes where the chunk size does not divide the slice, so
chunks land across boundaries. And the entry is not OLMoE's: any mixture this tree meets reads
its experts this way.

The gate was built by breaking it twice. Writing a slice's rows into the gather's base rather
than its own stretch of the output fails six checks; ignoring the slice boundary when a chunk
straddles one fails five. The first version of the test failed for a reason of its own making
— weights filled with counted bytes give a NaN f16 scale, and NaN compares unequal to itself,
so it reported a broken kernel where the kernel was fine. The weights are quantized from
floats now, and the note is in the file for whoever writes the next one of these.

Still open, with numbers: the head reads 80.6 MiB a token at 12.5 GiB/s where attention manages
17.3, and it is the one Q6_K tensor in the file. Whether that is the format or our kernel for it
is a measurement nobody has taken.

---

## 2026-09-09 — the harness can be asked twice, and says how much of the model is in memory

`-r N` runs the same prompt N times in one process. The load happens once, so what is timed is
the model running rather than the model arriving. Before every run — including a lone one — the
harness prints how much of itself is resident and how much the machine could still give it,
because on a phone those two numbers decide the result more than anything in the arithmetic
does.

The reason for both is a measurement that was worthless and had already been written down.
OLMoE is 3.66 GB on a machine with 7.6, and the same binary on the same file gave 6.7 t/s and
18.8 t/s within one afternoon — the difference being whether 1.2 GB happened to be free. On
that basis this log carried "16.5 t/s, 77 percent of the reference" and a decode profile
putting 62 percent in the expert matmuls. Both are withdrawn. Three explanations were built on
them and all three are withdrawn with them: that the gap was in 384 dispatches per token, that
gathering the chosen experts into one call was worth 21 percent, and that scattered expert
reads cost twice contiguous ones. The first was contradicted by a bench on the same shapes; the
second measured adjacent experts, which routing never produces; the third was two runs, and six
repeats of the same command gave 13.2 to 15.2 GiB/s with nothing near the 7.5 it rested on.

What the mode gives instead, on a warm process with residency printed beside each line: run 1
at 2.86 GiB resident decodes 7.9 t/s, runs 3 through 6 at 3.17 GiB decode 18.4, 18.1, 18.4,
18.2. Two percent apart, and the line above each says why. Against `llama-bench` at `-t 4`,
24.30 ± 0.19 on the same file, that is **75 percent** — and now both sides are warm, which the
earlier comparison was not: `llama-bench` loads once and iterates, while a fresh harness
process faults in 3.66 GB first.

The warm profile is a different picture from the cold one: FFN 61.2 percent, `qkv+bias` 16.1,
head 11.8. The FFN reads 453 MB per token in 29.9 ms, which is 14.8 GiB/s and matches a
standalone bench of the same shapes — so the expert matmuls are running at the rate this
machine gives, and there is no mystery left in them.

One finding is left deliberately unused. The block holding the router took 26.7 percent of
decode for seven percent of the bytes: `ffn_gate_inp` is the family's one f32 weight, and f32
goes through a matvec without the integer kernel's dot instruction. Packing it to Q8_0 at load
is worth about nine percent of decode, 18.6 to 20.5 t/s — and it breaks parity on one prompt in
three, because routing is a discrete decision. A small numeric change reorders neighbouring
scores, a different eight of sixty-four run, and the text stops matching the reference, which
routes in f32. The measurement is in the source beside the code that does not use it. Trading
correctness for nine percent is a decision to be made out loud, not a side effect.

Also from review, and the same class as two before it: a check labelled "starts at the right
row" whose predicate also tested the row count, so a slice with the right base and the wrong
height failed under a label that did not mention height.

---

## 2026-09-04 — four on the mixture, and the one that would have answered with seven eighths

Review on the OLMoE merge, all four fair, and one of them a wrong answer rather than a crash.

`wt_expert` refused to slice a weight held as expanded f32, taking only the packed form. That
did not fail loudly: the caller logged once and skipped that expert, so a model whose expert
tensors fell back to f32 — which is exactly what happens to a dtype with no packed kernel —
would have run with seven of its eight and said nothing. The expanded form is a contiguous
`[rows, cols]` and slices by the same arithmetic; refusing it was refusing the case the
fallback exists for. The docstring said so too and now does not.

`tests/test_wt_expert.c` gates both forms without a model: rows are filled with their own
index, so a slice that lands wrong reads a number naming where it landed. Thirteen checks,
including the three refusals that must stay refusals — past the end, negative, and a weight
with no data at all. Restoring the old `!src->q` condition fails the five f32 cases and
nothing else, which is how the gate was shown to bite.

The rest: `olmoe.expert_count` came out of the file and went unbounded into a `taken[1024]` on
the stack, so a header claiming more experts than that would have written past it — the count
is now checked against the buffer it indexes. `bpe_encode` handed a NULL tokenizer to the span
path, which reads `t->byte_cp` on its first line. And the expert loop's failure branch dropped
one expert of eight; it now drops the whole feed-forward for that token, because a missing
contribution shows in the output and a quietly missing expert does not.

Gates: 15 green including the new one, tokenizer identical on 24, llama parity identical on
three prompts, olmoe parity identical on three.

---

## 2026-09-04 — the first mixture, and the tokens that were never in the alphabet

`harness/arch_olmoe.c` runs OLMoE-1B-7B: sixteen layers, sixty-four experts each, eight used
per token. It is the first architecture here whose weights are not read in one sweep. A dense
model streams every byte of every layer; this one reads an eighth of its feed-forward, but
reads it gathered — eight slices chosen per token out of a 75 MB region per tensor per layer.
Everything this library has been tuned on assumed the sweep.

Adding it needed no change to the family interface, which is what `arch.h` claims of itself.
It needed one helper: `wt_expert`, which is arithmetic rather than a new idea. A stacked
expert tensor is 3-D, `[n_embd, n_ff, n_expert]`, and `wt_load` already reads that as one
matrix of `n_ff * n_expert` rows — so expert *e* is that matrix with a shorter row count and a
shifted base, and nothing is copied. `gguf_type_size` became public to make the shift
computable, and `tools/gguf_quantize.c` lost its private copy of it.

The routing is the reference's and not the usual shape of these things: softmax over all
sixty-four, top eight by that probability, and the weights are those probabilities as they
stand — no renormalisation over the chosen eight (`norm_w = false` at the call site) and no
scale (the file carries no `expert_weights_scale`). Both are common elsewhere and wrong here.
Q and K are RMS-normalised over the whole projection before the heads are split out, with a
weight vector of `n_embd` — gemma4 normalises per head, and the two are one reshape apart.

**The tokenizer was the real find, and it was ours.** OLMoE's vocabulary carries twenty-five
tokens the file marks USER_DEFINED, and they are runs of *real spaces* — token 50274 is four
bytes of 0x20, not four 'Ġ'. No sequence of merges over the byte-level alphabet can ever spell
one, so the reference matches them against the raw text before BPE runs and encodes only what
lies between. We had no such pass, on either side: indentation was lost when encoding and lost
again when printing, because a literal space is not in the byte-level table and got dropped.
`gguf_read_i32_array` reads `tokenizer.ggml.token_type` to find them; CONTROL tokens are left
out on purpose, since the reference only splits those when asked to parse specials.

Why it went unseen is the part worth keeping. `harness/test_tokenizer.sh` **already** had a
repeated-spaces text and an indented-code text, and they had passed for as long as they
existed — on Qwen and Gemma, whose vocabularies have no such tokens, where both
implementations happen to split the same way. The gate was not weak in its texts; it was weak
in its corpus. OLMoE is in its default list now, 24 checks instead of 16, and removing the
added-token pass fails exactly those two texts and only on that model.

Against the reference, cold: parity is identical on all three prompts, tokenizer identical on
24. Decode **16.1 / 16.8 t/s against llama.cpp's 21.41 ± 1.15 — 77 percent**, where the dense
models sit at 97. The gap is not a mystery and is not a defect: the reference gathers the
eight chosen experts into one `mul_mat_id`, while this does eight separate matvecs, twenty-four
per layer against three, 384 dispatches per token. That is the next piece of work and it now
has a number.

---

## 2026-09-04 — six review points, and one of them was a comment that lied

The worst of the six is the smallest. `NT_CACHELINE` carried a note saying the line size was
"read from sysfs … rather than assumed", beside a `#define` of 64. Sysfs is where **I** read it,
by hand, while writing the change; the code reads nothing, and alignment is a compile-time
decision so it could not. A comment that describes behaviour the code does not have is the same
failure as a commit message that does, and this log has spent a week saying so. It now states
what it is: a constant, chosen because every core this has run on reports 64, wasteful rather
than wrong if some machine reports more.

The rest, all real:

- `tests/bench_claim.c` took its thread count straight from `atoi` while sizing its arrays at
  64, so `./bench_claim 128` wrote past `pthread_t th[]`, and a zero divided by zero in
  `id % nthreads`. Both arguments now go through a parser that takes the whole string in range
  or says why it did not, and `sched_getaffinity`'s return is checked rather than assumed.
- The same file uses Linux affinity APIs and would not compile on macOS, which this repo
  builds on. Guarded, with a `SKIP` main elsewhere — verified by compiling the other branch
  with the condition forced false under `-Wall -Wextra`, not by reading it.
- `1L << 40` as the upper bound for `NT_QMV_THREAD_MIN` is undefined where `long` is 32 bits.
  `LONG_MAX` and `INT_MAX` say the same thing without the shift.
- `(void)e;` left over from the plan refactor, where `e` is used three lines above.
- Integer-to-pointer casts through `long` in the benchmark's thread argument, now `intptr_t`.

Nothing here moves a number; the gates are unchanged and decode is where it was.

---

## 2026-09-04 — the false sharing was real and it was not the point

The pool coordinates through three counters. `offsetof` said where they sat: `shutdown` at
232, `generation` 236, `busy` 240, `next` 244 — one 64-byte line, with the job description
starting at 248 in the same line. Every one of the sixty-four row claims a matvec makes wrote
that line while the other workers were reading it.

Separating them changes nothing measurable in decode. Four runs each, cold: Gemma
11.2 / 11.1 / 11.1 / 11.1 against 11.1 four times, Qwen 56.4 / 56.5 / 56.9 against
56.2 / 57.2 / 56.3 / 56.3, and at `NT_QMV_CHUNKS=64`, where claims are four times as frequent,
53.0 against 53.3. That is a null result and it is reported as one.

But "no effect in decode" and "no effect" are different claims, and four workers cannot settle
the second. `tests/bench_claim.c` measures the claim alone — a worker reads `generation` the
way the spin loop does, then claims a row — and the sharing costs plenty: **51.9 Mclaims/s in
one line against 121.3 separated at four threads, 2.34x**; 1.25x at one thread, 2.31x at three,
1.95x at eight.

Both facts fit together in arithmetic. A matvec makes 68 claims: 1.3 us shared, 0.6 separated.
A token runs a few hundred matvecs and takes about ninety milliseconds. The saving is a
fraction of a millisecond, which is exactly the nothing the decode measurement found.

The layout is separated anyway, and the reason is the ratio rather than the milliseconds: it
costs 192 bytes in one global, the operation genuinely runs twice as fast, and anything that
claims more often — more cores, finer chunks, smaller matrices — moves the arithmetic. Both
pools get the same treatment. What this entry does not claim is a speedup, because there
isn't one here.

Three review points on the merges, all fair. `NT_QMV_SPIN` was parsed with `atoi`, which maps
junk to zero — and zero is a valid setting meaning park on every wait, the worst one there is.
`NT_QMV_SPIN=off`, written by analogy with `NT_QMV_POOL` where "off" is accepted, would have
silently chosen it. Every knob now goes through one parser that takes the whole string or
prints why it did not. `tests/test_plan_race.c` used `pthread_barrier_t`, which POSIX makes
optional and macOS does not have, and that test is in the default `make test` — replaced with a
mutex and a condition variable. The `test_tsan` target compiled without `$(CFLAGS)` and
`$(BLAS_FLAGS)`, so it sanitized a different configuration than the one that ships.

One part of that review did not hold up: the concern that `A && { …; exit 1; } || C` lets a
detected race exit zero. Checked against a genuinely racy build — 3215ed0, before the plan was
made once — and the recipe prints RACE REPORTED and exits 1. `exit` inside the group ends the
shell before `||` is reached.

---

## 2026-09-03 — the workers were going to sleep between matvecs

A worker looks for its next job for a while before parking on a condvar, and the budget for
that looking was 20000 iterations. Between two matvecs of one token the gap is the scalar work
— norms, rope, softmax, quantizing the activation — and some of those gaps are longer than
20000 iterations covers. Every one of them parked three workers and woke them again through a
futex.

Raising the budget, four cores, decode t/s on Gemma 4 E2B and Qwen 2.5 0.5B: 20000 -> 10.5 /
52.7, 200000 -> 10.9 / 56.1, **500000 -> 11.1 / 56.5**, 1000000 -> 11.1 / 56.1, 4000000 ->
11.1 / 57.6. Flat past the knee at half a million, which is the new default.

Spinning does not cost what it looks like it costs, and the CPU seconds beside the wall clock
say so: 11.6 cpu-s at 20000 against 11.3 at 500000 for the same 24 tokens, wall 5.53 s against
4.98. Parking and waking spends more cycles than looking does. What it does cost is a core held
for about ten milliseconds after the last dispatch before the worker gives up — free for
continuous decoding, a small drain for a process that runs one matvec and waits.

Cold, three runs each, against the previous default and the reference at `-t 4` on the same
files: Gemma **10.6 / 10.0 / 10.6 -> 11.0 / 11.0 / 11.1** against llama.cpp's 11.33, Qwen
**52.3 / 52.1 / 52.5 -> 56.4 / 56.0 / 55.7** against 57.98. Decode is at 97 percent of the
reference on both, from 93 after the core work and 76 and 55 before it.

An old note in this log said the opposite — that a long spin halved throughput on two cores,
2.8 t/s against 5.1. That measurement was taken before the pool pinned one thread per core,
and it was measuring two threads sharing one core, where a spinner starves the thread doing the
arithmetic. With placement settled the sign reverses: on two cores now, 8.1 at zero budget
against 8.95 at 200000. The old number was about placement, not about spinning.

One guess died on the way. The three counters the pool coordinates through — `generation`,
`busy`, `next` — are consecutive ints in one cache line, so every chunk claim invalidates the
line the others spin on, and false sharing predicts that more spinning hurts. It helps, all the
way to four million. Worth separating those fields anyway, but that is a different change with
its own measurement, not the explanation for this one.

`test_qpool` now also runs at `NT_QMV_SPIN=0`, which is the only way the park-and-wake path
executes at all — at the default budget a worker essentially never reaches the condvar. Said
exactly, because it was tried: that run caught nothing the default run missed. A lost wakeup is
a race and no bit comparison finds it; corrupting the busy count, the hazard the dispatch
comment warns about, fails both runs. It is coverage before the next refactor touches that
path, not a second detector.

---

## 2026-09-03 — one plan behind one guard, and the five races a review only half saw

Review on the pinning merge pointed at `nt_qmv_target_cpus`: a `cpu_set_t` cached in a
function-scope static behind a lazy `if (n < 0)`, with nothing synchronising it. The concern
is right and it is not narrow. This library has two worker pools behind two separate
`pthread_once` guards, so a program calling the float matvec from one thread and the integer
matvec from another runs both initialisers at the same instant, and four separate functions
each cached their answer that way. Patching them one at a time would have left the shape
intact, so everything the fan-out decides once — thread count, core set, pinning, granularity,
the threading floor — is now one struct built under one `pthread_once`.

The claim that the races are gone is a tool's answer, not an argument. ThreadSanitizer runs
here under `setarch -R`, because Android's ASLR is wider than its shadow mapping expects, and
`tests/test_plan_race.c` releases two threads through a barrier so the two initialisers
overlap on purpose. On the version before this change it reports **five**:

    host.7             nt_qmv_host_threads
    n.6                nt_qmv_fast_cpus
    set.2 (128 bytes)  the cpu_set_t the review predicted
    g_qmv_thread_min   not in the review
    enabled.1          not in the review

The last two were found by the sanitizer alone — neither the review nor I had them. After the
change: none. `make test_tsan` fails on any warning, and the test also runs in the ordinary
suite, where it checks that both pools agree on the plan and that each path matches its own
serial result. `g_qmv_thread_min` keeps a public setter, so it stays a global and is read and
written atomically, with a compare-and-exchange for the default so an explicit
`nt_qmv_set_thread_min` wins whichever happens first.

The refactor cost speed twice, and both cost was found by measuring rather than by reading.
`nt_qmv_spin()` is called from inside the innermost wait loop; routing it through the plan put
a libpthread call on every spin iteration, and hoisting it into a local per thread took decode
from 9.6-9.8 back toward 10.5. Then the accessor itself, holding a `pthread_once` call, could
not be inlined into `nt_qmatvec_i8` beside the shape checks: 10.4-10.6 with an occasional 9.3
against a flat 10.7 before, twelve runs each. Splitting it — an inlinable acquire load of a
pointer the initialiser publishes with release ordering, and an out-of-line slow path for the
first caller — removed the dips and left a steady 10.6.

**What remains, stated rather than buried: 10.6 against 10.7, about one percent, twelve runs
each and not noise.** Four atomic loads per matvec account for microseconds per token, so the
rest is most likely code layout, and chasing it further costs more than it returns. The trade
is one percent of decode for five removed data races, one of them a partially built CPU set
under concurrent start. Worth it, and the number is here so anyone can disagree.

Also from the review, both fair: the affinity test still said "three modes" after gaining a
fourth, and its `NT_QMV_PIN=0` mode reported a failure as "expected the plan's first core"
when what it expects there is the mask untouched — a message that would send whoever reads a
failure looking in the wrong place.

---

## 2026-09-02 — the prime core is the slow one, and the fix was in the chunking

Three big cores beat four: `cpu4-6` decoded Gemma 4 at 10.7 t/s against 10.5 on `cpu4-7`, so
adding the *faster* prime core cost three percent. Four explanations were tried and three died.

**Memory bandwidth, refuted.** A standalone streaming-read probe — threads reading disjoint
slices of a 384 MiB buffer, pinned before touching anything — gives 18.9 GiB/s on one core,
18.4 on two, 17.6 on three, 17.5 on four, 16.4 on all eight. One core already saturates this
memory system, and three against four is flat. Which also corrects an older claim in this log:
decode is not simply memory-bound. If it were, four cores could not decode 72 percent faster
than one, since the bytes arrive at the same rate either way. The scaling comes from the work
between the bytes — unpacking nibbles, applying scales, accumulating — and that part is
compute.

**Android holding the prime core, refuted.** Twenty idle seconds of `/proc/stat` put cpu7 at 34
busy ticks and cpu6 at 57, against 519-636 on the small cores. The prime core is the *least*
contended on this phone, not the most.

**A thermal or policy cap, refuted.** `scaling_max_freq` for cpu7 reads 2910000, every cpufreq
cooling device sits at state 0.

**What it actually is.** Sampling `scaling_cur_freq` during a decode: a thread pinned to cpu7
runs at **1.6-2.0 GHz while its neighbours hold 2.6**. The governor is `energy_aware`, the
prime core is expensive in its energy model, and a pinned thread cannot be migrated away — so
it is simply run slowly. Nothing in `cpuinfo_max_freq`, which reports 2.91 GHz for that core,
says any of this. In practice cpu7 is the slowest of the four big cores, and a chunk landing
there is the straggler everybody waits for.

That is a tail, and a tail is a granularity problem. Chunks per worker against decode t/s,
four cores, Gemma then Qwen 2.5 0.5B: 1 -> 9.9 / 55.9, 2 -> 10.3 / 52.9, 4 -> 10.5 / 54.4,
8 -> 10.6 / 55.1, **16 -> 10.7 / 55.9**, 32 -> 10.7 / 55.3. The default moves from four to
sixteen, and at sixteen four cores match the three that exclude the prime core — 10.7 either
way — so the answer is finer chunks rather than throwing a core away. Confirmed at three runs
each: `cpu4-7` 10.5 / 10.5 / 10.5 at four chunks against 10.7 / 10.7 / 10.7 at sixteen, Qwen
53.5 / 53.2 / 53.7 against 54.3 / 55.7 / 55.7. The float pool had arrived at sixteen on its
own; only the integer pool was still on four.

The core-selection rule is left alone. It would have had to exclude cpu7 on evidence that no
static file provides, and the thing it was compensating for is gone.

`tests/test_qpool.c` now runs at three granularities from the Makefile, since the division is
read once per process: coarse, default and fine must agree to the bit with the single-threaded
reference. Injecting the header's documented bug — one row skipped per chunk — fails all five
dispatches at every granularity, which is how the new dimension was shown to bite.

---

## 2026-09-02 — one thread per core, because the scheduler stacks them two to a core

The core-class work left an oddity in its sweep: two cores measured slower than one. Gemma 4
decode on `taskset -c 6,7` gave 5.1 t/s against 6.1 on `cpu7` alone, and `cpu5,6` — two cores
of the same 2.6 GHz class — gave 4.6, 8.8, 4.6 across three runs where every other
configuration repeated itself to the decimal.

Not a spread, two plateaus, and the ratio between them is 1.9. Sampling `/proc/<pid>/task`
through six runs said what that means: in the fast ones the two threads accumulate time on
cpu5 and cpu6, in the slow ones both sit on cpu5 and the second collects a quarter of the
first's cycles. One core doing the work of two. The scheduler is not being careless — a thread
that alternates spinning with parking on a condvar reads as half idle, two halves fit on one
core by that arithmetic, and the placement is decided once and kept for the run.

So the pool pins one thread per core, in order, instead of handing every thread the same mask.
Honouring an affinity mask somebody else set means honouring **which** cores they gave us; it
does not mean declining to use all of them, and a mask from `taskset` or a cgroup is usually
somebody reserving cores for exactly this. `NT_QMV_PIN=0` turns all of it off.

Six runs each, cold, with an unpinned control in the same sweep on the same hardware:

| | runs |
|---|---|
| `cpu5,6` pinned | 8.3 8.3 8.3 8.3 8.3 8.3 |
| `cpu5,6` unpinned | 4.5 8.8 4.6 4.6 5.8 8.8 |
| `cpu4,6` pinned | 8.3 8.3 8.3 8.3 8.3 8.3 |
| `cpu6,7` pinned | 7.7 7.7 7.7 7.8 7.7 7.7 (was 5.1) |
| all cores, default | 10.5 10.4 10.4 (unchanged) |

The control still swings, which is what makes this a difference rather than a story. `cpu6,7`
gains half again. Stated plainly: pinned 8.3 is about six percent below the *lucky* unpinned
8.8, because a pinned thread cannot step aside when Android wants that core for a moment — the
trade is six percent off the best case against eighty percent off the worst, and a number that
repeats. The default four-core path does not move; this is for masks somebody narrowed.

`tests/test_affinity.c` gains a fourth mode, `NT_QMV_PIN=0`, and its placement assertion now
reads "one core of its own" rather than "somewhere in the plan" — the old wording passed
whether or not the threads were stacked, which is exactly the failure this entry is about.

Left open and measured, not explained: three big cores beat four. `cpu4-6` gives 10.8 / 10.8 /
10.7 against `cpu4-7` at 10.5 / 10.5 / 10.6, so adding the *faster* prime core costs three
percent. Either bandwidth is already saturated at three, or cpu7 is where Android puts its own
foreground work and we are sharing it. Next.

---

## 2026-09-02 — the library picks its cores, because counting them was the wrong question

`nt_qmv_host_threads` asked `sched_getaffinity` how many CPUs it was allowed and used all of
them. On a phone that is the wrong question. This SoC runs four cores at 1.95 GHz, three at
2.6 and one at 2.91; the matvec splits into equal chunks, decode is already at the memory
ceiling, and a chunk that lands on a small core holds up the whole operation. Which chunk that
is changes from run to run, which is what made a benchmark disagree with itself between days —
the earlier figures were taken under `taskset -c 4-7` and the later ones were not, and nothing
had regressed at all.

Measured by core set, Gemma 4 E2B decode: `cpu7` alone **6.0** t/s, `cpu6-7` 5.2, `cpu5-7`
8.3, `cpu4-7` **10.2**, all eight 7.9, the four small ones 3.4. A single small core added to
the big four costs a fifth of the throughput. More cores are not more arithmetic when the
weights arrive at 91 percent of what the memory can deliver.

The rule that survives measurement is **drop the slowest class**, not keep the fastest. The
first version of this patch kept the fastest, which on three classes leaves the one prime core,
and it benchmarked at 6.0 against the 8.0 it was meant to improve. Dropping only the slowest
leaves `cpu4-7`, which is the measured optimum, and needs no threshold constant to say so.

Engaged only when nobody else has decided: an explicit `NT_QMV_THREADS`, an affinity mask
already narrower than the machine (`taskset`, a cgroup, a container), a uniform machine, no
cpufreq, or `NT_QMV_BIG_ONLY=0` all leave the choice alone. Fewer than two surviving cores is
treated as an unfamiliar topology rather than an opportunity. Worker threads and the thread
that drives them are held there with `pthread_setaffinity_np` — the dispatcher drains a chunk
alongside the pool, and a straggler is a straggler wherever it sits.

Cold, three runs each, interleaved. Gemma decode **8.7 / 8.8 / 8.6 to 10.5 / 10.5 / 10.5**,
prefill 9.4 / 9.6 / 10.1 to 13.4 / 20.9 / 20.4. Qwen 2.5 0.5B decode **33.0 / 33.1 / 34.0 to
55.8 / 55.0 / 57.0**. Against the reference at `-t 4` on the same two files: 11.31 and 59.91,
so decode is at 93 percent of it on both, where it had been 76 and 55. Prefill is not compared
here — ours is an 11-token prompt and theirs is a 32-token batch, which are different
quantities until they are measured the same way.

`tests/test_affinity.c` holds it, in three processes because the decision is cached on first
use: the default, `NT_QMV_BIG_ONLY=0`, and a mask the test narrows itself before the first
call. It derives the expected core set from sysfs rather than asking the library, since a test
that calls the function it is checking agrees with itself whatever that function does. Both
ways of breaking it were tried: restoring the keep-the-fastest rule fails both assertions
(planned 1 against 4), and removing the pinning fails exactly the one written for it.

---

## 2026-09-01 — the packed matvec was keeping its scratch

Review on the three merges of the day raised eight points. Six were fair and are fixed below.
Reading the code to answer one of them turned up something nobody had flagged: `nt_qmatvec_i8`
takes three buffers per call — the quantized activation, its scales, and the per-block sums —
and frees two of them on every exit path. `asum` is freed on the allocation-failure path and
nowhere else: not on the unsupported-kernel return, not on the single-threaded shortcut, not
on the pool return, not at the end. That is the hottest function in the library, and it leaked
`k/32 × 4` bytes every time it ran. Watched on a 0.5B model, resident memory climbed
380228 → 387180 → 394976 kB across ten seconds of decode; with the frees in place the same
window gives 380560 → 384068 → 387412, and what is left is the KV cache becoming resident as
the context fills — 24 layers × 2 KV heads × 64 × 2 × 4 bytes is 24 kB per token of context,
which is the slope that remains.

`tests/test_qmatvec_leak.c` is the gate, and it is `mallinfo2` rather than RSS: RSS moves for
reasons that have nothing to do with the caller, `uordblks` is exactly the sum of live
allocations. Two thousand calls now retain **0 bytes**; with the frees removed again the same
test reports **416000**, which is 208 per call against the 192 the arithmetic predicts plus
the allocator's header. Where `mallinfo2` is absent the test says so and skips, because a gate
that cannot measure must not claim to.

The same review was right that `nt_qmatvec_i8` validated dtype and shape but never the
pointers, so a caller whose weight failed to load reached the kernel and died there instead of
receiving the `-1` it was testing for — `harness/arch_gemma4.c` tests for exactly that. Guard
added; removing it again turns the new test into a segfault rather than a failed assertion,
which is its own kind of proof.

Also from the review, all confirmed before changing anything: the Python ctypes binding had
drifted from `gguf_file` by two additions, `kv_end` from the quantizer work and `map_base` /
`map_len` from the mapping, and a `Structure` with a gap does not fail loudly — every field
past the gap reads its neighbour. `tests/gguf_layout.c` puts `data` at 443432 and `n_layers`
at 443472 on this platform, and only the corrected field list reproduces both. (The Python
gate itself was not executed here; this node does not run Python. It needs a run where it is
allowed.) `tools/gguf_quantize.c` ignored unknown flags and accepted `--only` with no value,
which made a typo look like a successful conversion — both are errors now; and `--requantize`
read as "any dtype that is not float", which let types `gguf_dequant_row` has no reader for
past the shape test, so it names the five it can decode. Wording in the previous entry was
loose in three places and now says: populating is the default *where the platform has*
`MAP_POPULATE`, `USE_METAL` compiles the mapping out rather than failing to build, and the
two load timings come from two different runs rather than being one disputed number.

---

## 2026-09-01 — the model is mapped, not read

`gguf_open` allocated the whole tensor block and read the file into it. The file passes through
the page cache on its way into that buffer, so a 2.6 GB model occupies 5.2 GB at the moment of
load, and two processes running the same model repeat every byte of it. A mapping *is* the page
cache: neither cost exists.

The first version of this entry, and of the commit that carried it, named a different reason —
that the copy is anonymous memory and therefore swapped and decompressed under pressure — and
tied the day-to-day variance to it. **That was checked afterwards and is wrong.** Under 3 GiB
of deliberate pressure, with 2.3 GB genuinely moved into swap system-wide, the inference
process reported no swapped pages of its own on either path: weights touched every token stay
hot, so the kernel takes something colder. The correction stands in the record rather than
being quietly dropped, because the number that motivated the work is still unexplained (below).

The tensor block is now a read-only `MAP_PRIVATE` view. The data section is 32-byte aligned
and a mapping must start on a page, so it maps from the page below and hands out the offset
view; `data_size` on this path is the exact byte count rather than the page-rounded one, which
makes the bounds checks in `gguf_dequant_row` stricter, not looser. `map_base` and `map_len`
carry what `munmap` needs. Any refusal from the kernel falls back to the read path, which is
kept whole.

Populating is the default where the platform has `MAP_POPULATE`; where it does not, the
mapping is lazy and the paragraph below describes what that costs. Which to prefer took a
measurement to settle. Faulted lazily the model
arrives one page at a time inside the first forward pass, which is prefill: 7.5 t/s against
12.3 on an 11-token prompt. `MADV_WILLNEED` did not move it — 7.4 / 7.5 / 8.2 with the call
against 7.0 / 7.1 / 8.3 without — so the call is not in the tree. `MAP_POPULATE` pays the same
cost at load as one sequential stream and removes it from prefill entirely, 12.5 / 12.3, while
still reaching first output faster than reading did because nothing is copied: **1.90 s
against 4.13** in one run and 2.09 against 3.62 in another. The cost is fixed rather than per token, which is why all three variants are
indistinguishable on a 577-token prompt — 10.0, 10.0, 10.1 — and why the short prompt is the
only place the choice shows. `NT_GGUF_MMAP=lazy` skips populating for a model larger than RAM:
peak RSS **1 557 448 kB against 2 851 072**, at the price named above.

Decode moved nowhere, which is the expected result and worth stating: 8.6 to 8.9 t/s across
all eight runs of a cold-start A/B, mapped and read alike. Prefill with the file already in
cache favours the mapping, 12.5 / 12.9 against 12.2 / 8.5, because mapping is free there and
`fread` still copies 2.6 GB.

**The open number.** Decode on this Gemma file was 10.2 t/s on 2026-08-31 and 8.6–9.0 on
2026-09-01, and nothing found so far accounts for it. Eliminated, each by measurement rather
than by argument: a code regression (the same revision built clean from `53eef56` gives
8.9 / 8.8 / 9.0 against the branch's 8.8 / 9.1 / 8.9); generation length (`-n` 8, 16, 24, 32 →
9.0, 8.7, 8.7, 9.0); the prompt (six of them, 7.9 to 8.3 warm); temperature (a 33 °C start
gives the same 8.6–9.0); memory pressure (2 GiB and 3 GiB change nothing); the weak
`openblas_set_num_threads` hook (no effect — BLAS left the token loop when the per-layer
projection was quantized); transparent huge pages (`[never]` in this kernel, so never a factor
on either day). The reference reproduces itself across the same two days, 10.92 and 10.83.
Either something in the environment is still unidentified, or the earlier figure was measured
wrong. It is recorded as open rather than explained.

Metal keeps the read path unchanged. `nt_metal_register_base` wraps `data` as a NoCopy
MTLBuffer and needs a page-aligned pointer with a page-rounded length, which an offset view
into a file does not provide, so `USE_METAL` compiles the mapping out — `gguf.c` itself builds
as it always did, with `NOTORCH_GGUF_MMAP` set to 0.
`NT_GGUF_MMAP=0` forces the read path anywhere else.

The gate was checked by breaking it: shifting the mapped view four bytes makes the same model
answer `!!!!!!!!` where it answered ` Paris.`, and parity catches it. Suites 49, 73, 34 and 3
pass, parity is identical on three prompts, tokenizer on 16.

---

## 2026-09-01 — the quantizer learns to take quantized input, and Gemma's head halves

Gemma 4's output projection is its embedding table, so the whole of `token_embd.weight` is
read once per decoded token. `llama-quantize` deliberately keeps that tensor at a higher
precision than the rest — in the file on this node everything is q4_0 and the head is q8_0,
408 MiB against the 876 MiB the FFN reads. Dropping it to q4_0 was arithmetic worth testing
and the tool could not do it: it accepted f32 and f16 sources only, and Gemma's float original
is a 9.3 GB bf16 checkpoint that does not fit in this phone's 8 GB, since `gguf_open` reads
the data section into memory whole.

Two flags on `tools/gguf_quantize.c`. `--requantize` accepts an already-quantized source,
which loses what the first quantization lost and then some, and is the only path left when the
floats are gone. `--only SUBSTR` converts just the tensors whose name contains the substring
and copies every other one byte for byte, so a single tensor can be priced on its own. Also
bf16 (type 30) in the sizer and the type namer — without it the tool aborted on
`per_layer_model_proj.weight`, the file's one bf16 tensor, which is copied through untouched
rather than converted.

    ./gguf_quantize gemma-4-E2B-it-Q4_0.gguf out.gguf q4_0 --requantize --only token_embd

Head 408 → 216 MiB, file 2710 → 2518 MiB. Decode on the harness, three runs each, interleaved,
from a cold phone: **8.8 / 8.5 / 8.6 t/s against 9.5 / 9.2 / 9.0, plus 7.0 percent**, prefill
unchanged at 12.0 against 12.1. The prediction was 13 percent and it did not arrive: a q4_0
matvec spends more on unpacking than a q8_0 one, so the head went 25.4 ms to about 16, not to
12.7. Quality, `llama-perplexity` over 16 chunks of 512 on the same corpus: 64.8869 ± 4.234
against 65.2808 ± 4.251 — six tenths of a percent, inside the interval. `llama.cpp` on the same
two files moves the same way on decode, 10.83 ± 0.38 to 11.48 ± 0.02, and pays 5.5 percent of
prefill for it, 16.61 to 15.70; we pay nothing there.

Two review findings from the Gemma bring-up, both real, both in `harness/arch_gemma4.c`. The
per-layer projection ignored the return of `nt_qmatvec_i8`, so a failure would have fed the
residual whatever was in the scratch buffer; it now zeroes the section and says so once.
And the loader published `ple_proj_q` before checking that its rows and columns were set,
leaving a non-NULL pointer describing a zero-sized matrix on the allocation-failure path;
the pointer is now published only after a probe matvec returns 0.

One measurement note worth more than the patch. Decode on this file does not reproduce across
days: 10.2 t/s on 2026-08-31, 8.9 today, from the same commit — built from `53eef56` in a
clean tree and A/B'd against the branch, 8.9 / 8.8 / 9.0 against 8.8 / 9.1 / 8.9, no
difference. `llama.cpp` reproduces its own number (10.92 then, 10.83 now). The asymmetry is
`gguf.c:179` — `posix_memalign` plus `fread` of the whole data section into anonymous memory,
which under memory pressure goes to swap and comes back decompressed, and during load holds
the file twice: once in the page cache, once in our copy. With `Cached` at 1.9 GB against a
2.64 GB model and 2.55 GB already swapped, part of every token streams. The reference mmaps.
So should we — separately, with the Metal NoCopy alignment guarantee kept intact.

---

## 2026-08-31 — Gemma 4 gets faster, and neither reason was in the kernels

The profile refused the obvious guess. Attention was 0.9 percent of a decode, not the
bottleneck it looked like from the code; the FFN matmuls were 48.9, the head 18.6, and the
per-layer embedding block 10.0 with its projection another 5.7.

**Two thread pools on four cores** (`46fd424`). The per-layer matvecs took 237 us inside the
model where the same shape measures 41 us on its own. Not cold weights — pointing every layer
at one matrix changed nothing. Not an f32 fallback — every weight reported the packed path.
OpenBLAS was the answer: it starts a pool of its own, woken by the single sgemm this family
runs per token for its f32 projection, and its workers spin exactly like notorch's do. Four
of theirs and four of ours, taking turns evicting each other. One thread for BLAS, set at
startup through a weak symbol: decode 9.5 / 8.6 / 9.2 t/s against 7.5 / 6.7 / 6.5, thirty
percent, with prefill unchanged and Qwen — which touches BLAS nowhere — the same within noise.

**One weight read in floats** (`c7fa6a6`). `per_layer_model_proj` is the file's only bf16
tensor and was expanded to f32 at load: 55 MB read in full per token against 15 MB for the
rest of that path. Quantized to Q8_0 at load with this tree's own quantizer, row by row, and
read afterwards by the same integer matvec as everything else. The section holding it goes
227 / 160 / 215 ms to 24 / 20 / 15 over sixteen tokens, and the last BLAS call leaves the
token loop. Q8_0 is not bf16 and the commit says so: scale per 32 values, normalized right
after, and every other matrix in this file is Q4_0.

Where Gemma 4 stands on four big cores: decode 10.2 / 10.1 / 8.7 t/s against 7.0 this morning,
prefill 23.5 / 19.9 / 22.3 against 14.9. llama.cpp on the same file does 10.92 and 17.84 —
decode within seven percent, prefill past it.

The profile is flat in the way that means finished: 51.6 percent FFN and 26.5 percent head,
both at the memory ceiling — 876 MB of FFN weights per token in 49.6 ms is 16.4 GiB/s of the
17.98 this phone streams, the head 428 MB in 25.4 ms is 15.7. The next lever is fewer bytes,
not faster code, and that is a decision about the file rather than the loop.

---

## 2026-08-31 — K-quants, and the harness re-measured against the example it came from

**The harness carries the arithmetic and the speed** — the check the phone owed it after the
forward moved out of `examples/infer_llama.c`. Parity on Qwen2.5-0.5B Q5_0, three prompts at
temp 0: identical output, `NOTORCH_PARITY_OK`. Speed on the same 121-token prompt, three
interleaved repeats each: harness prefill 92.8 / 95.6 / 94.8 t/s against the example's
96.8 / 95.9 / 96.8, decode 41.6 / 41.8 / 40.5 against 39.2 / 40.4 / 40.3. Within noise both
ways.

One difference that is not noise and is in the harness's favour: the example clamps its
context to 256 tokens and silently truncates a longer prompt — a 241-token prompt arrives as
207. The harness takes `NT_CTX` and encoded all 241. Anyone comparing prefill numbers between
the two on long prompts was comparing different amounts of work.

**Q4_K and Q6_K now quantize** (`09803e1`). The block formats take an absmax; a K-quant
searches — Q6_K walks eighteen candidate scales per 16-value sub-block and keeps the lowest
weighted error, Q4_K solves a weighted least squares for scale and minimum across twenty-one
candidates — and then quantizes those scales to six bits against a super-block scale. Ported
from ggml's reference (MIT) rather than reinvented. `gguf_quantize` mirrors llama-quantize's
fallback for rows 256 does not divide, observed rather than assumed: `--pure Q4_K` writes 24
tensors of this model as q4_K and 146 as q5_0, `--pure Q6_K` writes 24 as q6_K and 146 as
q8_0. File sizes match to the byte: 426350432 and 650379104.

**Where byte-identity stops, and why that belongs to the algorithm rather than to us.** A
K-quant search runs on multiply-adds. Whether the compiler fuses them decides which candidate
wins a near-tie, so two correct builds disagree by one level in one sub-block. Against ggml's
reference *source* compiled with contraction off, our output is identical — 64 real rows,
19 super-blocks each, both formats, byte for byte. Against the shipped llama-quantize
*binary*, 24 tensors of 291 differ, and nothing in our code can fix that. The block formats
have no such expression in their critical path, which is why they still match a binary
exactly, and they still do.

The test therefore gained the gate that survives a compiler: for K-quant tensors that differ,
dequantize both and compare reconstruction error against the original f16 weights — ours must
be no worse. Q4_K mean rms 8.503983e-04 against 8.503976e-04, Q6_K 2.169588e-04 against
2.169600e-04. Perplexity agrees: Q4_K 14.8192 ± 0.480 against 14.8334 ± 0.481, Q6_K
13.8092 ± 0.440 against 13.8219 ± 0.441, over 32 chunks of 512 from wikitext-2.

The ladder on this phone now reads, decode of 64 tokens on four big cores: Q8_0 33.0,
Q6_K 32.0, Q5_0 45.6, Q4_K 45.8, Q4_0 57.0 t/s.

---

## 2026-08-24 — the tokenizer speaks SentencePiece

`examples/bpe.c` implemented byte-level BPE and nothing else, and every
LLaMA-family GGUF in this tree carries SentencePiece. The two schemes share a
file format and share nothing else: one has a merge list and merges by rank,
the other has a score per token, writes space as U+2581, and falls back to
`<0xHH>` tokens for anything its vocabulary does not cover. Run the first over
the second and a space encodes to `Ġ`, which is not in the vocabulary, and the
old code dropped it without a word.

Which scheme a file carries is now decided by what it hands over — a merge
list, or scores without one — and not by the name in `tokenizer.ggml.model`.
That is deliberate: the name is a label, the arrays are what make an algorithm
possible.

The SentencePiece path prepends the dummy space these vocabularies were built
over, splits into UTF-8 characters, and merges the highest-scoring adjacent
pair until no adjacent pair is a token. Pair scores live beside the symbols and
only the two around a merge are recomputed, so the vocabulary is consulted O(n)
times for a whole string instead of once per scan; finding the best pair is a
walk, which at the length of a chat line is cheaper than a heap. Anything the
vocabulary does not carry goes out as bytes, and anything that cannot even do
that now says so on stderr instead of vanishing.

On nano_arianna Q8_0: "The capital of France is Paris." was 26 tokens, five
short of its 31 bytes, one missing per space, every token a single character
from the tail of the vocabulary. It is now **7 tokens** and decodes back to
itself. What the model does with that is the whole point — the same prompt at
temp 0 used to continue `,anewfield,anewarchitecture.` and now continues `the
cathedral of the French language, the most important document in the world.`

The gate had existed and had never been aimed here. It now runs six strings
including a leading-and-trailing-space case and an emoji no vocabulary carries,
across both schemes, and it asserts one thing a round-trip alone cannot:
**merges have to be doing something.** Red hand proved why. Removing the U+2581
substitution left every round-trip green — the byte fallback rebuilds the text
from `<0x20>` — and only the token count gave it away, 15 against 7. Removing
the byte fallback turned the emoji case red as `'🔥 fire' -> '  fire'`, which is
the original bug's exact shape. A round-trip is not enough; a round-trip plus a
count is.

Byte-level vocabularies were correct before and are untouched: smallcoder-303M
at 49152 tokens and a Qwen3 at 151936 both pass all seven checks. `make test_bpe
MODEL=…`. Harness/example parity stays green, because the fix landed in the file
they share.

Open and named: the JS edition's `GgufBPE` in `js-edition/infer_gguf.mjs` splits
on spaces the same way and has the same hole for SentencePiece files.

---

## 2026-08-24 — a harness, and the tokenizer it caught

`harness/` is the simple way to run a model: `notorch model.gguf "prompt"` for
one shot, `notorch model.gguf` for a chat in the terminal. The forward, the KV
cache, the sampler and the scalar pieces moved out of `examples/infer_llama.c`
into `harness/runtime.c` and `harness/arch_llama.c`, with the arithmetic
untouched — `harness/test_parity.sh` is what says so, comparing the generated
continuation against the example at temp 0 and getting six identical answers
across two models and three prompts. Timing overlaps within run-to-run noise:
prefill 1352 / 1391 / 1394 t/s against the example's 1321 / 1470 / 1463, decode
428 / 495 / 597 against 479 / 492 / 592, nano_arianna Q8_0 on an A18 Pro.

The example stays where it is. It is what the phone numbers were measured with
and what models are tested through, and until the harness has been pointed at
the same pile of files, replacing the reference with the thing being tested
would leave nothing to test against. Two copies of one forward is the debt this
takes on knowingly; it closes when the harness has earned the reference's job.

Two decisions worth naming. **stdout is the model, stderr is everything else** —
banner, model shape, the prompt you typed, timings, profile — so a redirected
run is text and not a transcript of the tool. And **architectures are a table**:
`nt_arch` is names, load, free, forward, and llama registers with `names = NULL`
as the fallback, which is what the example already did with every architecture
it had never heard of. Adding a family should be adding a file and one line; if
it ever needs a branch inside `runtime.c`, the interface is lying and it is the
interface that gets fixed.

Red hand on both failure modes a move like this has: flipping the RoPE
convention turned all six parity checks red with fluent text that answers a
different question, and writing the KV one position early turned them red with
`,I.AIeiIH:` where the example says `,anewfield,anewarchitecture.`

**And then the harness caught something older than itself.** Its own reason to
exist is a person typing a sentence and reading one back, which is a harder
test of the tokenizer than any benchmark, and the text came back without
spaces. `examples/bpe.c` implements GPT-2 byte-level BPE. nano_arianna carries
`tokenizer.ggml.model = "llama"` — SentencePiece — where 22965 of 32000 tokens
begin with U+2581 and none begin with `Ġ`. Encode maps a space to `Ġ`, finds no
such token, and **drops it silently**: "The capital of France is Paris." is 31
bytes and comes back as 26 tokens, five short, one per space, every remaining
token a single character from the tail of the vocabulary rather than a merge.
Decode cannot map U+2581 back, because the table it reads is 512 entries wide
and that codepoint is 9601.

The gate for this already existed and had never been pointed here: `bpe.c`
built with `-DBPE_TEST` prints `BPE_FAIL (roundtrip=0 merges_applied=1)` on
this file, and the `merges_applied` is only true because five tokens went
missing. Byte-level vocabularies — Qwen2.5, SmolLM2 — are unaffected and always
were. This is not from the move; it is what the move made visible, and it is
the next thing to fix, before another architecture is added.

---

## 2026-08-24 — the thirteen tensors that were two fifths of the time

Q4_K and Q6_K now have wasm kernels, and the case for writing them was not the
tensor count. With only the row formats, nano_arianna Q4_K_M ran 3378 of its
3937 matvecs through wasm and handed back 559 — 7 Q4_K tensors and 6 Q6_K,
14.2 percent of the calls. Those thirteen are `ffn_down` and the output head.
Moving them across took prefill from 35.7 / 38.8 / 39.2 to 67.2 / 67.4 / 67.9
t/s and decode from 34.6 / 39.2 / 39.7 to 58.5 / 62.2 / 63.6, on an A18 Pro
with a 20-token prompt and 24 greedy tokens, each configuration in its own
process. One seventh of the calls held at least two fifths of the prefill, and
the same file measures 17.0 / 17.1 / 17.4 prefill on the exact f32 path it
started from.

Both kernels are ports of the JS int8 pair, which is what the gate holds them
to. Q4_K's affine minimum lifts out of the dot the way Q5_0's -16 does — a
value is `d*s6*q - dmin*m6`, so a sub-block is `d*s6*SUM(q*a) - dmin*m6*SUM(a)`
and the integer loop only ever sees raw nibbles in [0,15]. Sub-blocks 2p and
2p+1 share one 32-byte span, low nibbles feeding the even one and high the odd,
so the unpack is a mask or a shift and never a table. Q6_K reconstructs
`(ql | qh<<4) - 32`, which lands in [-32,31] and stays int8-safe, so the whole
reconstruction is vector work; its sub-scale covers 16 values against the
activation block's 32, which is why the integer accumulator is per weight
sub-block and `d*sc[j]*da[j/2]` is applied once at the end. The sixteen
sub-sums are drained ascending, the order the per-token kernel adds them in,
because a different order is a different float.

Agreement with the JS i8 kernels holds at 6.69e-7 worst across all 93 tensors
of the model at their own shapes, and the module is 9086 bytes with one import.

Red hand on each kernel separately, and each stayed in its own lane: selecting
the wrong nibble half in Q4_K reddened Q4_K at 3.51e+0 / 6.76e-1 / 5.36e-1 with
Q6_K untouched, and dropping Q6_K's -32 bias reddened Q6_K at 1.02e+0 / 2.13e+0
/ 1.39e+0 with Q4_K untouched. `test_wasm.mjs` now sweeps five formats over
three row counts, and its contract case changed meaning: Q4_K and Q6_K are no
longer refused for having no kernel, they are refused for a k that is not a
whole number of 256-value blocks.

Still scalar and still costing: Q5_0's high-bit expansion in the wasm kernel
builds its sixteen bytes in a loop before the vector load. That is a candidate,
not a claim — nothing here measured it.

---

## 2026-08-24 — the wasm kernel gets callers

The SIMD kernel landed with a green gate and nobody calling it. `git grep
WasmKernels` found three hits — the module, its test, the README — and
`infer_gguf.mjs` imported notorch.js and the worker pool and nothing else, so
every matvec in every run went through plain JS while 6 KB of `i16x8.extmul`
sat checked in, correct at nothing.

Wiring it is not a line of glue. A wasm kernel can only read the address space
it was handed, and an existing SharedArrayBuffer cannot be handed to it — so
either the weights are copied in per call, which costs more than the kernel
saves, or the model lives there from the start. The load was inverted:
`WasmKernels.fromModelFile` sizes an imported shared memory for the file and
reads the bytes straight into it, `loadGGUF` learned a `base` so a file can
start anywhere in a buffer, and from then on a packed tensor's `byteOffset` is
the pointer the kernel wants. `build.sh` gained `--import-memory
--shared-memory`; `qkernels.c` did not change a line. That the memory is shared
is not incidental — `WorkerPool.create` refuses anything that is not a
SharedArrayBuffer — so one buffer now serves the JS kernels, the wasm kernels
and the pool, and `toShared`'s second copy of the whole model goes with it.

Measured on nano_arianna 89M Q8_0, A18 Pro, 20-token prompt and 24 greedy
tokens, each configuration in its own process, three runs: prefill 29.8 / 31.0
/ 32.4 t/s exact against 208.0 / 212.5 / 219.9 through wasm; decode 22.8 / 23.1
/ 24.3 against 175.8 / 177.7 / 179.7.

That is a composite, and it was decomposed before it was claimed. `NT_I8=1`
runs the same integer arithmetic in plain JS: 26.6 / 26.8 / 27.3 prefill, 19.9
/ 20.1 / 20.5 decode — slower than the exact f32 path it replaces. The int8
algorithm is a 13 percent loss in JS, and the whole ~6.9x prefill and ~7.7x
decode is the instruction. One measurement against the exact path would have
credited the algorithm with the instruction's work.

Coverage reads better than the file names suggest. On the Q8_0 file wasm takes
all 93 packed tensors and refuses none; on the Q4_K_M build of the same model
it takes 80 of 93 — 73 Q5_0 and 7 Q8_0 — and hands back 7 Q4_K and 6 Q6_K. That
is the C side's finding from two days ago arriving in a different edition: a
file called Q4_K_M is mostly not Q4_K.

**This path is not bit-identical to the one beside it**, and the gate says so
rather than asserting a coincidence. The activation is quantized to int8 as
`nt_qmatvec_i8` does, and greedy decoding is a chain of argmaxes over numbers
that moved. Across all 93 tensors at the model's own shapes the worst row lands
1.08e-2 from the exact answer, the prompt's logits within 1.68e-2, and the
continuation of "The capital of France is" holds for eleven tokens and splits
at the twelfth. The first draft of the gate asserted token identity: it passed
at six tokens and failed at twelve. Token identity is a coincidence with a
shelf life, so it is printed and never gated on, and `nt.wasm` is opt-in for
the same reason.

`test_wasm_e2e.mjs` multiplies every packed tensor at the shape the model uses,
then runs a real forward with the kernels on and off. Red hand on both failure
modes this wiring actually has: a weight pointer shifted by one 34-byte block
turned 93 tensors red at 1.7e+5 and the forward at 3.7e+1; `useWasm` forced
false — the shape a buffer-identity miss takes — was caught only by the call
counter, "attached and never called", with every arithmetic check still green.
The second is the one worth having. A fast path that silently does not run
looks exactly like a fast path that is slow.

---

## 2026-08-24 — notorch quantizes, and the ladder it costs

The library could read every packed format it runs and produce none of them. `nt_quantize_row`
writes Q4_0, Q5_0 and Q8_0; `tools/gguf_quantize.c` rewrites a whole f16 or f32 GGUF into
them (`bab4ec4`). The metadata section is copied byte for byte — tokenizer, chat template,
architecture keys survive untouched — and only the tensor directory is rewritten, because
types and offsets are what quantization moves. Policy is `llama-quantize --pure`: 2-D tensors
whose row divides 32 convert, the rest copy through.

The arithmetic is llama.cpp's reference to the bit, which is the requirement rather than a
concession: a file only earns the name GGUF if everything else can read it. Qwen2.5-0.5B fp16
through both quantizers and compared tensor by tensor — 291 tensors identical byte for byte
at Q4_0, Q5_0 and Q8_0. Ours takes 3.4 s on the phone against llama-quantize's 3.0.

**The FMA trap, third appearance.** The reference computes `x*id`, rounds it to a float, then
adds `+8.5` and truncates. As one expression the compiler fuses multiply and add, the last bit
moves, and truncation flips for any value near an integer: 143 tensors of 291 differed by one
level in one nibble. Diagnosed the same way as before — rebuild with `-ffp-contract=off`, watch
it agree — and fixed by storing the scaled product through a `volatile`, a store and a load per
weight in code that runs once per model.

**What the ladder costs**, same weights, four big cores, decode of 64 tokens, perplexity over
32 chunks of 512 from wikitext-2:

| format | tensor data | decode | PPL | vs fp16 |
|---|---:|---:|---:|---:|
| fp16 | 1207.8 MiB | — | 13.7214 ± 0.436 | — |
| Q8_0 | 638.7 MiB | 33.0 t/s | 13.8076 ± 0.440 | +0.6% |
| Q5_0 | 413.4 MiB | 45.6 t/s | 14.6143 ± 0.474 | +6.5% |
| Q4_0 | 338.3 MiB | 57.0 t/s | 16.0112 ± 0.527 | +16.7% |

Decode tracks bytes and nothing else, which is what a memory-bound engine looks like from
outside. Q5_0 buys 38 percent of speed over Q8_0 for six percent of perplexity; Q4_0 buys a
further 25 for ten more. The 57.0 t/s is the fastest this phone has decoded anything, and it
is llama.cpp's own file format made by our own tool.

K-quants are not here. Q4_K and Q6_K quantize with a per-super-block search over scale and
minimum rather than a single absmax, and writing that to the bit is a separate piece of work
from writing the block formats; the kernels have read them since June, and the quantizer will
say so plainly when it can produce them.

---

## 2026-08-23 — decode: a mutex per row chunk, and a half-float decoded in software

Prefill had been the whole story for three days and decode had not moved: 22.9 t/s on an
Exynos 1580 against llama.cpp's 45.6 for the same Qwen2.5-0.5B Q4_K_M. Decode is 168
matvecs per token on a 24-layer model, so it is the shape where every per-call cost is paid
168 times, and the profile said 94 percent of it was inside the matvecs.

**The fan-out cost more than the work it split** (`8646fdd`). Measured at the shapes decode
asks for: 896x896 took 197.9 us on one core and 197.8 on four — a speedup of 1.00 — and
128x896 went from 35.4 us to 83.4, twice as slow threaded as not. Every chunk claim took the
pool mutex, so four workers serialised sixty-four times per dispatch; the claim is now one
fetch_add and the job is read without a lock, published before the generation bump that lets
anyone see it. Workers were woken through a condvar, a futex wake and a scheduler round-trip
each, seventy-three times per token; they now spin on the generation counter first, with the
condvar underneath so an idle phone still sleeps (`NT_QMV_SPIN` sets the budget). The pool
also sized itself to the core count while the dispatching thread drains alongside it, which
put five threads on four cores — one fewer now. After: 896x896 at 3.59x, per-call overhead
148 us -> 5.3 us.

**Which inverted the threading floor.** It existed because dispatches were expensive. Swept
on decode: 27.3 t/s at the old 4M, 33.5 at 512K, 35.0 at 64K, flat below. The default is 64K.

**The half float** (`9d351bf`). Every packed kernel converts one f16 scale per block, so
`nt_f16_to_f32` sits in the innermost loop of every matvec in the library — about eleven
million calls per decoded token. It was a branch, a shift chain and a while loop for
subnormals; aarch64 has done it in one FCVT since armv8. 8.4 percent of decode for two
lines, on every dtype at once.

Also in that commit: the activation block sums move out of the kernels, where the chunked
dispatch had them rebuilt once per row chunk, to the quantization that produces the bytes
they sum. It measures neutral — the sums are two SDOTs against an activation already in L1 —
and stays because it removes the k <= 65536 ceiling the stack-held version imposed.

**What the experiments said no to**, because a log of only the things that worked teaches
the wrong lesson: software prefetch of the weight stream, swept 4 / 8 / 16 / 32 blocks
ahead, changed nothing — the hardware prefetcher already had it. Pinning the activation
address so every load hit L1 bought 1.7 percent, so activation traffic is not the
constraint and pairing rows to share it would not pay. Removing the float tail entirely
measured slower than keeping it. Removing the Q5_0 high-bit expansion entirely: no change.

Decode of Qwen2.5-0.5B Q4_K_M, 96 tokens, four big cores: **38.9 / 38.8 / 39.1 t/s against
22.9 at the start of the day** — 68 percent, and 85 percent of llama.cpp where it was 50.
In bandwidth: 14.2 GiB/s of the 17.98 this phone can stream, against 12.9 before. Pinning
the weights in L1 now buys 23 percent where it bought 8, which is the same statement from
the other side: the kernels stopped being the constraint and the memory bus started.
Prefill is unchanged at 82.6 t/s, and the greedy continuation is unchanged.

---

## 2026-08-23 — SMMLA: the instruction nothing else on this phone uses

The batched kernels were bound by feeding, not by arithmetic. Doubling the SDOTs at constant
loads measured free on an Exynos 1580 — 7.7 ms against 7.9 for the same shape — which says
the four 16-byte activation loads per 64 multiply-accumulates were the constraint. SMMLA
multiplies two 2x8 int8 matrices in a single instruction: two weight rows in one operand,
two activations in the other, four dot products of eight retired at once. Each activation
half is then read once and serves two rows, and the bytes per MAC halve (`4ecf6f6`).

All five dtypes take it, with the odd row and the odd activation handed back to the SDOT
path. Isolated at m=2048 k=4096 n=32, measured against the SDOT batched kernel in the same
thermal window: Q4_0 5.4 ms against 9.1, 1.66x. End to end on four big cores, 241-token
prompt: Qwen2.5-1.5B Q4_0 prefill 33.0 / 33.2 t/s against 27.8 / 25.8 / 25.5; Qwen2.5-0.5B
Q4_K_M 81.9 / 81.9 / 81.9 against 72.1 / 72.4 / 71.9. llama.cpp on those two files does 26.5
and 88.6.

**A bit-identity trap worth naming.** Q4_K and Q6_K compute a product chain and an
accumulate that the compiler is free to contract into fused instructions, and it chose
differently in the SDOT kernel and the SMMLA one — same arithmetic, last bit apart, 2358 of
4096 outputs flagged. Neither result is wrong and no tolerance would have caught it as a
problem; the test compares bits, and the fix is to stop leaving the choice to the compiler.
`nt_q4k_acc` and `nt_q6k_acc` name both fused operations explicitly, so every kernel rounds
where those lines say it rounds. `tests/test_qmatmul.c` is now 34 shapes across five dtypes,
including odd row counts, all identical to the per-token path.

Where this leaves the phone, on a 241-token prompt: prefill on the 0.5B went 20.85 → 26.2 →
48.5 → 59.3 → 69.4 → 81.9 t/s across the last three days, against llama.cpp's 88.6 on the
same weights, and on the 1.5B Q4_0 it is 33.2 against 26.5 — past it. Decode is untouched at
21-22 t/s against 45.6 and is the next thing worth a plan, not a patch: it is one activation
against the whole model, which is the shape SMMLA cannot help.

---

## 2026-08-22 — a section profiler, and the formats the file was actually made of

`NT_PROFILE=1` on `infer_llama` (`e32a6f1`) accumulates wall time around ten sections of
the forward — embedding, norms, qkv, rope and cache writes, attention, projections, FFN
matmuls, SiLU, residuals, head — and prints prefill and decode separately. Unset, each
call is a predicted branch on a static int.

It was asked because batching had removed the weight traffic and left a guess in its
place, and it answered against the guess. Qwen2.5-0.5B Q4_K_M, 241-token prompt, four big
cores of an Exynos 1580: of 8446 ms, the FFN matmuls take 5719, qkv 1008, the attention
projection 781, attention itself 709. Norms, rope, SiLU, residuals and the head together
are 229 ms — 2.7 percent. Nothing around the kernels is worth touching.

What was worth touching is which kernels run at all (`292be7a`). A file called Q4_K_M is
mostly not Q4_K: this model's hidden size is 896, no K-quant block divides it, and
`llama_model_loader` reports 133 tensors q5_0, 13 q8_0, 12 q4_K, 12 q6_K. The batched path
covered 12 of 170 tensors, which is why the Q4_K work measured 8 percent end to end while
its isolated kernel measured 3.3x.

Q5_0 and Q8_0 now have batched kernels. Q5_0 gains most — its unpack is two table loads,
an AND, a shift and two ORs before a single dot, now paid once per tile rather than once
per token — and its -16 bias lifts out as `16*SUM(qa)`, the same lift Q4_K's affine
minimum takes, so both read the per-block activation sum the call already builds.

Isolated at m=2048 k=4096 n=32: Q5_0 7.2 ms batched against 34.7 per token (4.79x), Q8_0
6.8 against 21.6 (3.18x). End to end, same model and prompt, three interleaved repeats:
prefill 52.0 / 47.2 / 46.4 t/s against 27.1 / 25.4 / 24.6 — 1.9x, and 55 percent of
llama.cpp's 88.6 on the same file where it was 30. `tests/test_qmatmul.c` covers 21 shapes
across four dtypes, all bit-identical to the per-token path, including 4864x896 where k is
not a multiple of 256.

Q6_K followed (`da1802d`), the last format still walking the prompt one token at a time and
the holder of half the down projections in this file. Its sixteen integer sub-block sums are
kept per activation and drained afterwards in ascending order — the order the per-token
kernel adds them in — because folding each into the accumulator as it appears would be the
same arithmetic in a different order, and a different order is a different float. Isolated:
11.1 ms batched against 35.2 per token, 3.16x. End to end: prefill 61.7 / 58.7 / 57.4 t/s
against 51.9 / 50.7 / 48.9.

With the matmuls no longer dominating, attention surfaced as the second line of the profile
— 725 ms of 3861 — still scalar over head_dim. Four lanes with a scalar tail (`1ceb044`):
prefill 70.3 / 69.6 / 68.4 t/s against 62.7 / 59.8 / 59.3, the section down to 218 ms.
Decode is unchanged within noise; its KV is short and attention was never its cost.

**That last one is not bit-identical and must not be read as if it were.** Four partial sums
are a different summation order from one running sum, and greedy generation is a chain of
argmaxes over numbers that moved: the 24-token continuation of "The capital of France is"
now ends "It is also the capital of the" where it read "It is located in the south of".
The matmul kernels stay bit-exact and their test still asserts equality — this is attention
alone.

The line as a whole, on this file: prefill 20.85 t/s before any of it, 69.4 after, against
llama.cpp's 88.6 on the same weights. The profile now reads 3331 ms as 2438 ms of FFN
matmul, 278 qkv, 218 attention, 164 projection, 136 SiLU. Measured on the phone, one node,
four cores; other hardware will read differently.

---

## 2026-08-22 — the instruction JS does not have

Everything the JS edition could reach had been reached: unrolling bought 1.4x,
workers bought 2.7x, int8 bought nothing and batching bought nothing, and the
measurement that explained all of it was 0.556 ns per element on 306 KB against
0.569 on 19 MB — compute-bound, with no memory win left to take. What remained
was the operation count itself, and one instruction JS cannot express: sixteen
products at once.

`js-edition/wasm/qkernels.c` is that kernel, freestanding wasm32 with
`-msimd128`: 6 KB, no libc, no imports, nothing but pointers into the one linear
memory the host owns. `i16x8.extmul` over an `i8x16` pair, folded by
`i32x4.extadd_pairwise`. Q4_0, Q5_0 and Q8_0; anything else returns -1 and the
caller falls back to notorch.js, correct and only as slow as before. The
activation quantizer is the C one down to lrintf's round-half-to-even.

A18 Pro, each path in its own process, warmed to steady state:

| shape | dtype | plain JS | wasm SIMD | |
|---|---|---|---|---|
| 576×576 | Q5_0 | 0.333 ms | 0.101 ms | 3.3x |
| 32000×576 | Q8_0 | 16.34 ms | 1.34 ms | 12.2x |

The JS baseline moves with V8 warmth and the number deserves the caveat: the
same kernel in a script that had already run it hundreds of times on other
shapes measured 11.95 ms rather than 16.34, which puts the head at 8.9x instead
of 12.2x. Both are real. The honest claim is an order of magnitude on the head
and about 3x on small matrices.

Getting an honest number took three tries, each wrong in its own way, and all
three are worth naming because they are the same mistake in different clothes —
measuring the harness instead of the code. First the two paths were timed
through a shared closure, which gave the JS side a polymorphic call the wasm
side did not pay: 50% handed to wasm for free. Then they were timed in one
process, where whichever ran second inherited a cold cache. Then in separate
processes but with different warm-up histories, which is the 11.95-against-16.34
above.

Correctness took one correction too. The gate first held wasm to 2e-2 against
the exact path at every m, and m=1 Q4_0 failed at 5.76e-2 — but notorch.js's own
int8 kernel misses by exactly the same 5.759e-2 on that row. The tolerance is a
statistic over many rows (C measures it at m=512); at m=1 it is one number
divided by one number, and int8 quantization alone lands there. Agreement with
the JS int8 path, which holds at ~1e-7 for every m, is the check that actually
tests the port.

Red hand: Q4_0 zero-point off by one, an arithmetic shift where the nibble
needs a logical one, Q5_0 without its -16 lift — all caught. Ties-to-even was
not, until the same built-half input the JS gate uses was added here too; then
16 of 32 activations round the wrong way.

---

## 2026-08-22 — notorch answers to `from notorch import`

`make shared` builds libnotorch.so (dylib on macOS), and `python/notorch.py` is
a ctypes layer over it: 246 lines of type declarations and no arithmetic. No
numpy, no build step on the Python side, no dependencies — ctypes is standard
library. Weights stay packed: `tensor.packed` is a pointer into the file's own
bytes and the kernels read them in place, so a Q4_K tensor costs roughly half a
byte per weight in Python exactly as it does in C.

The failure mode a binding like this has is not a crash. A ctypes Structure
whose offsets have drifted from the header reads its neighbouring fields and
reports them as data, and nothing about that looks wrong. So
`tests/gguf_layout.c` prints what the compiler actually laid out, and
`make test_python MODEL=…` compares every offset against it before touching a
model. Red hand, all three caught: a field dropped from gguf_file (sizeof 443544
against 443552), a name array one size short (tensor_info 184 against 192),
GGUF_MAX_TENSORS off by one (443360 against 443552).

Then it checks a real file: nano_arianna Q4_K_M reads back as
`llama L=13 E=576 V=32000 tensors=120`, `gguf_dequant_row` equals its slice of
`gguf_dequant`, and `nt_qmatvec` matches dequant-then-matvec at rel 8.6e-07.

The README says so on the second screen rather than the last, because someone
who wants to read a GGUF and multiply by it should not have to scroll to find
out they can.

## 2026-08-22 — a worker pool for js-edition, and a batched matmul that measured its way back out

Two experiments, one kept.

**Kept: `notorch-workers.mjs`**, an optional resident pool that splits a matvec's
rows across threads. Rows are independent and write disjoint slots, so output is
bit-identical to `qmatvec` and the gate asserts equality. Rows are claimed from a
shared cursor, not divided up front: on 2 performance and 4 efficiency cores an
even split measured 1.72x where the cursor measured 1.94x. `qmatvecRows` is now
exported for it, and `seqLinear` uses a pool when one is attached to the engine.

A18 Pro, 6 workers, against a clean single-threaded baseline measured in its own
process — the in-process baseline runs ~10% slow once a pool has been alive
beside it, which would have inflated these:

| shape | dtype | single | pool | |
|---|---|---|---|---|
| 576×576 | Q5_0 | 0.21 ms | 0.10 ms | 2.10x |
| 576×1536 | Q4_K | 0.45 ms | 0.21 ms | 2.14x |
| 32000×576 | Q8_0 | 10.77 ms | 4.01 ms | 2.69x |

End to end, 24 greedy tokens: 2.04 s to 1.09 s, output identical.

**Dropped: the batched matmul.** Porting C's `nt_qmatmul_i8` shape to JS —
unpack a weight row once, dot it against a tile of activations — measured
1.15x at n=32 on Q8_0, 1.08x on Q4_K, and *below one* at n=2 and n=8. In C the
same shape is worth 3.19x, because there the win is memory traffic. In JS there
is no such win to take, which a direct measurement makes plain: the same kernel
costs 0.556 ns per element on a 306 KB working set and 0.569 ns on a 19 MB one.
JS inference is compute-bound end to end; cache residency changes nothing.

That single number explains the whole trajectory of this work. int8 does not help
(the win needs an instruction JS does not have). Batching does not help (it saves
bandwidth nobody was short of). Unrolling helped, 1.4x, because it removes
operations and dependencies. Workers help, because they add executors. Only those
two levers exist here.

Three notes on gates, all learned the hard way in this step:

- The pool's first version passed buffers by `postMessage` and reported every
  round complete having computed nothing: the caller blocks on `Atomics.wait`, so
  the workers' event loops never processed the message. Everything shared is now
  bound at construction.
- A `setTimeout` deadlock guard in the test was useless for the same reason — a
  wedged pool stops the event loop the timer lives in. The pool times out its own
  wait instead and throws, and the test lets that through.
- Two of three red-hand defects did not fail the gate, and both times the defect
  was the problem, not the test. A worker ignoring its chunk end recomputes rows
  with identical values; a caller waiting on the wrong slot degrades parking into
  a spin. Neither changes an answer. The one that does — dropping a row from each
  chunk — was caught at 1/501 and 16/501.

## 2026-08-21 — the phone front: batched prefill, honest core counts, and a segfault that only glibc could see

Five commits from Defender (Galaxy A56, Exynos 1580, Termux and a glibc chroot),
recorded here because the log had not caught up with them. Everything below is
their measurement, on their hardware.

**Batched prefill** (`1eb756c`, `e83809a`). Prefill pushed one token at a time
through the packed matvec, so every weight byte was read once per prompt token —
a 0.5B Qwen streams 373 MiB per token, and a 241-token prompt streamed it 241
times. Prefill cost exactly what generation cost, which is the wrong shape for an
agent: long prompt, short answer. `nt_qmatmul_i8` unpacks a weight row once and
dots it against a tile of activations, so the traffic divides by the tile width.
The activation side is the same per-32-block int8 and the per-row accumulation
order is unchanged, so outputs are bit-identical rather than merely close;
`tests/test_qmatmul.c` asserts equality across the tile boundary (n = 31, 32, 33)
and on both sides of the threading gate. Q4_0 landed first, then Q4_K — the
format almost every GGUF on the hub actually carries, and the one whose per-block
overhead is most worth amortizing: eight 6-bit (scale, min) pairs unpacked from
twelve bytes, and `SUM(qa)` now built once per call instead of once per row range.

Isolated at m=2048 k=4096 n=32: 7.0 ms batched against 22.5 ms per-token on Q4_0
(3.19x), 8.0 ms against 26.3 ms on Q4_K (3.30x). End to end on a 241-token prompt:
Q4_0 prefill 19.3 t/s against 12.9 with the chunk forced to 1; Q4_K 27.4 / 26.0 /
25.3 t/s against 24.9 / 24.1 / 23.9 with the per-token fallback. Greedy
continuations unchanged.

**The threading gate was measuring the wrong quantity** (`e83809a`). It counted one
matvec's work while the call performs n of them, so a 0.5B Qwen's 896x896 query
projection sat under the 4M floor and a 32-position chunk of it — 25M weight
elements — stayed on one core.

**Core counts** (`4281b5f`). `nt_qmv_host_threads` sized the pool from
`sysconf(_SC_NPROCESSORS_ONLN)`, which reports the cores the kernel has online, not
the cores this process may run on. Every big.LITTLE measurement pins to the fast
cluster, and there the old count returned 8 while four were usable — the pool
oversubscribed two to one and each matvec waited on a context switch instead of on
memory. The affinity mask is the honest number; `NT_QMV_THREADS` overrides both.
Three interleaved repeats of 96 tokens: 21.6 / 20.4 / 19.5 t/s against
20.0 / 18.3 / 18.5, mean 20.5 against 18.9, text unchanged character for character.

**Logits nobody reads** (`42d930e`). Prefill ran the full forward for every prompt
token, head included, then discarded every distribution but the last. The head is
the largest matvec in the model — 151936 rows against 896 columns on a 0.5B Qwen —
so a 241-token prompt spent a tenth of its time producing 240 unread
distributions. A NULL logits pointer now means "KV cache only". 24.3 and 21.5 t/s
against 22.0 and 19.7.

**A segfault only glibc could see** (`925cc2d`). `-std=c11` asks glibc for strict
ISO, and under it `strdup`, `getpagesize` and `posix_memalign` are not declared:
they become implicit ints, the returned pointer truncates to 32 bits, and the first
dereference is a SIGSEGV. Bionic declares them at c11 regardless, which is why
Termux builds never showed it and the glibc chroot on the same phone did. `gnu11`
is the same language with the declarations present.

Note for the JS edition: `seqLinear` has the identical prefill hole — it calls
`qmatvec` once per position and re-reads every weight T times. The batched shape
above is the fix, and it needs no threading and no headers to work in a browser.

## 2026-08-20 — four accumulators instead of one, and an int8 claim withdrawn

The packed kernels ran one serial `acc +=` per block, so every addition waited
on the previous one. Four independent accumulators let them overlap; the scale
moves out of the inner loop with them, and in Q6_K the sub-scale index is
constant across each 16-wide half and hoists as well. `ggufHalfToFloat` rebuilds
the f32 bit pattern rather than calling `Math.pow` twice.

nano_arianna Q4_K_M shapes, median of five:

| shape | dtype | before | after | |
|---|---|---|---|---|
| 576×576 | Q5_0 | 0.321 ms | 0.212 ms | 1.51x |
| 1536×576 | Q5_0 | 0.835 ms | 0.563 ms | 1.48x |
| 576×1536 | Q6_K | 0.837 ms | 0.590 ms | 1.42x |
| 32000×576 | Q8_0 | 16.59 ms | 11.11 ms | 1.49x |

End to end, 24 greedy tokens: 2.95 s to 2.05 s. Output byte-for-byte unchanged,
packed and dense alike — reordering the sums moves nothing that survives
rounding to f32 — and the distance to the C kernels stays at ~1e-6.

**Withdrawn: the int8 path is not faster in JS.** The entry of 2026-08-18 and
the README both claimed it would win on the type, an int32 accumulator staying
in V8's small-integer form instead of running an f32 dependency chain. That was
reasoning, not measurement. Measured twice, on real shapes, median of five:
0.97x / 0.95x / 1.02x / 1.01x before the unroll, and 0.95x / 0.94x / 0.82x /
1.01x after it — at best a wash, usually a loss. `quantAct` is not the cost
either, it measures 0.001–0.004 ms. The thing that makes i8 cheaper in C is one
instruction covering sixteen products, and JS has no such instruction; what
would change it is WASM SIMD, a different artifact with a build step.

A private microbenchmark did show i8 ahead by 19%, which is why the claim
survived as long as it did. It fed the kernel a pre-quantized activation and a
synthetic shape, and neither held up against the real ones. A benchmark that
does not run the code the way the program runs it is a hypothesis wearing a
number.

`qmatvecI8` stays: it is the C contract, it is verified against C's own i8
kernel to 3e-7, and it is what a SIMD backend would call. It just no longer
promises anything about speed here.

## 2026-08-20 — js-edition stops recomputing the prefix it already computed

The 5.4x measured two days ago is collected. `infer_gguf.mjs` prefills the
prompt once and then feeds one token per step through per-layer `KVCache` —
the class had been in the file, unused, since it was written.

Two pieces had to exist first:

- `rope(x, T, headDim, freqBase, posOffset)`. A single-token step sits at
  absolute position `pos`, not at 0, and the same offset goes into ROPE
  backward, where the angle is recomputed. `posOffset` defaults to 0, so every
  existing caller is untouched.
- `gqaAttentionKV(q, k, v, Tq, headDim, nHeads, nKvHeads)`, JS extension op 108.
  Tkv comes from K's own shape rather than a fifth aux slot, and the query at
  `i` answers for absolute position `Tkv - Tq + i`. At `Tq === Tkv` it equals
  `gqaCausalAttention` to the bit.

Inference-only, and `GQA_ATTN_KV` backward says so: the causal structure came
from the cache length, not from the tape.

nano_arianna Q4_K_M, packed, greedy, one prompt throughout:

| tokens | no cache | KV cache | speedup |
|---|---|---|---|
| 8 | 11.73 s | 2.02 s | 5.81x |
| 24 | 49.98 s | 3.73 s | 13.40x |

These are not comparable to the 6.55 s quoted in the entry below — that run used
a shorter prompt. Within the table everything is one prompt on one machine.

Proof (neo, node v25.9.0):

- Output byte-for-byte identical to the pre-cache reference at 24 tokens, and
  identical again under `NT_PACKED=0`.
- `test_kvcache.mjs`, wired into `make test_js` and `npm test`: the cached op
  equals `gqaCausalAttention` at Tq=Tkv; one pass over T positions equals T
  single-token cached passes; a `posOffset` row equals the corresponding
  full-window row; backward refuses; Tkv < Tq refuses.
- Red hand, each caught: mask dropping the cache prefix — 384/432 elements
  differ, worst 1.16e+0; forward RoPE ignoring `posOffset` — 384 elements
  differ; both refusals removed — FAIL. On the real model, a query RoPE offset
  by one and a mask without the prefix each derail the generation outright.

The property the test holds is the one worth stating plainly: a cache is correct
when feeding T positions at once and feeding them one at a time give the same
numbers. Speed is what you get afterwards, not what you check.

## 2026-08-18 — packed becomes the default in js-edition, and the slowness gets a number

`loadGGUF` now keeps quantized weights packed unless asked for `{ packed: false }`.
`test_gguf_dequant.mjs` asks for dense explicitly — it exists to check the f32
block decode against C, which is a different question — and gained a check that
the default is packed, because the numeric part of that test is blind to it:
flipping the default back leaves `maxAbs=5.000e-8` untouched while costing
4 B/weight. `infer_gguf.mjs` takes `NT_PACKED=0` to force the old path.

Generation on nano_arianna Q4_K_M is byte-for-byte identical across 24 greedy
tokens between the new default, the forced-dense path, and the reference saved
before the switch.

Where the time actually goes, since 8 tokens out of an 89M model in 6.55 s is
not a kernel problem:

- `infer_gguf.mjs` re-forwards the whole prefix per token. 11-token prompt,
  8 generated: 6.15 GMAC against 1.13 GMAC with a KV cache. **5.4x of the work
  is thrown away.** `KVCache` exists (`notorch.js:3150`) and nothing uses it.
- What is left is throughput: 0.94 GMAC/s packed, 1.31 GMAC/s dense, scalar
  single-threaded JS. The packed gap is `qmatvec` re-decoding a block per pass.

Order of return, measured rather than guessed: KV cache (5.4x, pure
architecture) far ahead of i8 in `seqLinear` (kernel), ahead of workers
(parallelism).

## 2026-08-18 — js-edition stops unpacking the weights it now knows how to read

`loadGGUF(ab, { packed: true })` leaves the quantized families in their blocks:
the tensor holds a `Uint8Array` view onto the file's own bytes and its GGUF
dtype (`Tensor.fromPacked`). `seqLinear` branches through `qmatvec`, `embedding`
through the new `dequantRow` — the port of `gguf_dequant_row`, one row decoded
where the dense path decodes the table. F32 and F16 still expand; their
consumers here are norms and other non-matvec ops that read dense data.

The default stays f32. Both paths have to run on one model for the gate to mean
anything, so the switch exists either way, and flipping the default is its own
decision.

Packed weights are inference-only, and both backward paths say so by name.
Without that, `SEQ_MATVEC` backward reads `W.data[i*inDim+j]` on an empty array
and fills the gradient with NaN — a wrong answer wearing the shape of a working
one, which is the failure mode this whole step exists to avoid.

nano_arianna Q4_K_M, 69.4 MB, 93 of 120 tensors packed:

| | dense | packed |
|---|---|---|
| f32 bytes built at load | 354,546,432 | 62,208 |
| heap + external after load | +339.8 MB | +1.9 MB |
| load time | 190 ms | 5 ms |
| peak RSS, 8 tokens | 538 MB | 287 MB |
| wall time, 8 tokens | 4.68 s | 6.55 s |

Load collapses to 5 ms because a packed tensor is a view onto the buffer already
read, not a copy of it. The 40% slower generation is the honest trade as it
stands: `qmatvec` re-decodes a block every pass where the dense path decoded once
at load. `qmatvecI8` is the answer and already exists, but `seqLinear` does not
reach for it yet — an approximate kernel can move the tokens, so the identity
check below would have to change shape first. Separate step, separate gate.

Proof (neo, node v25.9.0):

- Generation byte-for-byte identical across 24 greedy tokens, `NT_PACKED=0` vs
  `NT_PACKED=1`, on a prompt long enough to walk every layer.
- `make test_js` / `npm test` green; real-model dequant parity unchanged
  (`JS_DEQUANT_OK`, `maxAbs=5.00e-8`).
- Red hand, each caught: `dequantRow` reading the next row — 5 formats FAIL;
  its bounds check removed — `RangeError` out of the DataView; the backward
  refusals removed — 2 FAIL; packed `seqLinear` writing row 0 — generation
  diverges; `embedding` reading `tid+1` — generation diverges.

A measurement instrument lied during this step and is worth recording: a
`kill -0` loop reported the test as hung past 40 s because nothing reaped the
background process, and `kill -0` succeeds on a zombie. Timed directly, the same
run was 0.28 s. The harness was wrong, not the code — check the instrument
before believing the anomaly.

## 2026-08-18 — js-edition gets the int8-activation matvec, and two rounding guards that random input cannot see

`qmatvecI8` / `qmatvecI8Rows` / `quantAct` port `nt_qmatvec_i8`,
`nt_qmatvec_i8_rows` and `nt_quant_act_q8`: the activation goes to per-32 int8,
the dot accumulates in integers. Q4_0, Q5_0, Q8_0, Q4_K, Q6_K, with the Q5_0 and
Q4_K lifts intact — `SUM((q-16)*x)` as `SUM(q*x) - 16*SUM(x)`, and Q4_K's minimum
the same way — so the integer loop never sees a subtraction. Approximate by
construction; `qmatvec` stays the exact reference, as in C.

C's `NT_QMV_ASUM_MAX` (`notorch.c:5244`) is not reproduced: it caps k at 65536
because its activation sums are stack-held, which is a C storage detail rather
than semantics. The JS contract takes any k that divides into whole blocks.

Two guards carry the port and neither shows up under random input:

- `lrintf` (`notorch.c:5515`) rounds ties to even; `Math.round` rounds them up.
  Measured 0 exact halves in 14336 uniform activations — every random check is
  blind to this. On an input built to land on halves, 16 of 32 activations move
  by a full int8 step.
- C holds the scale, its reciprocal and the scaled activation at f32
  (`notorch.c:5511-5512`); JS would carry f64 into the rounding. 13 of 6.4M
  random activations move by one step when the `Math.fround`s are dropped —
  about one test run in thirty would notice.

Both are now pinned by literals searched out for the purpose, since a gate that
only fires one run in thirty is not a gate.

Proof (neo, Accelerate, node v25.9.0):

- `make test_js` / `npm test` — 12 matvec rows + 3 rounding rows, `JS_QMATVEC_OK`.
- i8 vs the exact packed path: `4.07e-3` Q4_0, `3.13e-3` Q5_0, `3.64e-3` Q8_0,
  `3.34e-3` Q4_K, `3.25e-3` Q6_K — against the C tolerance of 2e-2
  (`tests/test_qmatvec.c:227`).
- Second hand against C's OWN i8 kernel (`--i8` on `tests/js_qmatvec_ref.c`, same
  bytes through a file): `1.73e-7` to `3.25e-7` — an order tighter than the
  packed path's `1e-6`, because most of the work is integer, where f64 and f32
  cannot differ.
- Red hand, all FAIL: Q4_0 zero-point `2.48e-1`, Q8_0 sign-extend `1.89e+0`,
  Q5_0 without the `16*asum` lift `9.78e-1`, Q4_K without the `dmin` lift
  `5.59e-2`, Q6_K on the wrong activation scale `4.26e-2`; `Math.round` for the
  ties `16/32 off`; each `Math.fround` dropped separately.
- `qmatvecI8Rows` over `[0,173)` and `[173,512)` equals the single call exactly.
  The first defect tried against this guard — forcing `r0 = 0` — was a bad one:
  the second call rewrites every row correctly, so it proves nothing. A row base
  of `(row - r0)` does fail it.

## 2026-08-18 — js-edition gets the packed matvec, and its own gate learns to see NaN

The JS edition had drifted behind the C kernels: op parity was intact (0–36, all
37 `NT_OP_*` defines), but `loadGGUF` still expanded every quantized tensor to f32
on load — 4 B/weight where Q4_K on disk is ~0.55, so a 170 MB file becomes north of
a gigabyte in a browser tab. `qmatvec(out, Wq, dtype, x, m, k)` ports `nt_qmatvec`:
one block unpacked into locals at a time, no dense tensor ever built. F32, F16,
Q4_0, Q5_0, Q8_0, Q4_K, Q6_K; `-1` for a dtype or a `k` with no kernel, same
contract as `nt_qrows_for` (`notorch.c:5230`). `loadGGUF` is untouched — moving
storage onto packed bytes is its own step with its own gate.

The gate found its own blind spot first. The clean run showed `rel 0.00e+0` across
all seven formats, and a byte-swapped f16 kernel still **passed**: the kernel
returned NaN, NaN fails every comparison in the error reducer, and `maxAbs` stayed
at zero. Proximity was being measured where finiteness was never checked. Fixed,
then re-falsified per format.

Proof (neo, Accelerate, node v25.9.0):

- `make test_js` and `npm test` — `JS_OP_PARITY_OK` + `JS_QMATVEC_OK`, 7/7 PASS.
- Red hand, one defect per format, all FAIL at rc=1: Q4_0 zero-point dropped
  `2.46e-1`, Q5_0 high bit swapped `8.10e-1`, Q8_0 sign-extend dropped `1.88e+0`,
  Q4_K min subtract dropped `3.93e-2`, Q6_K wrong sub-scale `6.61e-1`, F16 and F32
  byte-swapped `Infinity`.
- Second hand: `tests/js_qmatvec_ref.c` runs `nt_qmatvec` on the identical bytes
  handed over through a file, not on a second generator believed to agree. JS vs C
  is `1.02e-6`–`1.68e-6` across the seven — the width of the accumulator, f64 in JS
  against f32 in C, three orders under the 1e-3 threshold.
- README debt closed by measurement: it claimed Q5_0 had no local file to run
  against. nano_arianna Q4_K_M carries `token_embd.weight` 32000×576 in Q5_0;
  `test_gguf_dequant.mjs` puts it at `maxAbs=5.00e-8` against C.
- Regression: `infer_gguf.mjs` generates token-for-token identically on the HEAD
  `notorch.js` and this one.

Noted, not touched: `infer_gguf.mjs` decodes without word separators
(`resonance is,akindofthefield,a`) on both versions — a BPE-decode defect that
predates this change.

## 2026-07-30 — qmatvec pthread worker reuse (non-OpenMP path)

WTForacle surfaced the remaining per-call pthread overhead in the packed matvec path.
OpenMP consumers already reuse their caller/runtime team; non-OpenMP consumers now
reuse persistent pthread workers for `nt_qmatvec` and `nt_qmatvec_i8`, with the caller
computing the final shard inline. That keeps the packed-row contract unchanged while
removing `pthread_create`/`pthread_join` from each decode matvec.

`NT_QMV_POOL=0` restores the old per-call pthread fallback. `NT_QMV_THREAD_MIN` /
`nt_qmv_set_thread_min` still decide when row threading starts.

Proof (neo, Accelerate):

- `make test` — notorch 49/49, vision+BPE 73/73; only the pre-existing
  `nt_image_load_mem` unused-function warning remains.
- `cc -O2 -Wall -Wextra -std=c11 -pthread -I. -DUSE_BLAS -DACCELERATE -DACCELERATE_NEW_LAPACK tests/test_qmatvec.c notorch.c -framework Accelerate -lm -o /private/tmp/notorch_test_qmatvec_pool`
- `NT_QMV_THREAD_MIN=1 /private/tmp/notorch_test_qmatvec_pool` — F32/F16/Q4_0/i8Q4_0/Q5_0/Q8_0/Q4_K/Q6_K PASS, ALL PASS.

---

## 2026-07-27 — `nt_qmatvec_i8` covers Q8_0 (int8-activation matvec for the Q8 shape)

`nt_qmatvec_i8` (`notorch.c:5338`) accepted only Q4_0, so every Q8_0 decoder fell
through to the exact per-block dot. Q8_0 is the cheaper case for this path: the block
is a f16 scale followed by 32 raw int8 weights, so no nibble unpacking is needed —
activation and weight meet as int8 and accumulate in int32.

- `nt_q8_0_rows_i8` (`notorch.c:5284` NEON dot-product / `notorch.c:5310` scalar):
  per row, per 32-block, two `vdotq_s32` over `vld1q_s8` halves, result scaled by
  `d_w * d_a`. Scalar branch is the same arithmetic in a plain int loop.
- dispatcher guard widened from `dtype != 2` to `(dtype != 2 && dtype != 8)`; the
  `k % 32` requirement is unchanged.

Proof (neo, Accelerate, real tensors from a 500M SmolVLM2 Q8_0 GGUF, deterministic
activation, same input to both kernels; agreement measured against the exact
`nt_qmatvec`):

| tensor | shape | rel L2 vs exact | speedup |
|---|---|---|---|
| `blk.0.attn_q.weight` | [960,960] | 0.0027 | 4.33× |
| `blk.0.ffn_gate.weight` | [960,2560] | 0.0036 | 21.23× |
| `blk.15.ffn_down.weight` | [2560,960] | 0.0038 | 21.15× |

Both branches verified: built with dot-product intrinsics and again with `-march=armv8-a`
(scalar path) — identical results to the last digit (`max|diff| 0.033519`,
`rel_L2 0.003554` on `blk.0.ffn_gate.weight`). Guard checked from the other side: a
Q4_K tensor (`dtype=12`) returns -1 while the exact kernel returns 0. The kernel stays
documented as approximate; `nt_qmatvec` remains the exact reference.

---

## 2026-07-20 — close the alloc-overflow residual: nt_conv2d geometry guard + resonance size_t

The `nt_tensor_new` root pass named two same-class residuals; both closed here.

- `nt_conv2d` (`notorch.c:5386`): `K = Cin*kH*kW` and `N = Hout*Wout` are matmul
  dims for `nt_blas_mm` and must stay `int`, so they cannot simply be widened. The
  products are computed in `long` and rejected if either exceeds `INT_MAX` before the
  truncation, so a wrapped int32 can no longer mis-size the `(size_t)K*N` im2col
  buffer. `<limits.h>` added for `INT_MAX`.
- `examples/train_resonance_lora.c:87`: two-step `len = max_T*H*D` widened to `size_t`
  (its only use is the two `nt_tensor_new(len)` allocations).

Proof (neo, Accelerate): `make test` → notorch_test 49/49, test_vision 73/73; a
standalone guard check drives `nt_conv2d` with `Cin*kH*kW = 2.2e9 > INT_MAX` — returns
-1 before allocating — while a 1×3×3 / 2×2 conv returns the correct `[6,8,12,14]`; the
resonance translation unit compiles clean under `-Wall -Wextra`.

## 2026-07-20 — integer-overflow hardening: `nt_tensor_new` length widened to `size_t` (root of the alloc-size overflow class)

Two passes closed the `int * int` overflow-before-widening class flagged by CodeQL
(`cpp/integer-multiplication-cast-to-long`, threat model `remote`).

**Leaf pass** (PR #24, `9c41b39`) — 64 flagged size expressions where a product of
`int`s overflows before the implicit widen to `size_t` at `malloc`/`calloc`/`memcpy`/
`memset`. Each casts its leading operand to `size_t` so the product computes wide:
`notorch.c` 24, `examples/infer_janus.c` 28, `tests/test_rrpram_broadcast.c` 6,
`notorch_vision.h` 4, `stb_image.h` 2 (the vendored 16-bit convert path, which lacked
the overflow guard its 8-bit sibling gets from `stbi__malloc_mad3`).

**Root pass** (this change) — the leaf casts don't help a caller that hands `nt_tensor_new`
an already-truncated `int` product, because the length parameter itself was `int`. Widened
the constructor family so the guard sees the true product:

- `nt_tensor_new(int len)` → `nt_tensor_new(size_t len)` (`notorch.h:42`, `notorch.c:152`).
  Guard `len <= 0` → `len == 0` (unsigned); a negative-int caller now converts to a huge
  `size_t` and is still rejected by the `> NT_MAX_ELEMENTS` (`1<<28`) upper bound — same
  NULL result, no under-alloc path. `t->len`/`t->shape[0]` take `(int)len`, lossless after
  the guard (≤ 268435456 < INT_MAX).
- `nt_tensor_new2d`: `int total = rows*cols` → `size_t total = (size_t)rows * cols`
  (`notorch.c:168`); `nt_tensor_new_shape`: `size_t total` accumulated with `(size_t)shape[i]`
  (`notorch.c:182`). The overflow that previously slipped past `total > NT_MAX_ELEMENTS` is
  now caught.
- 37 product call sites cast to `(size_t)` (14 in `notorch.c`, plus `examples/train_distillation.c`,
  `tests/test_notorch.c` ×12, `tests/test_rrpram_broadcast.c` ×6, `tools/leak_repro.c` ×3, and the
  two-step `nt_image_to_tensor` in `notorch_vision.h:226` which also gained a NULL-alloc guard).
  Pure integer-literal products (`nt_tensor_new(3 * 6)`) are left as-is — compile-time constants.

Proof (neo, Accelerate): `make test` → `notorch_test` 49/49, `test_vision` 73/73. A boundary
harness drives all three constructors with `100000 * 42950` (= 4.295e9, which the old `int`
math wrapped to 32704 and passed) — all now return NULL; ordinary shapes still allocate with
correct `len`; `NT_MAX_ELEMENTS+1` and zero are rejected. Two independent Opus audits: casts
correct and behavior-preserving, no flagged or two-step site missed inside the library.

Known same-class residual, outside the `nt_tensor_new` root and tracked separately: `nt_conv2d`
im2col `K = Cin*kH*kW` / `N = Hout*Wout` (`notorch.c:5372`) form `int` products before the
`size_t` malloc (needs geometry-validation guards, since K/N must stay `int` for `nt_blas_mm`);
and `examples/train_resonance_lora.c:94` two-step `len = max_T*H*D` (config-bounded consumer).

## 2026-07-15 — Codex audit: JS/C op-contract + fresh-op fail-fast guards

Targeted Codex audit after the JS edition was brought up to C op 36. Two bug
classes were closed around the fresh surface:
- `js-edition/notorch.js`: `RELU` now records canonical C op 35 instead of the
  old JS-local 105. The README had promised full C op parity through 36 while
  RELU still violated the numeric contract.
- `nt_seq_gate` / `seqGate`: reject invalid `T/nm/gi`, non-divisible `x.len`,
  and gate-length mismatches before reading.
- `nt_rrpram_broadcast_attention` / `rrpramBroadcastAttention`: reject invalid
  dims, short `x`/`v`, and malformed packed `Wr` before deriving strides.

Added `js-edition/test_op_parity.mjs` plus `make test_js` / `npm test` for the
lightweight JS/C op-contract gate. C regressions now cover invalid `seq_gate`
inputs and invalid broadcast-RRPRAM shapes.

Proof (Codex, local): `make test_js` → `JS_OP_PARITY_OK`; `npm test` in
`js-edition` → `JS_OP_PARITY_OK`; `make test` → `notorch_test` 49/49 and
`test_vision` 73/73; standalone `tests/test_rrpram_broadcast.c` adversarial
binary PASS including invalid shape checks; `git diff --check` clean.

## 2026-07-15 — JS edition: op 34 RRPRAM_BCAST + op 36 SEQ_GATE ported (tri-version parity)

The JS edition (`js-edition/notorch.js`) had stalled at op 33 while the C canon advanced
to op 36 (RRPRAM_BCAST 2026-06-16, RELU 2026-06-27, SEQ_GATE 2026-06-28). RELU was already
present under JS-local opcode 105; the two genuinely-missing ops are now ported, closing
C↔JS op parity at the full 0–36 set.

Ported (forward + backward, 1:1 with C semantics):
- `seqGate(x, g, T, nm, gi)` — op 36 SEQ_GATE, per-position mechanism gate
  `out[t,d] = x[t,d]·g[t,gi]`. Mirrors C `nt_seq_gate` (notorch.c:3383 fwd / :762 bwd).
- `rrpramBroadcastAttention(wr, x, v, T, E, nH, hD, rank)` — op 34 RRPRAM_BCAST, canonical
  Janus broadcast pattern: `mid[h,r] = Σ_t Σ_e x·Wr_a` (one mid per head, broadcast across
  queries), causal-softmax scores scaled `1/√hD`. Mirrors C `nt_rrpram_broadcast_attention`
  (notorch.c:3796 fwd / :1578 bwd). `rank` is passed explicitly (ctx ≥ T ⇒ not derivable
  from `Wr.len`). OP table gains `RRPRAM_BCAST:34`, `SEQ_GATE:36`.

Proof (neo, node v25.9.0): a C emitter (`parity_emit.c`, built against canonical
`notorch.c`) and a JS runner ran both ops fwd+bwd on identical hardcoded inputs
(dout = all-ones, loss = Σ out) and diffed —
- op 36 SEQ_GATE — bit-identical to C: `SG_OUT/DX/DG` maxAbs = 0.0.
- op 34 RRPRAM_BCAST — within float32 rounding: `RB_OUT` 1.5e-8, `RB_DWR` 2.3e-10,
  `RB_DX` 1.5e-11, `RB_DV` 6.0e-8 (float32-vs-float64 intermediate accumulation).
- Independent JS finite-difference grad-check (ε=1e-3): both ops, all groups `fails=0`.

`notorch_test` full suite 49/49 on neo (Accelerate). The Termux edition (a platform
recipe + demo that builds `../../notorch.c` directly — no core fork) was rebuilt and
generated against the current canon: parity by construction. README parity table
(`js-edition/README.md`) and main-README op-count synced (37 ops, IDs 0–36); js caveats
corrected (op parity through 36). Tree hygiene: `.gitignore` hardened so compiled
test/example binaries and editor state stay out of `git status`.

## 2026-07-07 — gguf.c: harden parser error-paths (F-1 NULL-deref + latent data_size wrap)

An error-path hardening pass on the GGUF parser (untrusted-binary surface). One real
NULL-deref plus four fail-loud gaps; the successful-load path is byte-unchanged.

Fixed:
- `gguf_read_str_array` (F-1): a crafted type-9 string array with a huge `alen` drove
  `calloc(alen*8)` → NULL → `result[j]=strdup` NULL-deref. Now capped at
  `GGUF_MAX_STR_ARRAY` (2M, gguf.h), `calloc`/`strdup` NULL-checked, `*out_n` reports
  the actually-read count `j`, not the claimed `alen`.
- `gguf_open` data section: `data_size = fsize - data_offset` wrapped to a huge unsigned
  on a file truncated before the data section (latent bug). Guarded now
  (`fsize<0 || data_offset>fsize` → fail-loud), and the tensor-data `fread` is checked
  for short read (frees `gf->data`+`gf`).
- `gguf_open` header: `version/n_tensors/n_kv` reads checked, fail-loud on truncation.
- `read_string`: huge-len discard loop breaks on EOF (no billion-iteration spin).
- `gguf_dequant`: `dst = malloc(n*sizeof)` → `calloc(n, sizeof)` — C11 overflow-safe,
  zeroes the tail when `n_elements` isn't block-aligned.

Proof (Neo): compiles `-Wall -Wextra` zero-warning; `make` builds libnotorch.a; mini.gguf
(janus, 31 tensors) and nanollama (llama, 120 tensors, 32000 tokens) load identically;
crafted `alen`=4G → fail-loud, no segfault (`gguf_craft_test`). Independently verified by
Codex (CLEAN) and an Opus subagent audit (CLEAN — all six hunks + the `examples/bpe.c`
consumer `out_n` contract).

## 2026-06-28 — nt_seq_gate: per-position mechanism gate (op 36)

Added `nt_seq_gate(x_idx, g_idx, T, nm, gi)` — `out[t,d] = x[t,d] * gate[t*nm+gi]`, the
per-position scalar-over-block multiply PostGPT-Q's triple attention needs to gate each
mechanism (Content / RRPRAM / Janus) by its own learned sigmoid before the concat. `x`
is `[T, B]` (B = x.len/T), `gate` is `[T, nm]`, `gi` selects the gate column. Backward
flows to `x` (`dout*gate`) and to gate column `gi` (`Σ_d dout[t,d]*x[t,d]`); mirrors
`NT_OP_MUL` plus a reduction. This lifted PostGPT-Q's training loop off PyTorch onto the
notorch tape (Operation Napalm-2 — github.com/ariannamethod/q). Proof: `make` clean
(pre-existing unused-symbol warnings only), `./notorch_test` 49/49 passed, 0 failed
(48 + `test_seq_gate`, which checks the gated values and that grads reach both `x` and
the gate).

## 2026-06-27 — nt_relu: plain ReLU activation (op 35)

Added `nt_relu(int x_idx)` — `y = max(0, x)` forward, `dy/dx = (y > 0) ? 1 : 0`
backward (`NT_OP_RELU`, op 35). notorch carried silu / gelu / sigmoid / geglu /
swiglu but no plain ReLU; PostGPT's MLP (`F.relu`) needed it to lift its training
loop off PyTorch onto the notorch tape (Operation Napalm-2 —
github.com/ariannamethod/postgpt). Forward mirrors `nt_sigmoid`; backward mirrors
the SIGMOID case (reads `e->output`, since `y > 0 ⟺ x > 0`). Proof: `make` clean
(only the pre-existing unused-symbol warnings), `./notorch_test` 48/48 passed,
0 failed (47 + `test_relu`, which checks relu(-1)=0 / relu(0)=0 / relu(2)=2).

## 2026-06-19 — Metal: nt_metal_rope gains norm_pairs (arch-gated rope)

`nt_metal_rope` now takes a `norm_pairs` flag: 0 keeps the half-split pairs
`(i, i+hd/2)`, 1 uses consecutive NORM pairs `(2i, 2i+1)`. The Metal
`rope_f32` kernel branches on it (extra `buffer(5)` constant). This makes the
Metal rope arch-aware: llama-arch GGUFs, which the HF→GGUF converter lays out
for interleaved/NORM rope, decode correctly with `norm_pairs=1`, while
mistral3 keeps the existing half-split path. It is the byte-identical upstream
of doe `b3e7a23`, where the arch gate was first validated on a live
Mistral-Nemo-12B forward (coherent output, old multi-byte salad gone) and a
24B mistral3 tok1 regression that stayed bit-identical (`'ĠI'=19.947`). On the
notorch side `nt_metal_rope` is consumed only by the Metal unit test;
`examples/infer_gguf_metal.c` already selects `rope_neox`/`rope_interleaved`
on the CPU path. Proof: `make metal` 0 errors, `test_metal_rope
max_rel=1.313e-05 PASS` (`norm_pairs=0` half-split bit-matches the CPU
reference), all Metal gates green on Apple Silicon A18.

## 2026-06-16 — op 34 nt_rrpram_broadcast_attention implemented (closes a standing TODO)

NT_OP_RRPRAM_BCAST (34) was declared in notorch.h with no C implementation —
the op was unusable from C and the JS port stalled at op 33. Implemented the
canonical Janus broadcast pattern (mid[h,r] = Σ_t x[t]·Wr_a[h], sc=1/sqrt(D))
with full forward + backward, plus a 348-line adversarial test. Verified:
sentinel forward bit-exact (max_diff=0), backward finite-diff (d_wr/d_x/d_v)
correct, suite 73/73 green. (PR #13.)

## 2026-06-16 — infer_llama: GGUF-embedded BPE tokenizer (CPU path was byte-level)

examples/infer_llama.c tokenized byte-level — each prompt byte fed as a token
id (infer_llama.c:327) and decoded as raw ASCII — so any real BPE-vocab GGUF
(SmolLM2, Qwen2.5, Mistral) got scrambled input and emitted token-number
garbage (`[9234][512]…`). The fix wires the gguf-native BPE that already
shipped in examples/bpe.c (bpe_load reads tokenizer.ggml.tokens/.merges
straight from the file; bpe_encode/bpe_decode_token) — the same tokenizer the
Metal inferer infer_gguf_metal.c already used; the CPU path simply never got
it. eos comes from tokenizer.ggml.eos_token_id; byte-level is kept as a guarded
fallback for char/byte-level models (nanollama) where bpe_load returns NULL.
Makefile `llama` target now links examples/bpe.c. Verified: BPE roundtrip
BPE_OK on the SmolLM2 vocab; SmolLM2-135M produces coherent English (was
`[9234][512]` garbage); notorch test suite 73/73 green.

## 2026-06-13 — Metal: naive matvec is the default; sg goes opt-in (NT_METAL_SG=1)

The authoritative A/B — live oyent-24B decode through doe on M4 Pro, one
binary, whole-run NT_METAL_NAIVE flag — measured the simdgroup kernels at
−23% vs naive (sg median 2.86 t/s vs naive 3.71; correctness gates green,
identity intact, pure speed). The square resident microbench win that made
sg the default in `09e76af` (×1.81, M=K=2048) does not transfer to the real
mixed-shape decode stream (280 matvecs/token, attn k/v down to 1024×5120),
and a phase-fair microbench rerun on neo A18 now agrees (sg solo 227.27
ms/sweep vs naive 155.85). Real-workload A/B outranks the microbench, so the
default follows it: `g_use_sg` starts at 0, `NT_METAL_SG=1` opts in for the
geometry-tuning round, `NT_METAL_NAIVE=1` still forces naive and wins over
both. Tests updated to match — the sg determinism/tolerance gates opt in
explicitly (the tolerance gate now also proves the default differs from sg
by reduction order, max_rel 3.6e-05 ≠ 0), bench phases A–C pin sg while
phase D measures the library default. 13 gates green, rc=0, −Wall −Wextra
clean.

Same day, the lesson became a harness: `bench_metal_batch doe` — doe-mix
mode with the real oyent-24B shapes (q/k/v/o + gate/up/down ×40 + lm_head;
Q6_K on v/down/lm_head), weight copies cycled per layer so every matvec
streams from DRAM (small attn matrices get 8 copies to defeat the SLC),
per-group sync isolation plus an honest full-speed sweep. First read on
neo A18 (naive default): time follows bytes — ffn 85.2% of time vs 88% of
bytes, no dispatch anomaly — and effective bandwidth is 26.6 GB/s, with
per-group spread 18.8 (attn qkv, small-m underoccupancy) to 34.0 (gate+up);
ffn down (Q6_K, m=5120 k=32768) is the worst byte-weighted offender at
19.7 GB/s. That is the target list for the kernel-geometry round.

And the harness paid for itself within the hour: the per-shape sg-vs-naive
A/B revealed the split is by FORMAT, not by geometry — the sg kernels win
on Q6_K everywhere measured (ffn down 188 vs 279 ms, lm_head 15.9 vs 25.7,
even at m=131072) and lose on Q4_K everywhere (gate+up 495 vs 222). So the
default became per-format auto: Q6_K rides sg, Q4_K rides naive
(`g_use_sg` tri-state; NT_METAL_SG=1 still forces all-sg, NT_METAL_NAIVE=1
all-naive and wins over both). doe-mix full-speed on neo A18: naive 574.6
ms/tok, all-sg 767.0, auto 449.7 = 33.0 GB/s effective — +24% over the
naive default from one selection rule, zero new kernels. Caveat for
consumers: Q6_K results now differ from the naive reference by reduction
order (within tolerance, run-to-run still bit-identical) — exact-equality
gates against CPU on Q6_K-fed paths become tolerance + argmax gates. The
custom-geometry round (multi-row simdgroup, scale-decode amortization,
Q4_K sg rework) stays open with gate+up as the next byte-weighted target.

The deploy machine then ruled on the default. A clean one-binary A/B on
M4 Pro (live oyent-24B decode through doe, short runs, disjoint ranges,
medians): all-naive 4.24 t/s > per-format auto 3.57 (-16%) > all-sg 3.24.
The per-format split is A18-tuned and does not transfer across Apple GPU
generations -- on M4 Pro the sg kernels lag even on Q6_K, while identity
stays exact (auto tok1 19.961 == CPU, argmax + determinism x2; pure
speed, zero correctness cost). So the library default is naive again and
the split is opt-in: NT_METAL_AUTO=1 enables per-format (the A18 win,
re-verified on neo same-binary: doe-mix full-speed 558.7 ms/tok auto vs
778.6 naive, auto run later and hotter), NT_METAL_SG=1 forces all-sg,
NT_METAL_NAIVE=1 forces naive and wins over both. The standing rule this
encodes: kernel defaults follow the deploy machine, and a per-GPU tuning
win ships as an env opt-in until the target machine confirms it. The
geometry round ahead (multi-row simdgroup, Q4_K rework) gates on M4 Pro
numbers, not A18.

## 2026-06-12 — Metal token-graph step 1: persistent arenas + batched dispatch (with Q6_K landing the same day)

Two commits, two nodes, one front. `dd1779f` (metal node): `nt_metal_q6k_matvec` —
Q4_K_M GGUF stores attn_v/ffn_down/output as Q6_K, so the GPU path needed the
second kernel to keep lm_head/FFN-down off the CPU; verified bit-identical vs CPU
on live oyent-24B weights (lm_head m=131072, max_rel < 2e-5), ~2.5x decode.
cb.status guard after every waitUntilCompleted (a silent GPU fault is now loud) +
a run-to-run determinism gate in the test.

`bbb29e5` (neo, branch `feat/metal-token-graph`): the dispatch structure. The
Metal path was a matvec accelerator bolted onto a CPU loop — every call allocated
fresh x/out/k buffers and paid a full commit+waitUntilCompleted (~280 syncs per
24B token; profile shows matvec = 95% of decode). Step 1: persistent in/out
arenas (bump-allocated, 256-aligned) kill the per-call buffer churn; k rides
setBytes; `nt_metal_batch_begin/commit` encodes independent matvecs ({q,k,v},
{gate,up}, a whole layer sweep) into ONE command buffer with ONE sync. Kernels
and dispatch geometry untouched — batched results are bit-identical to solo
calls, and the q4k correctness numbers are bit-identical to the pre-change
baseline (max_rel=2.124e-05, same worst idx). New gates: q6k correctness vs the
gguf.c reference dequant (max_rel=1.267e-05), q4k/q6k 2x-run determinism,
batch-vs-solo memcmp. `tests/bench_metal_batch.c` isolates the sync cost on
resident weights: neo A18, 280 matvecs/sweep — solo 280 syncs vs 40 per-layer
batches = x1.6-2.2 wall-clock. Next: doe wires the {q,k,v}/{gate,up} groups,
then layer-resident ops (rmsnorm/rope/silu/attention in MSL) toward the
one-command-buffer-per-token shape — the llama.cpp-class decode (16.8 t/s on
M4 Pro vs our 3.66 today) with our bit-identical gate discipline at every step.


### Addendum, same day — M3: simdgroup-cooperative kernels (default path)

`q4k_matvec_sg` / `q6k_matvec_sg`: one 32-lane simdgroup per output row, lanes
split WITHIN each 256-weight block (8 weights/lane — full utilization at any k,
coalesced reads), simd_sum folds the partials; dispatch grid (32,m), threadgroup
(32,8). Default path; `NT_METAL_NAIVE=1` keeps the one-thread-per-row reference
kernels for A/B (never deleted). Determinism: fixed simd_sum tree → bit-identical
run-to-run (gated); vs naive the reduction order differs → tolerance gate
(q4k 3.6e-05, q6k 1.6e-05 max_rel, both PASS). Phase-fair bench on neo A18
(all-naive run vs all-sg run): solo sweep 168.50 → 93.27 ms (x1.81), per-layer
batch 102.84 → 73.58 ms (x1.40); best observed warmed config (sg + 40 batches)
41.63 ms/sweep vs the 163.68 ms starting point. A18 microbench is noisy — the
authoritative numbers come from the 24B on M4 (doe re-runs t/s + verify after
pull). M4-the-milestone (rmsnorm/rope/silu/attention in MSL) remains next.


### Addendum 2, same day — M4: layer ops in MSL + device-resident slots

The other half of the 50/50 profile (CPU attention/rmsnorm/silu/sample between
GPU matvecs). Six kernels — `rmsnorm_f32` (single-threadgroup, fixed reduction
ladder), `rope_f32` (llama-style pairs, in place), `silu_mul_f32`, `add_f32`,
`attn_decode_f32` (one threadgroup per q-head, GQA, softmax in threadgroup
memory, t_len <= 4096), `copy_f32` (KV append GPU-side) — plus the architecture
that makes them chain: SLOTS, device-resident activations in a persistent GPU
arena. Ops read/write slots with no host crossing, so a whole decode layer
(rmsnorm -> qkv -> rope -> attn -> o -> residual -> rmsnorm -> gate/up ->
silu*mul -> down -> residual) encodes inside ONE command buffer between
batch_begin/commit. New API: nt_metal_register_region (appends KV cache and
friends to the registered segments — base and length must be PAGE-aligned;
note getpagesize() is 16384 on Apple Silicon), slot_alloc/upload/download,
slot-resident matvec variants, and the ops above. Gates (neo A18, all green):
rmsnorm exact-0 vs CPU ref, rope 1.3e-05, silu_mul 2.2e-07, add exact-0,
attn_decode 3.6e-06 vs double-precision CPU softmax-attention, 3-op chain
batched bit-identical to solo. Integration into doe (layer graph on slots,
KV registered, one sync per token) is the next wiring step on the metal node.

## 2026-06-09 — SD op set on notorch: conv2d + group norm + upsample + attention (forward)

Added to `notorch.c` (declared in `notorch.h`) — the image-NN ops notorch lacked, forward-only,
companions to `nt_qmatvec` (pre-trained weights, no tape). After this notorch carries the full
Stable-Diffusion building-block set (conv2d · group_norm · silu · gelu · layernorm · softmax · GEMM · upsample · attention).

- **`nt_conv2d`** (+ `nt_im2col`) = zero-padded unfold → a single `nt_blas_mm` GEMM (weight `[Cout, Cin·kH·kW]` @ col `[K, Hout·Wout]`) → optional per-channel bias.
- **`nt_group_norm`** = per-group mean/var over `(C/num_groups)·H·W` → normalize → per-channel affine (`gamma`/`beta` nullable). Portable plain-C (no vDSP); `out` may alias `in`.
- **`nt_upsample_nearest`** = nearest-neighbour `[C,H,W] → [C,H·scale,W·scale]` for the UNet/VAE up-blocks.
- **`nt_attention`** = single-head scaled dot-product `softmax(Q@Kᵀ/√d)@V` via `nt_blas_mmT` + inline softmax + `nt_blas_mm`. Self-attn (S=T) and **cross-attn** (S=context — the diffusion conditioning path).

Motivation: yent.yo's BK-SDM diffusion runs on ONNX Runtime because notorch had no conv/attention image ops —
this is the op foundation for running it on notorch instead. Reference: yent.yo's `accel.c`, ported portable.
Tests in `tests/test_vision.c` (conv2d 3×3 → [12,16,24,28] + bias; group_norm 2-group {−1,+1} + 1-group affine;
nearest upsample 2×; self- and cross-attention vs hand-computed softmax): **test_vision 73/73, notorch_test 47/47.**

Remaining for a full BK-SDM on notorch (a larger model-port follow-up): the UNet/VAE graph, the scheduler,
and weight loading from the ONNX/safetensors checkpoint. The ops are now in place.

## 2026-06-07 — Phase 2: gated multi-thread fan-out + int8 dynamic-activation-quant matvec (Q4_0, 22.9×)

Two speed paths layered onto `nt_qmatvec`, branch `feat/nt-qmatvec-threaded`.

**(2a) fn-dispatch + gated multi-thread.** `nt_qmatvec` is now a function-pointer dispatch (`nt_qrows_for`)
over per-dtype row kernels, plus a pthread row fan-out. Naive per-call fan-out turned out **counterproductive
for small single-token decode matvecs** — measured ~6%/noise on a 360M model: per-call `pthread_create` plus the
2P+4E asymmetry of Apple-Silicon CPUs eat the parallelism (even-split waits on the slow E-cores). So it is
**gated high (≥4M elements)**: only large matvecs (big models / batched) thread; small decode stays
single-thread. The fn-dispatch is clean groundwork the int8 kernels plug into. `Makefile` gains `-pthread`
(glibc-Linux linkage; no-op on macOS/Termux libc). Commit `9096051`.

**(2b) int8 dynamic-activation-quant matvec — `nt_qmatvec_i8`.** The llama.cpp/MNN fast path: quantize the
activation to per-32-block symmetric int8 once (`nt_quant_act_q8`: `d_a = amax/127`, `qa = round(x/d_a)`), then
dot it against the **packed** Q4_0 weights with INTEGER accumulation; per-block result scaled by `d_w·d_a`.
NEON **SDOT** (`vdotq_s32`, 4 int8-MAC/instr; `__ARM_FEATURE_DOTPROD`, default on Apple Silicon) with a scalar
`#else` fallback — weights unpacked to int8 in-register (`nibble−8`), dotted against the int8 activation,
horizontal-summed. **Measured single-thread on neo (A18 Pro), `tests/bench_qmatvec.c`: f32-dequant
1.794 ms/call → int8-dot 0.078 ms/call = 22.9×.** Same matvec result (rel 0.0028 vs the exact f32 reference):
int8 activation quant is **APPROXIMATE**, so `nt_qmatvec` (f32 dequant) stays the exact path and `nt_qmatvec_i8`
is an opt-in fast path. `notorch_test` 47/47. Commits `71eb92d` (scalar) / `bf87651` (NEON SDOT).

Kernel-level numbers. NEXT: wire `nt_qmatvec_i8` end-to-end into the runners (WTForacle Q4_0), extend to
Q8_0 / K-quants, add x86 AVX-VNNI, then merge Phase 2 to main.

## 2026-06-06 — nt_qmatvec: agnostic packed quantized CPU matvec (Q4_0/Q5_0/Q8_0/Q4_K/Q6_K)

The CPU/BLAS/SIMD inference path dequantized every GGUF tensor to dense f32 (×6-8 RAM) before
`cblas_sgemv` — only the Apple-Metal path (`nt_metal_q4k_matvec`) and a single example-local
`q6k_rows` inside `examples/infer_gguf_metal.c` kept weights packed. notorch now has a library
primitive, `nt_qmatvec(out, Wq, dtype, x, m, k)` (`notorch.c`, decl `notorch.h`), that keeps the
weights packed in RAM and dequantizes each block inline in registers — the same math as
`gguf_dequant → nt_blas_matvec`, a fraction of the memory and weight bandwidth. It dispatches by
GGUF dtype over the full set: F32, F16, Q4_0, Q5_0, Q8_0 (block-of-32), Q4_K, Q6_K
(super-block-256); the Q6_K kernel is the proven `q6k_rows` lifted out of the example into the
library, and F16 alone halves the weight RAM vs dense f32 (converted per element, never
materialized). **Verified** by a new `tests/test_qmatvec` against the dequant→cblas oracle: all
seven dtypes agree to relative error ~1e-6 (f32 summation-order noise, not unpack error);
`notorch_test` stays 47/47. This is the foundation of an agnostic packed CPU inference path — the CPU no longer
has to blow Q4_0/Q8_0 up to f32. Phase 1 is single-threaded and correctness-first: the RAM win lands
when a runner stops calling `gguf_dequant` and rides `nt_qmatvec` directly, and the speed path
(pthread rows + MNN/llama.cpp-style int8 activation-quant with SDOT/VNNI integer dot) is next.
Branch `feat/nt-qmatvec-packed`, commits `8687137` / `5bc1b84` / `59901df`.

## 2026-06-06 — JS edition: full GGUF RUN (tokenizer + forward + generate), matches C

After the dequant-load landed, `js-edition/infer_gguf.mjs` runs a GGUF end-to-end in pure
JS: a byte-level BPE built **from the GGUF** (mirror of `examples/bpe.c`) + the llama/mistral
forward on notorch.js tape ops (embed / RMSNorm / q-k-v / interleaved-RoPE / GQA-attn /
SwiGLU FFN / tied output) + greedy generate. **Verified vs the C engine:** SmolLM2-135M-Q4_K_M
greedy produces *"The capital of France is Paris. Paris is a city"* — **token-for-token
identical** to `examples/infer_gguf_metal`. The JS edition now loads AND runs real quantized
models with no Python and no llama.cpp. CPU path today; packed/WebGPU quant matvec and the
qwen3 NEOX + per-head q/k-norm arch are the next steps.

## 2026-06-06 — JS edition: GGUF quantized dequant + C-parity test

`js-edition/notorch.js` `loadGGUF` threw on every quantized tensor (F16/F32 only) while the
JS README claimed "F16 + F32 dequant" — a prophetic debt. Ported the five GGML block-dequant
routines from `gguf.c` **byte-for-byte** (Q4_0, Q5_0, Q8_0, Q4_K, Q6_K) into `loadGGUF`; a
real quantized GGUF now loads in browser/Node. **Verified** against the C path with a new test
— `tests/gguf_dequant_ref.c` dumps C `gguf_dequant` values, `js-edition/test_gguf_dequant.mjs`
compares: Q4_K/Q6_K/Q8_0/Q4_0 match C to **~5e-9** across Qwen3-0.6B, smallcoder-Q8_0,
wtf360-Q4_0 → `JS_DEQUANT_OK`. Q5_0 is mirrored from `gguf.c` but had no local Q5_0 file to run
against. Added `js-edition/package.json` (`type:module`) so Node imports the ESM. JS README
corrected to the true state. Open next: a packed / WebGPU quant matvec so big models don't
expand to f32 in-browser.

## 2026-06-05 — README rework: inference is first-class; models split refs vs organisms

The README sold notorch as a training framework; it is training AND inference. Added
an `## inference` section — the packed-Q4_K/Q6_K Metal path (`examples/infer_gguf_metal.c`,
new `make infer_gguf_metal` target, Darwin + non-Darwin guard), the engine matrix, and the
measured oyent-24B numbers (Mistral-Small-24B Q4_K_M on a 24 GB Mac: 0 swap, 10.6 GB,
~1.4 tok/s). Made Apple-Silicon/Metal consistent across the build matrix, dependencies, and
the platform table (it used to appear, then vanish). `what is this` now says trains **and** runs.

Restructured the model list into exactly two sections — **references** (Karpathy ports +
from-scratch notorch models + how-to-train, with the Resonance-200M 3.52→0.59 and
nanollama-88.6M proofs) and **organisms that run on notorch** (appendix). Removed neovlm
(now private) and janus.sonar (too experimental); microgpt-1bit relabeled honestly as the
pure-Python BitNet reference notorch's BitLinear was validated against (not a notorch build);
added nanollama-notorch + siblings. JS README's "F16+F32 dequant" line corrected — `loadGGUF`
throws on quant today; the block-dequant port is the open JS upgrade.

## 2026-06-05 — in-house SIMD (AVX2) matmul: kernel + cache-block pass

A measurement-driven optimization pass on `notorch_simd.h` (the zero-dependency
AVX2 cblas shim), benchmarked against Intel MKL + OpenBLAS on the i5-8500T
(6c no-SMT, perf governor, 7-run medians). Correctness held bit-identical
throughout (`test_simd_loss` = 10.379384 vs the OpenBLAS path).

- **MR-interleaved A packing** (`42eef01`) — the 6×16 micro-kernel read A
  strided by k (6 cache lines per k-step); pack A `[Kc][MR]` so the 6 values
  for one k-step are contiguous. +~20% on NN-forward.
- **4× k-unroll + aligned B loads** (`8b98a6c`) — hoist the per-iteration
  prefetch branch, `_mm256_load_ps` (B_pack is 64-byte aligned). TN
  weight-grad shapes reached MKL parity (Llama dWffn 321 vs MKL 329 GFLOP/s).
- **Re-block Kc=128/Nc=256** (`1db4bf8`) — the Kc=256/Nc=1024 B-panel (1MB)
  spilled to shared L3, so 6 cores contended L3 bandwidth; Kc=128/Nc=256 keeps
  the ~128KB B-panel in private L2. +5–12% on NN-forward at 6T. `#ifndef`
  guards make MC/KC/NC `-D`-overridable per target.

**Honest result:** single-thread the kernel is ~0.82× MKL; TN weight-grad is
at MKL parity; NN-forward stays ~0.5× MKL. The residual gap is multi-core
cache-residency (MKL scales 4×/6c, this 2×/6c) — disproved as kernel, B-pack
(shared-B trial reverted), or malloc (persistent-buffer trial reverted); it is
shared-L3 bandwidth, the deepest machine-specific part of a tuned BLAS. Not
claiming MKL parity on forward GEMM.

## 2026-06-05 — packed-Q4_K + packed-Q6_K GGUF inference on Apple Metal

New `examples/infer_gguf_metal.c` — end-to-end notorch-C inference that keeps
quantized weights **packed** and never materializes the full f32 tensor:
- Q4_K → `nt_metal_q4k_matvec` (Metal, `53f38f2`).
- Q6_K → new CPU per-row dequant matvec (mirrors `gguf.c:dequant_q6_k`), no f32
  buffer. This is what lets a 24B model fit a 24 GB Mac.
- byte-level BPE (`examples/bpe.{c,h}`) reads the tokenizer from the GGUF via new
  `gguf_read_str_array` (gguf.c — `gguf_open` skips array-typed KVs).
- one forward, two RoPE conventions auto-detected: llama/mistral interleaved
  (weights pre-permuted by convert) and qwen2/qwen3 NEOX + per-head q/k-norm.

**Why packed-Q6_K matters — measured on metal (Mac Mini M4 Pro, 24 GB), oyent
(Mistral-Small-24B) Q4_K_M, greedy, `/usr/bin/time -l`:**
- first cut, Q6_K→f32 at load: RSS 7.4 GB + **12.4 GB swap**, load 58.5 s — thrashes.
- packed Q6_K (this pass): **swaps=0**, peak RSS 16.3 GB / footprint 17.3 GB,
  load 3.63 s, coherent+correct → "The capital of France is Paris, and its
  administrative center is the".

Speed is now **compute-bound, not memory-bound**. First the Q6_K per-row CPU
dequant (output 131072×5120 + ~20 ffn_down) dominated at 0.2 t/s; threading that
matvec across cores (work-gated, 12 cores on M4 Pro, disjoint y rows) lifted
oyent-24B to **0.6 t/s** (decode 8 tok 13.2 s, total 66 s → 28.5 s, swaps still 0,
peak 17.3 GB, same correct output). Then the **Metal Q4_K Phase-1 per-call weight
upload** (240 dispatches/token) dominated.

**Phase-2 (resident weights) landed.** `gguf.c` now page-aligns the tensor block
(`posix_memalign`) and records `data_size`; `nt_metal_register_base` wraps it as
zero-copy `newBufferWithBytesNoCopy` MTLBuffer(s) — **segmented**, because one
buffer is capped at `device.maxBufferLength` (14.302 GB on M4 Pro, just under the
14.326 GB block); `nt_metal_q4k_matvec` binds each weight by offset, no per-call
upload (weights straddling a segment edge fall back to upload). Result on oyent-24B:
**0.6 → 1.4 t/s** (0.2 → 1.4 over the whole pass, ~7×), total 28.5 s → 14.4 s,
**RSS 16.3 → 10.6 GB** (zero-copy, weights not duplicated), swaps 0, same correct
output. Llama-3.2-3B on neo (A18 Pro): **0.1 → 1.2 t/s** (~12×). Remaining lift:
optional Q6_K Metal matvec + a tiled/simdgroup Q4_K kernel.

Correctness regression (neo): Qwen3-0.6B-Q4_K greedy still "...Paris..." after the
Q6_K-path change (it uses Q6_K tensors); Llama-3.2-3B-Q4_K greedy 5/5 capitals.

## 2026-06-03 — GPU launch-bound pass: host-sync storm killed

A CUDA-backend performance pass — the bottleneck was launch/sync overhead,
not FLOPs. Six commits (`c1b655a..eaae961`):
- **L1** (`38d6b1a`) — batch per-param grad-norm readback into one D2H
  transfer instead of one sync per parameter; kills the host-sync storm.
- **L2** (`bc02d83`) — wire GPU backward for `NT_OP_MUL` + `NT_OP_SILU`,
  removing mid-backward device→host stalls (those ops now backward on GPU
  instead of bouncing to CPU).
- **L5** (`66f3c0f`) — widen the single-thread softmax / cross-entropy
  kernels to block-parallel.
- **op-33 RRPRAM** (`c1b655a`) — collapse the per-head GEMM loop into a
  cuBLAS strided-batched call.
- (`976d088`) — forward-declare the batched helpers used by the forward
  kernel.

Merged in `eaae961`. `notorch.c` + `notorch_cuda.cu` only; CPU path unchanged.

## 2026-06-02 — sigmoid / scale-by-t GPU sync (CPU-mirror bug class)

`nt_sigmoid` + `nt_scale_by_t` forward & `NT_OP_SCALE_BY_T` backward
joined the GPU/CPU mirror discipline. Surfaced by the molequla Inc2
RRPRAM-gate review: a learnable sigmoid gate sat frozen at sigmoid(0) on
GPU because the CPU backward branch read the stale CPU mirror without
`nt_tensor_sync_cpu(parent->output)`. Fixed forward + backward. With this,
the `NT_OP_*` backward CPU-branch audit for the sync pattern is **complete
— no known remaining candidates**.

## 2026-05-14 — nanollama 89M post-SFT (Arianna)

See `docs/POST_SFT_NANOLLAMA_ARIANNA_2026_05_14.md`.

## 2026-05-11 — Arianna LoRA SFT through notorch + MUL/SILU backward fix

`8ab5062` — `NT_OP_MUL` / `NT_OP_SILU` backward CPU-sync. Proved Chuck
holds at production scale once backward is correct; earlier "Chuck
destabilizes on LoRA scale" notes were downstream of this backward bug.
First production SFT (Resonance 200M Arianna LoRA) landed clean. See
`docs/POST_SFT_RESONANCE_ARIANNA_2026_05_11.md`.

## 2026-05-10 — GPU buffer-leak thread closed

The `ptr_map full — buffer leak` warning was a symptom of upstream tape
ref-accounting at high tensor counts, not a real leak. `3d46007` raised
`GPU_PTR_MAP_SIZE` 8K → 64K and fixed the CE sync; the warning hasn't
reappeared at realistic scales. Full thread:
`docs/GPU_BUFFER_LEAK_HYPOTHESIS_2026_05_10.md` →
`docs/GPU_BUFFER_LEAK_RESOLUTION_2026_05_10.md`. Also see
`docs/GPU_BACKWARD_SEGFAULT_T32_V512_2026_05_10.md`.

## 2026-05-09 — first GPU/CPU mirror bug found and fixed

`3d46007` — `nt_seq_cross_entropy_masked` (Defender). Established the
load-bearing rule: any CPU backward branch reading `parent->output->data`
directly must `nt_tensor_sync_cpu(parent->output)` first when GPU mode can
be on, or it reads the calloc-zero CPU mirror and computes zeros. The
bug-class registry lives in CLAUDE.md «Bug patterns».

---

## Open (carried from CLAUDE.md TODO)

- `gpu_rrpram_lr_forward` `Wrb_h` stride uses current T instead of T_max
  (`notorch_cuda.cu:824`). Workaround: train at T = T_max only. Real fix
  pending.
- `notorch.h:653` alpha-format docstring is stale — `nt_lora_save` writes
  raw IEEE-754 `float32` bytes, not `alpha*1000`. Fix on next pass-through.
- `nt_rrpram_broadcast_attention` (`NT_OP_RRPRAM_BCAST` 34) declared in
  `notorch.h:126,442` but unimplemented in `notorch.c`. JS edition stops
  parity at op 33 awaiting it.
- `phase7_eval.py` — vary RNG seed per cell so the first sampled token
  isn't identical across same-prompt cells.
