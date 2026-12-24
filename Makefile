# notorch — Makefile
# "fuck torch"

CC = cc
AR ?= ar
# gnu11, не c11: под строгим ISO glibc прячет strdup / getpagesize / posix_memalign,
# они становятся implicit и «возвращают» int — указатель усекается до 32 бит и
# первое же разыменование даёт SIGSEGV. Bionic отдаёт их и при -std=c11, поэтому в
# Termux это не проявлялось.
CFLAGS = -O2 -Wall -Wextra -std=gnu11 -pthread -I.

# Detect platform
UNAME := $(shell uname)

# ── macOS: Apple Accelerate (AMX/Neural Engine) ──
ifeq ($(UNAME), Darwin)
  BLAS_FLAGS = -DUSE_BLAS -DACCELERATE -DACCELERATE_NEW_LAPACK -framework Accelerate
  BLAS_LIBS  =
  BLAS_NAME  = Accelerate
endif

# ── aarch64: turn on the SIMD the packed matvecs are already written against ──
# The int8 row kernels are guarded on __ARM_FEATURE_DOTPROD / __ARM_FEATURE_MATMUL_INT8,
# and clang defines those only when the target actually carries the instructions. A stock
# aarch64 target is plain armv8-a, so on a phone the guarded kernels compile out and the
# scalar fallback runs instead — Exynos 1580, 32000x2048, one core, scalar against SDOT:
# Q4_0 14.139 -> 6.218 ms, Q6_K 55.280 -> 9.043 ms, output bit-identical either way.
#
# Ask the compiler before probing the CPU. Some arm64 toolchains — Apple's among them —
# already target a core that carries these, and there the right number of flags to add is
# zero. Only when the default target lacks them is the host worth reading, and the host is
# read two ways because the two platforms expose it differently: /proc/cpuinfo on Linux
# and Termux, sysctl on Darwin.
#
# The probe reads the BUILD host, so it is right for native builds and wrong for
# cross-compilation — pass ARM_FLAGS= by hand there, or ARM_SIMD=0 to skip it entirely.
# No -mcpu/-mtune on purpose: tuning for one core type costs ~10% on the other, and on
# big.LITTLE the same binary runs on both.
ARM_SIMD ?= 1
ifneq ($(filter aarch64 arm64,$(shell uname -m)),)
  ifeq ($(ARM_SIMD), 1)
    ARM_HAS_DOT := $(shell echo | $(CC) -dM -E - 2>/dev/null | grep -c __ARM_FEATURE_DOTPROD)
    ifeq ($(ARM_HAS_DOT),0)
      ARM_MARCH := $(shell f=""; \
        { grep -qwm1 asimddp /proc/cpuinfo 2>/dev/null || \
          [ "$$(sysctl -n hw.optional.arm.FEAT_DotProd 2>/dev/null)" = 1 ]; } && f="$$f+dotprod"; \
        { grep -qwm1 i8mm /proc/cpuinfo 2>/dev/null || \
          [ "$$(sysctl -n hw.optional.arm.FEAT_I8MM 2>/dev/null)" = 1 ]; } && f="$$f+i8mm"; \
        [ -n "$$f" ] && echo "-march=armv8.2-a$$f")
      # Only keep it if this compiler actually accepts the arch string.
      ARM_FLAGS ?= $(shell [ -n "$(ARM_MARCH)" ] && \
        $(CC) $(ARM_MARCH) -E -x c /dev/null >/dev/null 2>&1 && echo "$(ARM_MARCH)")
      CFLAGS += $(ARM_FLAGS)
      ARM_NAME = $(if $(ARM_FLAGS),$(ARM_FLAGS),baseline armv8-a)
    else
      ARM_NAME = compiler default (already carries SDOT)
    endif
  endif
endif

# ── x86-64: the same question, which nobody had asked ─────────────────────────
#
# notorch.c carries an AVX2+FMA integer kernel for every quantized dtype, guarded
# by `#if defined(__AVX2__) && defined(__FMA__)`. Neither is defined by default on
# x86-64, and the flags that define them appeared only in the SIMD test and bench
# targets — so on every Linux box the library shipped its scalar fallback and the
# kernel that was written for that machine never compiled.
#
# It cost a factor of three. Qwen3-4B Q4_K_M on the polygon, an i5-8500T with six
# cores and no AVX-512: decode 2.2 t/s scalar, 6.9 t/s with these two flags, same
# source, same file, same threads. Prefill 3.3 to 5.2.
#
# Detected the way ARM's features are, from the host and then from the compiler,
# because -mavx2 on a pre-Haswell machine produces a binary that dies on its first
# vector instruction. X86_SIMD=0 skips it; pass X86_FLAGS= by hand when
# cross-compiling.
X86_SIMD ?= 1
ifneq ($(filter x86_64 amd64,$(shell uname -m)),)
  ifeq ($(X86_SIMD), 1)
    X86_HAS_AVX2 := $(shell echo | $(CC) -dM -E - 2>/dev/null | grep -c __AVX2__)
    ifeq ($(X86_HAS_AVX2),0)
      X86_HOST_AVX2 := $(shell grep -qwm1 avx2 /proc/cpuinfo 2>/dev/null || \
        sysctl -n machdep.cpu.leaf7_features 2>/dev/null | grep -qw AVX2; echo $$?)
      ifeq ($(X86_HOST_AVX2),0)
        # -mf16c with them: every AVX2 part has it, and without it nt_f16_to_f32 is a
        # twenty-instruction shift chain that does not inline, called twice per weight
        # block. It is one vcvtph2ps with the flag on.
        X86_FLAGS ?= $(shell $(CC) -mavx2 -mfma -mf16c -E -x c /dev/null >/dev/null 2>&1 && echo "-mavx2 -mfma -mf16c")
        CFLAGS += $(X86_FLAGS)
      endif
      X86_NAME = $(if $(X86_FLAGS),$(X86_FLAGS),baseline x86-64)
    else
      X86_NAME = compiler default (already carries AVX2)
    endif
  endif
endif

# ── Linux: OpenBLAS ──
# Prefer pkg-config when available — handles distros that ship cblas.h in
# a subdir (Termux: /usr/include/openblas/) and custom $PREFIX layouts.
# Fallback to bare -lopenblas for minimal environments.
#
# Linux note: GNU ld requires -l<lib> AFTER the .o/.c that reference its
# symbols, so split compile flags from link flags. (-framework on Darwin
# works at any position, hence Mac keeps a single BLAS_FLAGS.)
ifeq ($(UNAME), Linux)
  ifneq ($(shell command -v pkg-config 2>/dev/null),)
    BLAS_FLAGS = -DUSE_BLAS $(shell pkg-config --cflags openblas 2>/dev/null)
    BLAS_LIBS  = $(shell pkg-config --libs openblas 2>/dev/null || echo -lopenblas)
  else
    BLAS_FLAGS = -DUSE_BLAS
    BLAS_LIBS  = -lopenblas
  endif
  BLAS_NAME = OpenBLAS
endif


# ── In-house SIMD: AVX2 + FMA (no external BLAS) ──
# Hand-rolled cblas_* shim in notorch_simd.h. Pure C + intrinsics + pthread.
# Drop-in replacement on x86_64 Haswell+ (Intel 2013, AMD 2015). Mutually
# exclusive with USE_BLAS — the shim re-#defines USE_BLAS internally so the
# call sites in notorch.c keep working unchanged.
SIMD_FLAGS = -DUSE_SIMD -mavx2 -mfma
SIMD_LIBS  = -lpthread

# Loss Architect is included by notorch.c, including single-file consumers.
CHUCK_HEADERS = chuck_architect.h chuck_architect_impl.h

# ── Targets ──

.PHONY: bench_qmatmul
.PHONY: all test test_qpool test_qmatvec_leak test_affinity test_plan_race test_tsan bench_claim test_wt_expert test_qgather test_f16_matvec test_reference test_js test_python test_tokenizer clean cpu gpu simd help lib shared install metal test_metal infer_gguf_metal

all: notorch_test
	@echo "Built with $(BLAS_NAME). Run: ./notorch_test"

# CPU with BLAS
notorch_test: notorch.c notorch.h tests/test_notorch.c $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o notorch_test tests/test_notorch.c notorch.c -lm $(BLAS_LIBS)
	@echo "Compiled: notorch_test (CPU + $(BLAS_NAME))"

# CPU without BLAS (portable scalar fallback)
cpu: notorch.c notorch.h tests/test_notorch.c $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) -o notorch_test tests/test_notorch.c notorch.c -lm
	@echo "Compiled: notorch_test (CPU, scalar — no BLAS, no SIMD)"

# In-house AVX2+FMA SIMD shim — zero external BLAS dependency
simd: notorch.c notorch.h notorch_simd.h tests/test_notorch.c $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(SIMD_FLAGS) -o notorch_test_simd tests/test_notorch.c notorch.c -lm $(SIMD_LIBS)
	@echo "Compiled: notorch_test_simd (in-house AVX2+FMA, pthread)"

# GPU (CUDA)
gpu: notorch.c notorch.h notorch_cuda.cu tests/test_notorch.c $(CHUCK_HEADERS)
	nvcc -O2 -DUSE_CUDA -c notorch_cuda.cu -o notorch_cuda.o
	$(CC) $(CFLAGS) -DUSE_CUDA -DUSE_BLAS -o notorch_test_gpu \
		tests/test_notorch.c notorch.c notorch_cuda.o \
		-L/usr/local/cuda/lib64 -lcudart -lcublas -lm $(BLAS_LIBS)
	@echo "Compiled: notorch_test_gpu (CUDA + BLAS)"

# Static library — bundles notorch.o + gguf.o so a single -lnotorch linkage
# satisfies both tensor ops (nt_blas_mmT, nt_bpe_*) and GGUF reader
# (gguf_open, gguf_dequant, gguf_get_kv).
lib: libnotorch.a $(if $(filter 1,$(USE_CUDA)),libnotorch_gpu.a)

# CPU-only library — always built, organism binaries link this (no CUDA deps).
spa_agent.o: spa_agent.c spa_agent.h notorch.h
	$(CC) $(CFLAGS) -c spa_agent.c -o $@

spa_binding.o: spa_binding.c spa_binding.h spa_agent.h notorch.h
	$(CC) $(CFLAGS) -c spa_binding.c -o $@

sha256.o: sha256.c sha256.h
	$(CC) $(CFLAGS) -c sha256.c -o $@

sentencepiece.o: sentencepiece.c sentencepiece.h sha256.h
	$(CC) $(CFLAGS) -c sentencepiece.c -o $@

pen7.o: pen7.c pen7.h harness/penelope_internal.h harness/arch.h harness/runtime.h gguf.h notorch.h sha256.h
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -c pen7.c -o $@

PEN7_LIB_OBJ = pen7.o harness/arch_penelope.o harness/runtime.o

harness/arch_penelope.o: harness/penelope_internal.h

HARNESS_HDR = harness/image.h harness/qwen35_vision.h harness/tokenizer.h harness/experts_internal.h harness/replay_internal.h harness/publish_new.h harness/spore_frame.h harness/experts.h sha256.h harness/arch.h harness/arch_models.h harness/archs.h harness/runtime.h harness/logo.h harness/penelope_internal.h examples/bpe.h gguf.h notorch.h

libnotorch.a: $(PEN7_LIB_OBJ) notorch.c notorch.h gguf.c gguf.h spa_agent.o spa_binding.o sentencepiece.o sha256.o Makefile $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -c notorch.c -o notorch.o
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -c gguf.c -o gguf.o
	rm -f libnotorch.a
	$(AR) rcs libnotorch.a notorch.o gguf.o spa_agent.o spa_binding.o sentencepiece.o sha256.o $(PEN7_LIB_OBJ)
	@echo "Built: libnotorch.a (CPU + BLAS)"

# GPU-enabled library — only when USE_CUDA=1. SFT trainer links this +
# -lcudart -lcublas. Compiled with -DUSE_CUDA so #ifdef blocks activate.
libnotorch_gpu.a: $(PEN7_LIB_OBJ) notorch.c notorch.h gguf.c gguf.h notorch_cuda.cu notorch_cuda.h spa_agent.o spa_binding.o sentencepiece.o sha256.o Makefile $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -DUSE_CUDA -I/usr/local/cuda/include -c notorch.c -o notorch_gpu.o
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -c gguf.c -o gguf_gpu.o
	nvcc -O2 -DUSE_CUDA -c notorch_cuda.cu -o notorch_cuda.o
	$(AR) rcs libnotorch_gpu.a notorch_gpu.o gguf_gpu.o notorch_cuda.o spa_agent.o spa_binding.o sentencepiece.o sha256.o $(PEN7_LIB_OBJ)
	@echo "Built: libnotorch_gpu.a (CPU + BLAS + CUDA)"

# ── Python binding gate ──
# The binding is ctypes over the shared library: no numpy, no build step. What
# can silently go wrong is the struct layout, so the gate compares every offset
# ctypes believes in against what the C compiler actually produced.
test_python: shared gguf_layout
	./gguf_layout | NOTORCH_LIB=./libnotorch.$(SOEXT) python3 python/test_binding.py - $(MODEL)
	NOTORCH_LIB=./libnotorch.$(SOEXT) python3 python/test_training.py

gguf_layout: tests/gguf_layout.c gguf.h
	$(CC) -O2 -I. tests/gguf_layout.c -o gguf_layout

.PHONY: test_spa_python
test_spa_python: shared libnotorch.a
	python3 python/test_spa_binding.py

# ── Shared library — for callers that dlopen rather than link ──
# ctypes, Node's ffi bindings, Ruby's Fiddle, anything with a C FFI. The static
# library is what organisms link; this is what a script loads at runtime.
SOEXT = so
ifeq ($(UNAME), Darwin)
  SOEXT = dylib
endif

shared: libnotorch.$(SOEXT)

libnotorch.$(SOEXT): python/training.c pen7.c pen7.h harness/arch_penelope.c harness/penelope_internal.h harness/runtime.c notorch.c notorch.h gguf.c gguf.h spa_agent.c spa_agent.h spa_binding.c spa_binding.h sentencepiece.c sentencepiece.h sha256.c sha256.h Makefile $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -fPIC -shared -o libnotorch.$(SOEXT) python/training.c notorch.c gguf.c spa_agent.c spa_binding.c sentencepiece.c sha256.c pen7.c harness/arch_penelope.c harness/runtime.c -lm $(BLAS_LIBS)
	@echo "Built: libnotorch.$(SOEXT) ($(BLAS_NAME)) — load it with any FFI"

# Complete SPA text host: train a small native body, act, learn and resume.
SPA_BODY_RPATH = -Wl,-rpath,'$$ORIGIN'
ifeq ($(UNAME), Darwin)
  SPA_BODY_RPATH = -Wl,-rpath,@loader_path
endif
.PHONY: spa_text test_spa_runtime test_spa_install
spa_text: spa_text_body.$(SOEXT)

spa_text_body.$(SOEXT): examples/spa_text_body.c examples/spa_text_body.h libnotorch.$(SOEXT)
	$(CC) $(CFLAGS) -fPIC -shared -o $@ $< -L. -lnotorch $(SPA_BODY_RPATH) -lm
ifeq ($(UNAME), Darwin)
	install_name_tool -change libnotorch.dylib @loader_path/libnotorch.dylib $@
endif

test_spa_runtime: spa_text
	PYTHONPATH=python python3 tests/test_spa_engine.py
	PYTHONPATH=python python3 tests/test_spa_text.py

test_spa_install:
	python3 tests/test_spa_install.py

test: test_spa_runtime

# ── The harness as a linkable surface ──────────────────────────────────────
#
# A body that wants to run a GGUF through this tree used to have two options:
# copy harness/*.c into its own build, or link main.c and inherit its main().
# The first is a fork, the second is not a library. Yent's inference is being
# rebuilt on this harness, so the third option now exists: the arithmetic, the
# family table, the KV cache and the tokenizer in one archive, and main.c left
# out of it as the CLI it is.
#
# The general family registry and tokenizer stay in libnotorch_harness. The
# immutable PEN7 interface is also public in libnotorch, which reuses the same
# PEN7/runtime objects. General harness consumers link both, harness first.
HARNESS_LIB_OBJ = harness/image.o harness/arch_qwen35_vision.o harness/arch_smolvlm_vision.o \
                  harness/tokenizer.o harness/dream.o harness/replay_episode.o harness/replay_measure.o harness/spore_frame.o harness/experts.o harness/expert_lineage.o harness/expert_recall.o harness/expert_vote.o \
                  harness/archs.o harness/runtime.o harness/arch_llama.o harness/arch_qwen35.o \
                  harness/arch_gemma3.o harness/arch_gemma4.o harness/arch_embeddinggemma2.o harness/arch_qwen3embedding.o harness/arch_olmoe.o harness/arch_mamba.o \
                  harness/arch_resonance.o harness/arch_janus.o harness/arch_penelope.o harness/arch_lfm3.o examples/bpe.o

lib_harness: libnotorch_harness.a

# Removed before it is written, and rebuilt when this file changes.
#
# `ar rcs` adds and replaces; it never deletes. Take a family out of
# HARNESS_LIB_OBJ and its object stays in the archive, still exporting its
# symbols, so a consumer links against a family the build no longer contains —
# and the link test passes. Worse, without Makefile in the prerequisites the
# archive is newer than every surviving object, so make answers "Nothing to be
# done" and the stale member is not even given the chance to be overwritten.
# Found by an outside audit at 781f135; both halves are reproduced in
# NOTORCHLOG.md.
libnotorch_harness.a: $(HARNESS_LIB_OBJ) Makefile
	rm -f libnotorch_harness.a
	$(AR) rcs libnotorch_harness.a $(HARNESS_LIB_OBJ)
	@echo "Built: libnotorch_harness.a (families, runtime, tokenizer — link with -lnotorch)"

$(HARNESS_LIB_OBJ): %.o: %.c $(HARNESS_HDR)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -c $< -o $@

# ── Install — system-wide baseline at $PREFIX (default /opt/homebrew) ──
PREFIX ?= /opt/homebrew

install: lib lib_harness
	install -d $(PREFIX)/lib $(PREFIX)/include/ariannamethod $(PREFIX)/include/ariannamethod/harness $(PREFIX)/include/ariannamethod/examples
	install -m 0644 libnotorch.a $(PREFIX)/lib/libnotorch.a
	install -m 0644 libnotorch_harness.a $(PREFIX)/lib/libnotorch_harness.a
	install -m 0644 notorch.h    $(PREFIX)/include/ariannamethod/notorch.h
	install -m 0644 pen7.h $(PREFIX)/include/ariannamethod/pen7.h
	install -m 0644 sentencepiece.h $(PREFIX)/include/ariannamethod/sentencepiece.h
	install -m 0644 sha256.h $(PREFIX)/include/ariannamethod/sha256.h
	install -m 0644 spa_agent.h  $(PREFIX)/include/ariannamethod/spa_agent.h
	install -m 0644 spa_binding.h $(PREFIX)/include/ariannamethod/spa_binding.h
	install -m 0644 chuck_architect.h $(PREFIX)/include/ariannamethod/chuck_architect.h
	install -m 0644 gguf.h       $(PREFIX)/include/ariannamethod/gguf.h
	# The harness headers include each other as "harness/arch.h", so they are
	# installed under a directory of that name and the caller adds one -I.
	install -m 0644 harness/experts.h $(PREFIX)/include/ariannamethod/harness/experts.h
	install -m 0644 harness/arch.h    $(PREFIX)/include/ariannamethod/harness/arch.h
	install -m 0644 harness/archs.h   $(PREFIX)/include/ariannamethod/harness/archs.h
	install -m 0644 harness/tokenizer.h $(PREFIX)/include/ariannamethod/harness/tokenizer.h
	install -m 0644 harness/runtime.h $(PREFIX)/include/ariannamethod/harness/runtime.h
	install -m 0644 examples/bpe.h    $(PREFIX)/include/ariannamethod/examples/bpe.h
	install -m 0644 notorch_vision.h $(PREFIX)/include/ariannamethod/notorch_vision.h
	install -m 0644 stb_image.h  $(PREFIX)/include/ariannamethod/stb_image.h
ifeq ($(UNAME),Darwin)
	$(MAKE) notorch_metal.o
	$(AR) rcs libnotorch_metal.a notorch_metal.o
	install -m 0644 libnotorch_metal.a $(PREFIX)/lib/libnotorch_metal.a
	install -m 0644 notorch_metal.h    $(PREFIX)/include/ariannamethod/notorch_metal.h
	@echo "Installed: $(PREFIX)/lib/libnotorch_metal.a + notorch_metal.h (link with -framework Metal -framework Foundation -lc++)"
endif
ifeq ($(USE_CUDA),1)
	install -m 0644 libnotorch_gpu.a $(PREFIX)/lib/libnotorch_gpu.a
	install -m 0644 notorch_cuda.h $(PREFIX)/include/ariannamethod/notorch_cuda.h
	@echo "Installed: $(PREFIX)/lib/{libnotorch.a, libnotorch_gpu.a} + headers"
else
	@echo "Installed: $(PREFIX)/lib/libnotorch.a + headers"
endif

# ── Inference ──

infer: examples/infer_janus.c notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o infer_janus_nt examples/infer_janus.c notorch.c -lm $(BLAS_LIBS)
	@echo "Compiled: infer_janus_nt (Janus RRPRAM, $(BLAS_NAME))"

llama: examples/infer_llama.c examples/bpe.c examples/bpe.h gguf.c gguf.h notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o infer_llama examples/infer_llama.c examples/bpe.c gguf.c notorch.c -lm $(BLAS_LIBS)
	@echo "Compiled: infer_llama (LLaMA/Qwen GGUF + GGUF-BPE tokenizer, $(BLAS_NAME))"

# ── Harness — the simple way to run a model ──

# Explicit full-sequence encoder surface; task formatting/tokenization supplied
# as token IDs. Portable native CPU by default, optional BLAS=1 or SIMD=1.
EG2_FLAGS = $(if $(filter 1,$(BLAS)),$(BLAS_FLAGS),$(if $(filter 1,$(SIMD)),$(SIMD_FLAGS)))
EG2_LIBS = $(if $(filter 1,$(BLAS)),$(BLAS_LIBS),$(if $(filter 1,$(SIMD)),$(SIMD_LIBS)))
EG2_SRC = harness/arch_embeddinggemma2.c harness/runtime.c gguf.c notorch.c
EG2_TEXT = tools/embeddinggemma2_text.h tools/narrow_json.h examples/bpe.c examples/bpe.h
embeddinggemma2_encode: tools/embeddinggemma2_encode.c $(EG2_TEXT) $(EG2_SRC) $(HARNESS_HDR) $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(EG2_FLAGS) -o $@ tools/embeddinggemma2_encode.c examples/bpe.c $(EG2_SRC) -lm $(EG2_LIBS)

embeddinggemma2_to_gguf: tools/embeddinggemma2_to_gguf.c tools/narrow_json.h harness/publish_new.h gguf.c gguf.h sha256.c sha256.h notorch.c $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) -o $@ tools/embeddinggemma2_to_gguf.c gguf.c sha256.c notorch.c -lm

.PHONY: test_embeddinggemma2 test_embeddinggemma2_text check_embeddinggemma2_tokenizer
test_embeddinggemma2: tests/test_embeddinggemma2.c $(EG2_SRC) $(HARNESS_HDR) $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(EG2_FLAGS) -o $@ tests/test_embeddinggemma2.c $(EG2_SRC) -lm $(EG2_LIBS)
	./test_embeddinggemma2

test_embeddinggemma2_text: tests/test_embeddinggemma2_text.c embeddinggemma2_encode embeddinggemma2_to_gguf $(EG2_TEXT) gguf.c notorch.c $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) -o $@ tests/test_embeddinggemma2_text.c examples/bpe.c gguf.c notorch.c -lm
	./test_embeddinggemma2_text

# Frozen tokenizer gate against the official reference IDs:
# make check_embeddinggemma2_tokenizer EG2_TOKENIZER=tokenizer.gguf EG2_ENCODED=encoded_inputs.jsonl \
#      EG2_GOLDEN=golden_inputs.json EG2_FIXTURE_TOKENS=tokens.tsv
check_embeddinggemma2_tokenizer: test_embeddinggemma2_text
	./test_embeddinggemma2_text "$(EG2_TOKENIZER)" "$(EG2_ENCODED)" "$(EG2_GOLDEN)" "$(EG2_FIXTURE_TOKENS)"

test: test_embeddinggemma2 test_embeddinggemma2_text

embeddinggemma2_score: tools/embeddinggemma2_score.c tools/narrow_json.h
	$(CC) $(CFLAGS) -o $@ tools/embeddinggemma2_score.c -lm

.PHONY: test_embeddinggemma2_score check_embeddinggemma2_score
test_embeddinggemma2_score: tests/test_embeddinggemma2_score.c tools/narrow_json.h embeddinggemma2_score
	$(CC) $(CFLAGS) -o $@ tests/test_embeddinggemma2_score.c -lm
	./test_embeddinggemma2_score

# Frozen scorer gate: the reference NPZ is deflated, so unzip it first.
# make check_embeddinggemma2_score EG2_NPY_DIR=unzipped-embeddings-npz EG2_BASELINE=baseline_results.jsonl
check_embeddinggemma2_score: test_embeddinggemma2_score
	./test_embeddinggemma2_score "$(EG2_NPY_DIR)" "$(EG2_BASELINE)"

test: test_embeddinggemma2_score

# Qwen3-Embedding: the second encoder of the same nt_encoder surface, same flags.
# Its vectors are scored by embeddinggemma2_score, which reads any encoder JSONL.
QE_SRC = harness/arch_qwen3embedding.c harness/runtime.c gguf.c notorch.c
QE_TEXT = tools/qwen3embedding_text.h examples/bpe.c examples/bpe.h
qwen3embedding_encode: tools/qwen3embedding_encode.c $(QE_TEXT) $(QE_SRC) $(HARNESS_HDR) $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(EG2_FLAGS) -o $@ tools/qwen3embedding_encode.c examples/bpe.c $(QE_SRC) -lm $(EG2_LIBS)

qwen3embedding_to_gguf: tools/qwen3embedding_to_gguf.c tools/narrow_json.h harness/publish_new.h gguf.c gguf.h sha256.c sha256.h notorch.c $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) -o $@ tools/qwen3embedding_to_gguf.c gguf.c sha256.c notorch.c -lm

.PHONY: test_qwen3embedding test_qwen3embedding_text check_qwen3embedding_tokenizer check_qwen3embedding_model
test_qwen3embedding: tests/test_qwen3embedding.c $(QE_SRC) $(HARNESS_HDR) $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(EG2_FLAGS) -o $@ tests/test_qwen3embedding.c $(QE_SRC) -lm $(EG2_LIBS)
	./test_qwen3embedding

test_qwen3embedding_text: tests/test_qwen3embedding_text.c qwen3embedding_encode qwen3embedding_to_gguf $(QE_TEXT) tools/narrow_json.h gguf.c notorch.c $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) -o $@ tests/test_qwen3embedding_text.c examples/bpe.c gguf.c notorch.c -lm
	./test_qwen3embedding_text

test: test_qwen3embedding test_qwen3embedding_text

# Tokenizer gate against official IDs (tests/qwen3embedding_fixtures.tsv, reference
# format in docs/QWEN3EMBEDDING.md):
# make check_qwen3embedding_tokenizer QE_TOKENIZER=tokenizer.gguf QE_REFERENCE=reference_ids.jsonl
check_qwen3embedding_tokenizer: test_qwen3embedding_text
	./test_qwen3embedding_text "$(QE_TOKENIZER)" tests/qwen3embedding_fixtures.tsv "$(QE_REFERENCE)"

# Determinism, shape/norm and the model card's published scores, on the real checkpoint:
# make check_qwen3embedding_model QE_MODEL=model.gguf QE_TOKENIZER=tokenizer.gguf
check_qwen3embedding_model: qwen3embedding_encode embeddinggemma2_score
	./tests/check_qwen3embedding_model.sh "$(QE_MODEL)" "$(QE_TOKENIZER)"

QWEN35_SRC =harness/arch_qwen35.c harness/runtime.c gguf.c notorch.c
.PHONY: test_qwen35 test_qwen35_text
qwen35_eval: tools/qwen35_eval.c $(QWEN35_SRC) $(HARNESS_HDR) $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ tools/qwen35_eval.c $(QWEN35_SRC) -lm $(BLAS_LIBS)

qwen35_to_gguf: tools/qwen35_to_gguf.c tools/narrow_json.h gguf.c sha256.c notorch.c $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) -o $@ tools/qwen35_to_gguf.c gguf.c sha256.c notorch.c -lm

qwen35_tokenize: tools/qwen35_tokenize.c tools/narrow_json.h examples/bpe.c examples/bpe.h gguf.c notorch.c $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) -o $@ tools/qwen35_tokenize.c examples/bpe.c gguf.c notorch.c -lm

test_qwen35: tests/test_qwen35.c tests/qwen35_fixture.h tests/qwen35_gqa_fixture.h $(QWEN35_SRC) $(HARNESS_HDR) $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ tests/test_qwen35.c $(QWEN35_SRC) -lm $(BLAS_LIBS)
	./test_qwen35
	$(CC) $(CFLAGS) -DQ35_TILE_BYTES=96 -o test_qwen35_tiles tests/test_qwen35.c $(QWEN35_SRC) -lm
	./test_qwen35_tiles

test: test_qwen35

.PHONY: test_qwen35_tokenizer
test_qwen35_tokenizer: qwen35_to_gguf qwen35_tokenize tests/check_qwen35_tokenizer.sh
	sh tests/check_qwen35_tokenizer.sh

test: test_qwen35_tokenizer

QWEN35_VISION_SRC = harness/arch_qwen35_vision.c harness/image.c
qwen35_vision_probe: tools/qwen35_vision_probe.c $(QWEN35_VISION_SRC) $(QWEN35_SRC) harness/qwen35_vision.h harness/image.h $(HARNESS_HDR) $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ tools/qwen35_vision_probe.c $(QWEN35_VISION_SRC) $(QWEN35_SRC) -lm $(BLAS_LIBS)

.PHONY: test_qwen35_vision
test_qwen35_vision: tests/test_qwen35_vision.c tests/qwen35_vision_fixture.h tests/qwen35_visual_text_fixture.h $(QWEN35_VISION_SRC) $(QWEN35_SRC) harness/qwen35_vision.h harness/image.h sha256.c $(HARNESS_HDR) $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ tests/test_qwen35_vision.c $(QWEN35_VISION_SRC) $(QWEN35_SRC) sha256.c -lm $(BLAS_LIBS)
	./$@

test: test_qwen35_vision

SMOLVLM_VISION_SRC = harness/arch_smolvlm_vision.c harness/arch_llama.c harness/runtime.c examples/bpe.c gguf.c notorch.c
smolvlm_vision_probe: tools/smolvlm_vision_probe.c harness/image.c $(SMOLVLM_VISION_SRC) harness/smolvlm_vision.h harness/image.h $(HARNESS_HDR) $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ tools/smolvlm_vision_probe.c harness/image.c $(SMOLVLM_VISION_SRC) -lm $(BLAS_LIBS)

.PHONY: test_smolvlm_vision
test_smolvlm_vision: tests/test_smolvlm_vision.c tests/smolvlm_vision_fixture.h $(SMOLVLM_VISION_SRC) harness/smolvlm_vision.h $(HARNESS_HDR) $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ tests/test_smolvlm_vision.c $(SMOLVLM_VISION_SRC) -lm $(BLAS_LIBS)
	./$@

test: test_smolvlm_vision

test_qwen35_text: tests/test_qwen35_text.c examples/bpe.c examples/bpe.h gguf.c notorch.c $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) -o $@ tests/test_qwen35_text.c examples/bpe.c gguf.c notorch.c -lm
	./test_qwen35_text

test: test_qwen35_text

lfm3_omni_to_gguf: tools/lfm3_omni_to_gguf.c tools/narrow_json.h gguf.c gguf.h sha256.c notorch.c $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) -o $@ tools/lfm3_omni_to_gguf.c gguf.c sha256.c notorch.c -lm

gguf_tensor_diff: tools/gguf_tensor_diff.c gguf.c gguf.h notorch.c $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) -o $@ tools/gguf_tensor_diff.c gguf.c notorch.c -lm

LFM3_OMNI_SRC = harness/image.c harness/lfm3_omni.c harness/lfm3_omni_io.c harness/runtime.c gguf.c notorch.c
LFM3_OMNI_HDR = harness/image.h harness/lfm3_omni.h harness/lfm3_omni_io.h harness/runtime.h gguf.h notorch.h stb_image.h $(CHUCK_HEADERS)
lfm3_omni_probe: tools/lfm3_omni_probe.c $(LFM3_OMNI_SRC) $(LFM3_OMNI_HDR)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ tools/lfm3_omni_probe.c $(LFM3_OMNI_SRC) -lm $(BLAS_LIBS)

lfm3_omni_compare: tools/lfm3_omni_compare.c
	$(CC) $(CFLAGS) -o $@ tools/lfm3_omni_compare.c -lm

.PHONY: test_lfm3_omni
test_lfm3_omni: tests/test_lfm3_omni.c $(LFM3_OMNI_SRC) $(LFM3_OMNI_HDR)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ tests/test_lfm3_omni.c $(LFM3_OMNI_SRC) -lm $(BLAS_LIBS)
	./test_lfm3_omni

test: test_lfm3_omni

.PHONY: test_lfm3
test_lfm3: tests/test_lfm3.c harness/arch_lfm3.c harness/runtime.c gguf.c notorch.c $(HARNESS_HDR) $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ tests/test_lfm3.c harness/runtime.c gguf.c notorch.c -lm $(BLAS_LIBS)
	./test_lfm3

test: test_lfm3

.PHONY: check_lfm3_doe
check_lfm3_doe: notorch test_lfm3 test_portable_spore tests/test_lfm3_doe.sh
	sh tests/test_lfm3_doe.sh

test: check_lfm3_doe

# One binary, one command: ./notorch model.gguf "prompt". Architectures are a
# table in harness/main.c; adding a family adds a file, not a branch.

HARNESS_SRC = harness/tokenizer.c harness/dream.c harness/replay_episode.c harness/replay_measure.c harness/spore_frame.c harness/experts.c harness/expert_lineage.c harness/expert_recall.c harness/expert_vote.c sha256.c harness/main.c harness/archs.c harness/runtime.c harness/arch_llama.c harness/arch_qwen35.c harness/arch_gemma3.c harness/arch_gemma4.c harness/arch_olmoe.c harness/arch_mamba.c harness/arch_resonance.c harness/arch_janus.c harness/arch_penelope.c harness/arch_lfm3.c examples/bpe.c gguf.c notorch.c

# `harness` is phony because a directory of that name sits right there, and
# make would otherwise call it up to date and build nothing.
.PHONY: harness test_harness test_resonance test_janus test_consumer_link test_repeat lib_harness

harness: notorch

notorch: $(HARNESS_SRC) $(HARNESS_HDR) $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o notorch $(HARNESS_SRC) -lm $(BLAS_LIBS)
	@echo "Compiled: notorch (harness — GGUF in, text out, $(BLAS_NAME))"

# LFM3-Omni with every modality: the harness families plus the omni towers, its own door.
OMNI_SRC = $(filter-out harness/main.c,$(HARNESS_SRC)) harness/omni_main.c harness/image.c harness/lfm3_omni.c harness/lfm3_omni_io.c
notorch_omni: $(OMNI_SRC) $(HARNESS_HDR) harness/lfm3_omni.h harness/lfm3_omni_io.h stb_image.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o notorch_omni $(OMNI_SRC) -lm $(BLAS_LIBS)
	@echo "Compiled: notorch_omni (LFM3-Omni: text, image, video, audio in; text and speech out, $(BLAS_NAME))"

# Parity against the reference example, which is what says the move changed
# nothing. MODEL= to point it at one file, otherwise it looks for its defaults.
test_harness: notorch llama
	./harness/test_parity.sh $(MODEL)

# The harness as a body sees it: two installed archives, four installed
# headers, no notorch source. Runs the negative case too, so a pass means the
# archive carried the symbols rather than the compiler finding them elsewhere.
test_consumer_link:
	./harness/test_consumer_link.sh $(MODEL)

# Bind these consumers to their declared archives when shared builds coexist.
test_residual: tests/test_residual.c libnotorch_harness.a libnotorch.a Makefile
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ $< ./libnotorch_harness.a ./libnotorch.a -lm $(BLAS_LIBS)

test_multi_decode: tests/test_multi_decode.c tests/decode_fixtures.h libnotorch_harness.a libnotorch.a Makefile
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ $< ./libnotorch_harness.a ./libnotorch.a -lm $(BLAS_LIBS)

bench_multi_decode: tests/bench_multi_decode.c libnotorch_harness.a libnotorch.a Makefile
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ $< ./libnotorch_harness.a ./libnotorch.a -lm $(BLAS_LIBS)

check_residual: test_residual
	./test_residual

examples/bpe.o: examples/unicode_numbers.h examples/unicode_letters.h examples/unicode_marks.h examples/unicode_qwen35.h

test_smollm_tokenizer: tests/test_smollm_tokenizer.c libnotorch_harness.a libnotorch.a Makefile
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ $< ./libnotorch_harness.a ./libnotorch.a -lm $(BLAS_LIBS)

check_smollm_tokenizer: test_smollm_tokenizer
	./test_smollm_tokenizer

.PHONY: check_smollm_tokenizer

test_gemma3: tests/test_gemma3.c libnotorch_harness.a libnotorch.a Makefile
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ $< ./libnotorch_harness.a ./libnotorch.a -lm $(BLAS_LIBS)

check_gemma3: test_gemma3
	./test_gemma3

test_olmoe_doe: tests/test_olmoe_doe.c libnotorch_harness.a libnotorch.a Makefile
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ $< ./libnotorch_harness.a ./libnotorch.a -lm $(BLAS_LIBS)

test: test_olmoe_doe

test_pen7: tests/test_pen7.c pen7.h libnotorch.a Makefile
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ $< ./libnotorch.a -lm $(BLAS_LIBS)

# Compile the real load path with test-only allocator interception. Production
# objects and the public API have no failure hook or mutable allocator state.
PEN7_FAULT_OBJ = tests/pen7_fault_owner.o tests/pen7_fault_family.o tests/pen7_fault_gguf.o
PEN7_FAULT_FLAGS = -DNT_PEN7_FAULT_REDIRECT -include tests/pen7_fault_alloc.h

tests/pen7_fault_owner.o: pen7.c pen7.h $(HARNESS_HDR) sha256.h tests/pen7_fault_alloc.h Makefile
	$(CC) $(CFLAGS) $(BLAS_FLAGS) $(PEN7_FAULT_FLAGS) -c $< -o $@

tests/pen7_fault_family.o: harness/arch_penelope.c $(HARNESS_HDR) tests/pen7_fault_alloc.h Makefile
	$(CC) $(CFLAGS) $(BLAS_FLAGS) $(PEN7_FAULT_FLAGS) -c $< -o $@

tests/pen7_fault_gguf.o: gguf.c gguf.h tests/pen7_fault_alloc.h Makefile
	$(CC) $(CFLAGS) $(BLAS_FLAGS) $(PEN7_FAULT_FLAGS) -c $< -o $@

test_pen7_faults: tests/test_pen7_faults.c tests/pen7_fault_alloc.h pen7.h sha256.h $(PEN7_FAULT_OBJ) libnotorch.a Makefile
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ $< $(PEN7_FAULT_OBJ) ./libnotorch.a -lm $(BLAS_LIBS)

check_pen7_faults: test_pen7_faults
	./test_pen7_faults

check_pen7: test_pen7 test_pen7_faults
	./test_pen7 $(MODEL) $(MODEL2)
	./test_pen7_faults

.PHONY: check_pen7 check_pen7_faults

test_penelope: tests/test_penelope.c libnotorch_harness.a libnotorch.a Makefile
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ $< ./libnotorch_harness.a ./libnotorch.a -lm $(BLAS_LIBS)

check_penelope: test_penelope
	./test_penelope

test_harness_emit: tests/test_harness_emit.c harness/main.c tools/pen7_bpe.h libnotorch_harness.a libnotorch.a Makefile
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ $< ./libnotorch_harness.a ./libnotorch.a -lm $(BLAS_LIBS)

check_harness_emit: test_harness_emit
	./test_harness_emit $(MODEL)

test_harness_tokenizer: tests/test_harness_tokenizer.c tests/qwen35_fixture.h harness/main.c libnotorch_harness.a libnotorch.a Makefile
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ $< ./libnotorch_harness.a ./libnotorch.a -lm $(BLAS_LIBS)
	./test_harness_tokenizer

test: test_harness_tokenizer

.PHONY: check_penelope check_harness_emit

# Optional AML experiment. Build libaml.a and the AML runner in AML_ROOT first.
AML_ROOT ?= ../ariannamethod.ai
doe_probe: experiments/doe_spores/probe.c libnotorch_harness.a libnotorch.a $(AML_ROOT)/libaml.a Makefile
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -I$(AML_ROOT)/core -o $@ $< ./libnotorch_harness.a ./libnotorch.a $(AML_ROOT)/libaml.a -lm $(BLAS_LIBS) $(AML_LDLIBS)

doe_experience: experiments/doe_spores/experience.c libnotorch_harness.a libnotorch.a Makefile
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ $< ./libnotorch_harness.a ./libnotorch.a -lm $(BLAS_LIBS)

.PHONY: check_experience
check_experience: doe_experience notorch test_portable_spore tests/test_experience.sh
	sh tests/test_experience.sh

test: check_experience

expert_fixtures: tests/expert_fixtures.c tests/decode_fixtures.h libnotorch.a Makefile
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ $< ./libnotorch.a -lm $(BLAS_LIBS)

test_expert_consolidation: tests/test_expert_consolidation.c libnotorch_harness.a libnotorch.a Makefile
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ $< ./libnotorch_harness.a ./libnotorch.a -lm $(BLAS_LIBS)

.PHONY: check_expert_consolidation
check_expert_consolidation: notorch expert_fixtures test_expert_consolidation tests/test_expert_consolidation.sh
	sh tests/test_expert_consolidation.sh

.PHONY: check_expert_spores
check_expert_spores: notorch expert_fixtures tests/test_expert_spores.py
	python3 tests/test_expert_spores.py ./notorch ./expert_fixtures

test_portable_spore: tests/test_portable_spore.c libnotorch.a Makefile
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ $< ./libnotorch.a -lm $(BLAS_LIBS)

.PHONY: check_portable_spore
check_portable_spore: notorch test_portable_spore tests/test_portable_spore.sh
	sh tests/test_portable_spore.sh

test_expert_dream: tests/test_expert_dream.c libnotorch_harness.a libnotorch.a Makefile
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ $< ./libnotorch_harness.a ./libnotorch.a -lm $(BLAS_LIBS)

.PHONY: check_expert_dream
check_expert_dream: notorch test_expert_dream test_portable_spore tests/test_expert_dream.sh
	sh tests/test_expert_dream.sh

test: check_expert_spores check_expert_consolidation check_portable_spore check_expert_dream

test_media_experts: tests/test_media_experts.c libnotorch_harness.a libnotorch.a Makefile
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ $< ./libnotorch_harness.a ./libnotorch.a -lm $(BLAS_LIBS)

.PHONY: check_media_experts
check_media_experts: test_media_experts test_lfm3 test_portable_spore tests/test_media_experts.sh
	sh tests/test_media_experts.sh

test: check_media_experts

test_expert_lineage: tests/test_expert_lineage.c libnotorch_harness.a libnotorch.a Makefile
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ $< ./libnotorch_harness.a ./libnotorch.a -lm $(BLAS_LIBS)

test_media_replay: tests/test_media_replay.c libnotorch_harness.a libnotorch.a Makefile
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ $< ./libnotorch_harness.a ./libnotorch.a -lm $(BLAS_LIBS)

.PHONY: check_expert_lineage check_media_replay
check_expert_lineage: test_expert_lineage test_portable_spore tests/test_expert_lineage.sh
	sh tests/test_expert_lineage.sh

check_media_replay: test_media_replay test_lfm3 test_portable_spore tests/test_media_replay.sh
	sh tests/test_media_replay.sh

test: check_expert_lineage check_media_replay

test_expert_recall: tests/test_expert_recall.c libnotorch_harness.a libnotorch.a Makefile
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ $< ./libnotorch_harness.a ./libnotorch.a -lm $(BLAS_LIBS)

.PHONY: check_expert_recall check_text_replay
check_expert_recall: test_expert_recall test_portable_spore tests/test_expert_recall.sh
	sh tests/test_expert_recall.sh

check_text_replay: notorch libnotorch_harness.a libnotorch.a test_portable_spore tests/test_text_replay.sh
	NT_TEST_LIBS="$(BLAS_FLAGS) -lm -pthread $(BLAS_LIBS)" sh tests/test_text_replay.sh

test: check_expert_recall check_text_replay

test_expert_vote: tests/test_expert_vote.c libnotorch_harness.a libnotorch.a Makefile
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ $< ./libnotorch_harness.a ./libnotorch.a -lm $(BLAS_LIBS)

test_replay_measure: tests/test_replay_measure.c libnotorch_harness.a libnotorch.a Makefile
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ $< ./libnotorch_harness.a ./libnotorch.a -lm $(BLAS_LIBS)

.PHONY: check_expert_vote check_replay_measure
check_expert_vote: notorch test_expert_vote test_portable_spore tests/test_expert_vote.sh tests/test_expert_vote_cli.sh
	sh tests/test_expert_vote.sh
	sh tests/test_expert_vote_cli.sh

check_replay_measure: test_replay_measure test_portable_spore test_lfm3 tests/test_replay_measure.sh
	sh tests/test_replay_measure.sh

test: check_expert_vote check_replay_measure

test_parliament_values: tests/test_parliament_values.c notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ tests/test_parliament_values.c notorch.c -lm $(BLAS_LIBS)

check_parliament_values: test_parliament_values
	./test_parliament_values

.PHONY: check_parliament_values

test: test_pen7 test_pen7_faults test_penelope test_harness_emit test_parliament_values

.PHONY: check_residual check_gemma3

# ── The CUDA decoder ──
# The llama and gemma3 decoders on an NVIDIA GPU (harness/cuda_decode.cu), in an archive of
# their own so the CPU archives keep no CUDA dependency. A body links it before the harness:
#   -lnotorch_cuda -lnotorch_harness -lnotorch -L$(CUDA_HOME)/lib64 -lcudart -lstdc++
CUDA_HOME ?= /usr/local/cuda
NVCC ?= $(CUDA_HOME)/bin/nvcc
NVCC_ARCH ?= -arch=native
CUDA_LIBS = -L$(CUDA_HOME)/lib64 -lcudart -lstdc++

harness/cuda_decode.o: harness/cuda_decode.cu harness/cuda_decode.h $(HARNESS_HDR)
	$(NVCC) -O2 $(NVCC_ARCH) -I. -c $< -o $@

libnotorch_cuda.a: harness/cuda_decode.o Makefile
	rm -f libnotorch_cuda.a
	$(AR) rcs libnotorch_cuda.a harness/cuda_decode.o

test_cuda_decode: tests/test_cuda_decode.c tests/decode_fixtures.h libnotorch_cuda.a libnotorch_harness.a libnotorch.a
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -I$(CUDA_HOME)/include -o $@ $< -L. -lnotorch_cuda -lnotorch_harness -lnotorch $(CUDA_LIBS) -lm $(BLAS_LIBS)

bench_cuda_decode: tests/bench_multi_decode.c libnotorch_cuda.a libnotorch_harness.a libnotorch.a
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -DNT_CUDA -I$(CUDA_HOME)/include -o $@ $< -L. -lnotorch_cuda -lnotorch_harness -lnotorch $(CUDA_LIBS) -lm $(BLAS_LIBS)

check_cuda_decode: test_cuda_decode
	./test_cuda_decode

.PHONY: check_cuda_decode

# A family that keeps state outside the KV cache must clear it when a sequence
# starts. Exact equality between two identical runs, because greedy sampling
# hid a 0.49 drift on the logits and every other gate stayed green.
test_repeat:
	./harness/test_repeat.sh $(MODEL)

# Janus against the forward it was ported from: the exact-matvec build against
# the reference's frozen answer, and the shipped build against its own generation.
test_janus:
	./harness/test_janus.sh $(MODEL)

test_janus_prefix: tests/test_janus_prefix.c tests/janus_prefix_fixture.h harness/arch_janus.c harness/runtime.c gguf.c notorch.c $(HARNESS_HDR)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ tests/test_janus_prefix.c harness/arch_janus.c harness/runtime.c gguf.c notorch.c -lm $(BLAS_LIBS)

check_janus_prefix: test_janus_prefix
	./test_janus_prefix

test: check_janus_prefix

.PHONY: check_janus_prefix

# Resonance against the forward it was ported from. The reference stays in
# arianna.c; what lives here is its answer, frozen in tests/resonance_golden_v3.txt.
test_resonance:
	./harness/test_resonance.sh $(MODEL)

# Write a byte-level BPE vocabulary into a GGUF that has none, so the file can
# be read by something other than the program it was written for.
#   make gguf_add_tokenizer && ./gguf_add_tokenizer in.gguf out.gguf merges
gguf_add_tokenizer: tools/gguf_add_tokenizer.c gguf.c gguf.h
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o gguf_add_tokenizer tools/gguf_add_tokenizer.c gguf.c notorch.c -lm $(BLAS_LIBS)
	@echo "Compiled: gguf_add_tokenizer"

# Tokenizer ids against llama.cpp's, which is the only definition of a tokenizer being
# right. Skips itself where llama-tokenize is not installed. MODEL= to aim it.
test_tokenizer: notorch
	./harness/test_tokenizer.sh $(MODEL)

# Against llama.cpp rather than against this tree's own example, and it tells a
# greedy tie-break from a defect by re-anchoring. Needs a model and llama-simple:
# MODEL=path/to.gguf NT_REF=/path/to/llama-simple make test_reference
test_reference: notorch
	./harness/test_reference.sh $(MODEL)

# Tokenizer round-trip. Needs a model, because the thing being tested is what
# the file says about itself: MODEL=path/to.gguf make test_bpe
test_bpe: examples/bpe.c gguf.c notorch.c $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) -DBPE_TEST -o /tmp/nt_bpe_test examples/bpe.c gguf.c notorch.c -lm
	/tmp/nt_bpe_test $(MODEL)

# ── Training ──

train_q: examples/train_q.c notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o train_q examples/train_q.c notorch.c -lm $(BLAS_LIBS)
	@echo "Compiled: train_q (PostGPT-Q 1.65M, $(BLAS_NAME))"

train_yent: examples/train_yent.c notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o train_yent examples/train_yent.c notorch.c -lm $(BLAS_LIBS)
	@echo "Compiled: train_yent (Yent 9.8M, $(BLAS_NAME))"

# LLaMA 3 BPE training (MHA + RoPE + SwiGLU, 15.7M params, vocab 2048)
train_llama3_bpe: examples/train_llama3_bpe.c notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o train_llama3_bpe examples/train_llama3_bpe.c notorch.c -lm $(BLAS_LIBS)
	@echo "Compiled: train_llama3_bpe (MHA + RoPE + BPE 2048, 15.7M, $(BLAS_NAME))"

# LLaMA 3 BPE inference (interactive chat, KV cache, optional FP16 weights)
infer_llama3_bpe: examples/infer_llama3_bpe.c notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o infer_llama3_bpe examples/infer_llama3_bpe.c notorch.c -lm $(BLAS_LIBS)
	@echo "Compiled: infer_llama3_bpe (MHA + RoPE + BPE 2048, $(BLAS_NAME))"

# LLaMA 3 char-level training (GQA + RoPE + SwiGLU, ~9.5M params)
train_llama3_char: examples/train_llama3_char.c notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o train_llama3_char examples/train_llama3_char.c notorch.c -lm $(BLAS_LIBS)
	@echo "Compiled: train_llama3_char (GQA + RoPE, $(BLAS_NAME))"

infer_llama3_char: examples/infer_llama3_char.c notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o infer_llama3_char examples/infer_llama3_char.c notorch.c -lm $(BLAS_LIBS)
	@echo "Compiled: infer_llama3_char (char-level inference, $(BLAS_NAME))"

# DPO — Direct Preference Optimization (Rafailov 2023)
train_dpo: examples/train_dpo.c notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o train_dpo examples/train_dpo.c notorch.c -lm $(BLAS_LIBS)
	@echo "Compiled: train_dpo (DPO alignment, $(BLAS_NAME))"

# GRPO — Group Relative Policy Optimization (DeepSeek-R1)
train_grpo: examples/train_grpo.c notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o train_grpo examples/train_grpo.c notorch.c -lm $(BLAS_LIBS)
	@echo "Compiled: train_grpo (GRPO self-play RL, $(BLAS_NAME))"

# Knowledge Distillation (Hinton 2015)
train_distillation: examples/train_distillation.c notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o train_distillation examples/train_distillation.c notorch.c -lm $(BLAS_LIBS)
	@echo "Compiled: train_distillation (teacher→student KL, $(BLAS_NAME))"

# Vision + BPE tests
test_vision: tests/test_vision.c notorch.c notorch.h notorch_vision.h stb_image.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o test_vision tests/test_vision.c notorch.c -lm $(BLAS_LIBS)
	@echo "Compiled: test_vision (vision + BPE, $(BLAS_NAME))"

# ── Apple Silicon Metal/MSL backend (Phase 1: Q4_K matvec) ──
# Inline-dequant Q4_K matvec on the Apple GPU — the critical path for
# 24B-class quantized models on 24GB nodes. Weights stay in their packed
# layout; the shader streams blocks and reconstructs f32 values per
# matvec, never materializing the 4× f32 buffer. See notorch_metal.h.
ifeq ($(UNAME), Darwin)
# Obj-C++ needs a C++ standard; -std=c11 is invalid for .mm. Use a
# dedicated MM_FLAGS so the rest of notorch (pure C99/C11) keeps its
# C dialect.
MM_FLAGS = -O2 -Wall -Wextra -std=c++17 -I.

notorch_metal.o: notorch_metal.mm notorch_metal.h
	clang++ $(MM_FLAGS) -DUSE_METAL -fobjc-arc -c notorch_metal.mm -o notorch_metal.o
	@echo "Compiled: notorch_metal.o (Metal/MSL, Apple Silicon)"

tests/test_metal_q4k: tests/test_metal_q4k.c notorch_metal.o notorch_metal.h
	$(CC) $(CFLAGS) -DUSE_METAL -o tests/test_metal_q4k tests/test_metal_q4k.c notorch_metal.o \
		-framework Metal -framework Foundation -lc++ -lm
	@echo "Compiled: tests/test_metal_q4k (Metal Q4_K correctness)"

# Dense F16 on the GPU — the only Metal path for architectures whose inner
# dimension is not a multiple of 256 (Janus v4: E=640, M=1664). Checked against
# nt_qmatvec's F16 reference, so it links libnotorch.a as well.
tests/test_metal_f16: tests/test_metal_f16.c notorch_metal.o notorch_metal.h libnotorch.a
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -DUSE_METAL -I. -o tests/test_metal_f16 \
		tests/test_metal_f16.c notorch_metal.o libnotorch.a \
		-framework Metal -framework Foundation -lc++ -lm $(BLAS_LIBS)
	@echo "Compiled: tests/test_metal_f16 (Metal dense-F16 correctness)"

metal: tests/test_metal_q4k tests/test_metal_f16
	@echo "Metal backend built. Run: make test_metal"

test_metal: tests/test_metal_q4k tests/test_metal_f16
	./tests/test_metal_q4k
	./tests/test_metal_f16

# Packed-Q4_K/Q6_K GGUF inference on Apple Metal — runs 24B-class quantized
# models on a 24GB Mac (weights stay packed; Q4_K on the GPU, Q6_K per-block
# on CPU cores; resident weights, no per-call upload). See examples/infer_gguf_metal.c.
infer_gguf_metal: examples/infer_gguf_metal.c examples/bpe.c examples/bpe.h gguf.c gguf.h notorch_metal.o notorch_metal.h
	$(CC) $(CFLAGS) -DUSE_METAL -I. -o examples/infer_gguf_metal \
		examples/infer_gguf_metal.c examples/bpe.c gguf.c notorch_metal.o \
		-framework Metal -framework Foundation -lc++ -lm
	@echo "Compiled: examples/infer_gguf_metal (packed Q4_K/Q6_K GGUF inference, Apple Metal)"
else
metal:
	@echo "Metal is Apple-only; this is $(UNAME). Skipping."
test_metal:
	@echo "Metal is Apple-only; skipping."
infer_gguf_metal:
	@echo "infer_gguf_metal needs Apple Metal; this is $(UNAME). Skipping."
endif

# ── Chuck: Loss Architect ──

.PHONY: check_chuck_architect test_chuck_architect_mutations test_chuck_legacy_parity \
	check_chuck_scenarios test_chuck_scenario_mutations check_chuck_device_host check_chuck_device_cuda \
	check_chuck_future test_chuck_future_mutations check_chuck_conditioned \
	test_chuck_conditioned_mutations check_chuck_durability check_chuck_lived test_chuck_lived_mutations

test_chuck_architect: tests/test_chuck_architect.c tests/test_notorch.c notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -I. -o $@ tests/test_chuck_architect.c notorch.c -lm $(BLAS_LIBS)

check_chuck_architect: test_chuck_architect
	./test_chuck_architect

test_chuck_architect_mutations:
	python3 tests/test_chuck_architect_mutations.py

test_chuck_legacy_parity:
	sh tests/test_chuck_legacy_parity.sh

test_chuck_actions_edge: tests/test_chuck_actions_edge.c notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -I. -o $@ $< notorch.c -lm $(BLAS_LIBS)

test_chuck_architect_state: tests/test_chuck_architect_state.c notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -I. -o $@ $< notorch.c -lm $(BLAS_LIBS)

test_chuck_architect_scenarios: tests/test_chuck_architect_scenarios.c notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -I. -o $@ $< notorch.c -lm $(BLAS_LIBS)

check_chuck_scenarios: test_chuck_architect test_chuck_actions_edge test_chuck_architect_state test_chuck_architect_scenarios
	./test_chuck_architect
	./test_chuck_actions_edge
	sh tests/run_chuck_architect_state.sh ./test_chuck_architect_state
	./test_chuck_architect_scenarios

test_chuck_scenario_mutations:
	python3 tests/test_chuck_scenario_mutations.py

test_chuck_architect_future: tests/test_chuck_architect_future.c notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -I. -o $@ $< notorch.c -lm $(BLAS_LIBS)

check_chuck_future: test_chuck_architect_future
	./test_chuck_architect_future

test_chuck_future_mutations:
	python3 tests/test_chuck_future_mutations.py

test_chuck_architect_conditioned: tests/test_chuck_architect_conditioned.c notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -I. -o $@ $< notorch.c -lm $(BLAS_LIBS)

check_chuck_conditioned: test_chuck_architect_conditioned
	./test_chuck_architect_conditioned

test_chuck_conditioned_mutations:
	python3 tests/test_chuck_conditioned_mutations.py

test_chuck_lived: tests/test_chuck_lived.c notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -I. -o $@ $< notorch.c -lm $(BLAS_LIBS)

check_chuck_lived: test_chuck_lived
	./test_chuck_lived

test: test_chuck_lived

test_chuck_lived_mutations:
	python3 tests/test_chuck_lived_mutations.py

.PHONY: test_chuck_trajectories
test_chuck_trajectories:
	python3 tests/test_chuck_trajectories.py
	python3 tests/test_chuck_trajectory_receipts.py

.PHONY: test_chuck_living
test_chuck_living:
	python3 tests/test_chuck_living_build.py
	python3 tests/test_chuck_living.py

# Save syscall injection stays in this private object; production libc is intact.
tests/chuck_durability_notorch.o: notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=0 \
		-Dopen=chuck_durability_open -Dfstat=chuck_durability_fstat \
		-Dmkstemp=chuck_durability_mkstemp -Dfsync=chuck_durability_fsync \
		-Drename=chuck_durability_rename -Dclose=chuck_durability_close -c notorch.c -o $@

test_chuck_architect_durability: tests/test_chuck_architect_durability.c tests/chuck_durability_notorch.o
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -I. -o $@ $< tests/chuck_durability_notorch.o -lm $(BLAS_LIBS)

check_chuck_durability: test_chuck_architect_durability
	./test_chuck_architect_durability

check_chuck_device_host:
	sh tests/run_chuck_architect_device.sh host

check_chuck_device_cuda:
	sh tests/run_chuck_architect_device.sh cuda

chuck_architect_train: examples/chuck_architect_train.c examples/chuck_architect_scenarios.h examples/chuck_architect_rollout.h examples/chuck_architect_lived.h examples/chuck_architect_living.h libnotorch.a $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -I. -o $@ examples/chuck_architect_train.c ./libnotorch.a -lm $(BLAS_LIBS)

# Standalone UTF-8 training, complete checkpoint/resume and generation.
# Compile the chosen backend here so a pre-existing library cannot hide flags.
train_chuck: examples/chuck_architect_train.c examples/chuck_architect_scenarios.h examples/chuck_architect_rollout.h examples/chuck_architect_lived.h examples/chuck_architect_living.h examples/chuck_trainer.h examples/chuck_trainer_state.h examples/chuck_trainer_checkpoint.h notorch.c notorch.h notorch_simd.h sha256.c sha256.h $(CHUCK_HEADERS) Makefile
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -DNT_CHUCK_TRAINER -I. -o $@ examples/chuck_architect_train.c notorch.c sha256.c -lm $(BLAS_LIBS)

.PHONY: check_chuck_trainer
check_chuck_trainer:
	python3 tests/test_chuck_trainer.py

test: check_chuck_trainer

chuck_architect_future: examples/chuck_architect_future.c libnotorch.a $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -I. -o $@ examples/chuck_architect_future.c ./libnotorch.a -lm $(BLAS_LIBS)

# ── SPA: Sentence Phonon Agent ──

.PHONY: check_spa_agent test_spa_agent_mutations test_spa_legacy_parity

test_spa_agent: tests/test_spa_agent.c spa_agent.c spa_agent.h notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ tests/test_spa_agent.c spa_agent.c notorch.c -lm $(BLAS_LIBS)

# Inject one legacy allocation refusal without changing production sources.
tests/spa_state_notorch.o: notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -Dcalloc=spa_test_calloc -c notorch.c -o $@

test_spa_agent_state: tests/test_spa_agent_state.c spa_agent.c spa_agent.h tests/spa_state_notorch.o
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ tests/test_spa_agent_state.c spa_agent.c tests/spa_state_notorch.o -lm $(BLAS_LIBS)

# Observe real save syscalls without changing the production object or libc.
# Fortified open aliases bypass source-level wrappers, so disable them here only.
tests/spa_durability_agent.o: spa_agent.c spa_agent.h notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=0 \
		-Dopen=spa_durability_open -Dfstat=spa_durability_fstat \
		-Dmkstemp=spa_durability_mkstemp -Dfsync=spa_durability_fsync \
		-Drename=spa_durability_rename -Dclose=spa_durability_close -c spa_agent.c -o $@

test_spa_agent_durability: tests/test_spa_agent_durability.c tests/spa_durability_agent.o libnotorch.a
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ tests/test_spa_agent_durability.c tests/spa_durability_agent.o ./libnotorch.a -lm $(BLAS_LIBS)

test_bitnet_ops: tests/test_bitnet_ops.c notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ $< notorch.c -lm $(BLAS_LIBS)

check_spa_agent: test_spa_agent test_spa_agent_state test_spa_agent_durability test_bitnet_ops
	./test_bitnet_ops
	./test_spa_agent
	./test_spa_agent_state
	./test_spa_agent_durability

test_spa_agent_mutations:
	python3 tests/test_spa_agent_mutations.py

test_spa_legacy_parity:
	sh tests/test_spa_legacy_parity.sh

.PHONY: check_spa_scenarios
check_spa_scenarios:
	python3 tests/test_spa_scenarios.py
	python3 tests/test_spa_trace_io.py --self-test

spa_agent_demo: examples/spa_agent_demo.c examples/spa_agent_scenarios.h spa_agent.h libnotorch.a
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ $< ./libnotorch.a -lm $(BLAS_LIBS)

# SPA future comparisons keep their build wiring in this independent block.
.PHONY: check_spa_future test_spa_future_mutations
test_spa_agent_future: tests/test_spa_agent_future.c spa_agent.c spa_agent.h notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ tests/test_spa_agent_future.c spa_agent.c notorch.c -lm $(BLAS_LIBS)

check_spa_future: test_spa_agent_future
	./test_spa_agent_future
	python3 tests/test_spa_future.py

test_spa_future_mutations:
	python3 tests/test_spa_future_mutations.py

spa_agent_future: examples/spa_agent_future.c spa_agent.h libnotorch.a
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ $< ./libnotorch.a -lm $(BLAS_LIBS)

test: test_spa_agent_future

# SPA repeated consequences retain one native policy update per source state.
.PHONY: check_spa_repeated test_spa_repeated_mutations
test_spa_agent_repeated: tests/test_spa_agent_repeated.c spa_agent.c spa_agent.h notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ tests/test_spa_agent_repeated.c spa_agent.c notorch.c -lm $(BLAS_LIBS)

check_spa_repeated: test_spa_agent_repeated
	./test_spa_agent_repeated
	python3 tests/test_spa_replicates.py

test_spa_repeated_mutations:
	python3 tests/test_spa_repeated_mutations.py

spa_agent_replicates: examples/spa_agent_replicates.c examples/spa_agent_demo.c examples/spa_agent_scenarios.h spa_agent.h libnotorch.a
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ $< ./libnotorch.a -lm $(BLAS_LIBS)

test: test_spa_agent_repeated

# SPA keeps raw consequences while conditioning per-state learning targets.
.PHONY: check_spa_conditioned test_spa_conditioned_mutations
test_spa_agent_conditioned: tests/test_spa_agent_conditioned.c spa_agent.c spa_agent.h notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ tests/test_spa_agent_conditioned.c spa_agent.c notorch.c -lm $(BLAS_LIBS)

check_spa_conditioned: test_spa_agent_conditioned
	./test_spa_agent_conditioned

test_spa_conditioned_mutations:
	python3 tests/test_spa_conditioned_mutations.py

test: test_spa_agent_conditioned

# ── Test & Clean ──

.PHONY: check_tanh_sgd
test_tanh_sgd: tests/test_tanh_sgd.c notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ tests/test_tanh_sgd.c notorch.c -lm $(BLAS_LIBS)

check_tanh_sgd: test_tanh_sgd
	./test_tanh_sgd

test: test_tanh_sgd

.PHONY: check_sampling
test_sampling: tests/test_sampling.c tests/sampling_reference.h notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ tests/test_sampling.c notorch.c -lm $(BLAS_LIBS)

check_sampling: test_sampling
	./test_sampling

test: test_sampling

.PHONY: check_numerical_values
test_numerical_values: tests/test_numerical_values.c tests/numerical_values_reference.h notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o $@ tests/test_numerical_values.c notorch.c -lm $(BLAS_LIBS)

check_numerical_values: test_numerical_values
	./test_numerical_values

test: test_numerical_values

.PHONY: check_sentencepiece
test_sentencepiece: tests/test_sentencepiece.c tests/sentencepiece_reference.h sentencepiece.c sentencepiece.h sha256.c sha256.h
	$(CC) $(CFLAGS) -I. -o $@ tests/test_sentencepiece.c sentencepiece.c sha256.c -lm -lpthread

test_sentencepiece_faults: tests/test_sentencepiece_faults.c tests/sentencepiece_reference.h sentencepiece.c sentencepiece.h sha256.c sha256.h
	$(CC) $(CFLAGS) -I. -o $@ tests/test_sentencepiece_faults.c sha256.c -lm

.PHONY: check_sha256
test_sha256: tests/test_sha256.c tests/sha256_reference.h sha256.c sha256.h
	$(CC) $(CFLAGS) -I. -o $@ tests/test_sha256.c sha256.c

check_sha256: test_sha256
	./test_sha256

check_sentencepiece: test_sentencepiece test_sentencepiece_faults
	./test_sentencepiece "$(SPM_MODEL)"
	./test_sentencepiece_faults

test: test_sentencepiece test_sentencepiece_faults test_sha256

test_qpool: tests/test_qpool.c notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o test_qpool tests/test_qpool.c notorch.c -lm $(BLAS_LIBS)
	@echo "Compiled: test_qpool (threading determinism, $(BLAS_NAME))"

test_quantize: tests/test_quantize.c notorch.c gguf.c notorch.h gguf.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o test_quantize tests/test_quantize.c notorch.c gguf.c -lm $(BLAS_LIBS)
	@echo "Compiled: test_quantize (quantizer against a llama-quantize reference, $(BLAS_NAME))"

test_gguf_write: tests/test_gguf_write.c gguf.c notorch.c gguf.h notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o test_gguf_write tests/test_gguf_write.c gguf.c notorch.c -lm $(BLAS_LIBS)
	@echo "Compiled: test_gguf_write (GGUF writer round-tripped through the reader, $(BLAS_NAME))"

test_gguf_keys: tests/test_gguf_keys.c gguf.c notorch.c gguf.h notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o test_gguf_keys tests/test_gguf_keys.c gguf.c notorch.c -lm $(BLAS_LIBS)

# What gguf_open and the path readers accept and refuse at the edges of the format:
# long keys, long and repeated tensor names, impossible shapes, a file cut at every byte.
test_gguf_reader: tests/test_gguf_reader.c tests/nt_test_tmp.h gguf.c gguf.h
	$(CC) $(CFLAGS) -Itests -o test_gguf_reader tests/test_gguf_reader.c gguf.c -lm

# The Python binding against the C layout, a fixture read back, and dequant freeing its buffer.
test: test_python

gguf_quantize: tools/gguf_quantize.c gguf.c notorch.c gguf.h notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o gguf_quantize tools/gguf_quantize.c gguf.c notorch.c -lm $(BLAS_LIBS)
	@echo "Compiled: gguf_quantize (f32/f16 GGUF -> packed GGUF, $(BLAS_NAME))"

pen7_to_gguf: tools/pen7_to_gguf.c tools/pen7_bpe.h harness/publish_new.h gguf.c sha256.c notorch.c gguf.h sha256.h notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) -ffp-contract=off $(BLAS_FLAGS) -o $@ tools/pen7_to_gguf.c gguf.c sha256.c notorch.c -lm $(BLAS_LIBS)

check_pen7_converter: pen7_to_gguf
	python3 tests/test_pen7_convert.py ./pen7_to_gguf
	python3 tests/test_pen7_convert.py ./pen7_to_gguf --q8_0

.PHONY: check_pen7_converter

test_qmatmul: tests/test_qmatmul.c notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o test_qmatmul tests/test_qmatmul.c notorch.c -lm $(BLAS_LIBS)
	@echo "Compiled: test_qmatmul (batched packed matmul vs per-token, $(BLAS_NAME))"

test_q4_0_regroup: tests/test_q4_0_regroup.c notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o test_q4_0_regroup tests/test_q4_0_regroup.c notorch.c -lm $(BLAS_LIBS)
	@echo "Compiled: test_q4_0_regroup (regrouped Q4_0 vs row-major, $(BLAS_NAME))"

# The only gate that holds the int8 kernels to the exact f32 dequant: test_qmatmul compares
# batched against per-token, so a helper both share can break without it noticing.
test_qmatvec: tests/test_qmatvec.c notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o test_qmatvec tests/test_qmatvec.c notorch.c -lm $(BLAS_LIBS)
	@echo "Compiled: test_qmatvec (packed matvec vs the dequant oracle, $(BLAS_NAME))"

test_conv1d: tests/test_conv1d.c notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o test_conv1d tests/test_conv1d.c notorch.c -lm $(BLAS_LIBS)
	@echo "Compiled: test_conv1d (1-D convolution against the definition, $(BLAS_NAME))"

test_logmel: tests/test_logmel.c notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o test_logmel tests/test_logmel.c notorch.c -lm $(BLAS_LIBS)
	@echo "Compiled: test_logmel (STFT against a direct DFT, log-mel end to end, $(BLAS_NAME))"

test_f16_matvec: tests/test_f16_matvec.c notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -I. -o test_f16_matvec tests/test_f16_matvec.c notorch.c -lm $(BLAS_LIBS)
	@echo "Compiled: test_f16_matvec (unpacked matvec against a double accumulation, $(BLAS_NAME))"

test_q8_0_rows: tests/test_q8_0_rows.c notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -I. -o test_q8_0_rows tests/test_q8_0_rows.c notorch.c -lm $(BLAS_LIBS)
	@echo "Compiled: test_q8_0_rows (Q8_0 float-activation kernel: distance, order, threads, $(BLAS_NAME))"

test_qgather: tests/test_qgather.c notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -I. -o test_qgather tests/test_qgather.c notorch.c -lm $(BLAS_LIBS)
	@echo "Compiled: test_qgather (gathered matvec against the loop, $(BLAS_NAME))"

test_wt_expert: tests/test_wt_expert.c harness/runtime.c gguf.c notorch.c harness/runtime.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -I. -o test_wt_expert tests/test_wt_expert.c \
	  harness/runtime.c gguf.c notorch.c -lm $(BLAS_LIBS)
	@echo "Compiled: test_wt_expert (one expert out of a stacked tensor, $(BLAS_NAME))"

check_requant: tests/check_requant.c gguf.c notorch.c gguf.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -I. -o check_requant tests/check_requant.c gguf.c notorch.c \
	  -lm $(BLAS_LIBS)
	@echo "Compiled: check_requant (row mapping across a requantisation)"

bench_dtype: tests/bench_dtype.c notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -I. -o bench_dtype tests/bench_dtype.c notorch.c -lm $(BLAS_LIBS)
	@echo "Compiled: bench_dtype (one matvec shape across every packed format)"

# How much of the instruction set the batched packed matmul is using, with the ceiling
# computed from the ISA rather than guessed. Pass cores and GHz to get the fraction.
bench_qmatmul: tests/bench_qmatmul.c notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o bench_qmatmul tests/bench_qmatmul.c notorch.c -lm $(BLAS_LIBS)
	@echo "Compiled: bench_qmatmul (batched Q4_K against the ISA ceiling)"

bench_claim: tests/bench_claim.c
	$(CC) $(CFLAGS) -o bench_claim tests/bench_claim.c
	@echo "Compiled: bench_claim (row-claim cost, shared line against separated)"

test_plan_race: tests/test_plan_race.c notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o test_plan_race tests/test_plan_race.c notorch.c -lm $(BLAS_LIBS)
	@echo "Compiled: test_plan_race (both pools settling the plan at once, $(BLAS_NAME))"

# The plan is shared state built once. Under a sanitizer this is the gate that proves it:
# five races on the version before it was one pthread_once, none after. Android's ASLR is
# wider than ThreadSanitizer's shadow mapping expects, hence setarch.
test_tsan: tests/test_plan_race.c notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -fsanitize=thread -O1 -o test_plan_race_tsan \
	  tests/test_plan_race.c notorch.c -lm $(BLAS_LIBS)
	@echo "Running under ThreadSanitizer — expect no warnings"
	setarch -R ./test_plan_race_tsan 2>&1 | tee /dev/stderr | grep -q 'WARNING: ThreadSanitizer' \
	  && { echo "RACE REPORTED"; exit 1; } || echo "clean"

test_qmatvec_leak: tests/test_qmatvec_leak.c notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o test_qmatvec_leak tests/test_qmatvec_leak.c notorch.c -lm $(BLAS_LIBS)
	@echo "Compiled: test_qmatvec_leak (packed matvec returns what it takes, $(BLAS_NAME))"

test_affinity: tests/test_affinity.c notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -o test_affinity tests/test_affinity.c notorch.c -lm $(BLAS_LIBS)
	@echo "Compiled: test_affinity (core selection on mixed-speed machines, $(BLAS_NAME))"

test: notorch_test test_spa_agent test_spa_agent_state test_spa_agent_durability test_bitnet_ops test_chuck_architect test_chuck_actions_edge test_chuck_architect_state test_chuck_architect_scenarios test_chuck_architect_future test_chuck_architect_conditioned test_chuck_architect_durability test_vision test_qpool test_qmatmul test_q4_0_regroup test_qmatvec test_quantize test_gguf_write test_gguf_keys test_gguf_reader test_qmatvec_leak test_affinity test_plan_race test_wt_expert test_qgather test_f16_matvec test_q8_0_rows test_conv1d test_logmel test_residual test_multi_decode test_gemma3 test_smollm_tokenizer
	./test_pen7
	./test_pen7_faults
	./test_penelope
	./test_harness_emit
	./test_parliament_values
	./notorch_test
	./test_tanh_sgd
	./test_sampling
	./test_numerical_values
	./test_sentencepiece
	./test_sentencepiece_faults
	./test_sha256
	./test_bitnet_ops
	./test_spa_agent
	./test_spa_agent_state
	./test_spa_agent_durability
	./test_spa_agent_future
	./test_spa_agent_repeated
	./test_spa_agent_conditioned
	./test_chuck_architect
	./test_chuck_actions_edge
	sh tests/run_chuck_architect_state.sh ./test_chuck_architect_state
	./test_chuck_architect_scenarios
	./test_vision
	./test_chuck_architect_future
	./test_chuck_architect_conditioned
	./test_chuck_architect_durability
	./test_chuck_lived
	./test_conv1d
	./test_logmel
	NT_LOGMEL_THREADS=1 ./test_logmel
	./test_qpool
	NT_QMV_CHUNKS=1 ./test_qpool
	NT_QMV_CHUNKS=64 ./test_qpool
	NT_QMV_SPIN=0 ./test_qpool
	./test_qmatmul
	./test_q4_0_regroup
	./test_qmatvec
	./test_quantize
	./test_gguf_write
	./test_gguf_write rss19
	./test_gguf_write rss91
	./test_gguf_keys
	./test_gguf_reader
	./test_qmatvec_leak
	./test_affinity
	NT_QMV_BIG_ONLY=0 ./test_affinity off
	./test_affinity narrowed
	NT_QMV_PIN=0 ./test_affinity nopin
	./test_plan_race
	./test_wt_expert
	./test_residual
	./test_multi_decode
	./test_gemma3
	./test_olmoe_doe
	./test_smollm_tokenizer
	./test_qgather
	NT_QMV_CHUNKS=1 ./test_qgather
	./test_f16_matvec
	./test_q8_0_rows

test_js:
	node js-edition/test_op_parity.mjs
	cd js-edition && node test_qmatvec.mjs
	cd js-edition && node test_kvcache.mjs
	cd js-edition && node test_workers.mjs
	cd js-edition && node test_wasm.mjs
	cd js-edition && node test_wasm_e2e.mjs $(MODEL)

# SIMD correctness harness (vs scalar reference at nanollama shapes)
tests/test_simd_correctness: tests/test_simd_correctness.c notorch_simd.h
	$(CC) -O2 -mavx2 -mfma -DUSE_SIMD -I. -o tests/test_simd_correctness tests/test_simd_correctness.c -lm -lpthread

# SIMD end-to-end loss validation (lm_head shape)
tests/test_simd_loss: tests/test_simd_loss.c notorch_simd.h
	$(CC) -O2 -mavx2 -mfma -DUSE_SIMD -I. -o tests/test_simd_loss tests/test_simd_loss.c -lm -lpthread

# Tail rectangles, padded strides and transpose modes at several thread counts.
tests/test_simd_tails: tests/test_simd_tails.c notorch_simd.h
	$(CC) -O2 -mavx2 -mfma -DUSE_SIMD -I. -o tests/test_simd_tails tests/test_simd_tails.c -lm -lpthread

.PHONY: test_simd_tails
test_simd_tails: tests/test_simd_tails
	@for threads in 1 2 4 8; do NT_SIMD_THREADS=$$threads ./tests/test_simd_tails --exact || exit $$?; done

# RRPRAM low-rank attention finite-difference grad check
tests/test_rrpram_lr: tests/test_rrpram_lr.c notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) $(CFLAGS) $(BLAS_FLAGS) -I. -o tests/test_rrpram_lr tests/test_rrpram_lr.c notorch.c -lm $(BLAS_LIBS)

test_simd: tests/test_simd_correctness tests/test_simd_loss test_simd_tails
	./tests/test_simd_correctness
	./tests/test_simd_loss

# SIMD vs OpenBLAS micro-benchmark at hot-path shapes
bench/bench_simd: bench/bench_simd.c notorch.c notorch.h notorch_simd.h $(CHUCK_HEADERS)
	$(CC) -O2 -mavx2 -mfma -DUSE_SIMD -I. -o bench/bench_simd bench/bench_simd.c notorch.c -lm -lpthread

bench/bench_simd_tails: bench/bench_simd_tails.c notorch.c notorch.h notorch_simd.h $(CHUCK_HEADERS)
	$(CC) -O2 -mavx2 -mfma -DUSE_SIMD -I. -o bench/bench_simd_tails bench/bench_simd_tails.c notorch.c -lm -lpthread

bench/bench_blas: bench/bench_simd.c notorch.c notorch.h $(CHUCK_HEADERS)
	$(CC) -O2 -mavx2 -mfma $(BLAS_FLAGS) -I. -o bench/bench_blas bench/bench_simd.c notorch.c -lm $(BLAS_LIBS)

bench: bench/bench_simd bench/bench_blas

# The dylib is on this list because it outlived three weeks of kernel changes
# and then won a link against the archive built minutes earlier: `-lnotorch`
# takes a shared library over a static one, so a stale libnotorch.dylib in the
# tree silently replaces libnotorch.a and the missing symbols read as an archive
# ordering problem. Anything this Makefile can produce, this target removes.
clean:
	rm -f train_chuck
	rm -f spa_text_body.so spa_text_body.dylib
	rm -f test_sentencepiece test_sentencepiece_faults test_sha256 sentencepiece.o sha256.o
	rm -f test_spa_agent_conditioned
	rm -f test_numerical_values
	rm -f test_sampling
	rm -f qwen35_vision_probe test_qwen35_vision smolvlm_vision_probe test_smolvlm_vision
	rm -f test_janus_prefix doe_experience doe_probe test_expert_vote test_replay_measure test_expert_recall test_media_replay test_expert_lineage test_media_experts test_expert_dream test_portable_spore test_expert_consolidation expert_fixtures pen7_to_gguf test_pen7 test_pen7_faults $(PEN7_FAULT_OBJ) test_penelope test_harness_emit test_harness_tokenizer test_parliament_values test_tanh_sgd
	rm -f test_spa_agent_repeated spa_agent_replicates
	rm -f test_spa_agent_future spa_agent_future spa_binding.o
	rm -f test_spa_agent test_spa_agent_state test_spa_agent_durability test_bitnet_ops spa_agent_demo spa_agent.o tests/spa_state_notorch.o tests/spa_durability_agent.o
	rm -f test_chuck_architect test_chuck_actions_edge test_chuck_architect_state test_chuck_architect_scenarios test_chuck_architect_future test_chuck_architect_conditioned test_chuck_architect_durability test_chuck_lived tests/chuck_durability_notorch.o chuck_architect_train chuck_architect_future
	rm -f notorch libnotorch.dylib libnotorch.so libnotorch_harness.a libnotorch_metal.a \
		$(HARNESS_LIB_OBJ) gguf_add_tokenizer test_qmatmul test_q4_0_regroup test_qmatvec test_residual test_gemma3 test_olmoe_doe test_smollm_tokenizer \
		notorch_test notorch_test_gpu notorch.o gguf.o pen7.o libnotorch.a notorch_cuda.o \
		infer_janus_nt infer_llama \
		train_q train_yent train_llama3_bpe train_llama3_char infer_llama3_bpe \
		train_dpo train_grpo train_distillation test_vision test_gguf test_gguf_write \
		tests/test_simd_correctness tests/test_simd_loss tests/test_simd_tails tests/test_rrpram_lr \
		bench/bench_simd bench/bench_simd_tails bench/bench_blas \
		test_cuda_decode bench_cuda_decode libnotorch_cuda.a harness/cuda_decode.o

help:
	@echo "notorch — neural networks in pure C"
	@echo "  make train_chuck        UTF-8 training with Chuck, full resume and generation"
	@echo ""
	@echo "  make                    Build and run tests with BLAS"
	@echo "  make cpu                Build tests without BLAS (portable)"
	@echo "  make gpu                Build tests with CUDA"
	@echo "  make lib                Build static library (libnotorch.a)"
	@echo ""
	@echo "  inference:"
	@echo "    make infer            Janus RRPRAM inference"
	@echo "    make gemma            Gemma-3 GGUF inference"
	@echo "    make llama            LLaMA/Qwen/SmolLM2 GGUF inference"
	@echo "    make infer_llama3_bpe LLaMA 3 BPE chat (vocab 2048)"
	@echo ""
	@echo "  training:"
	@echo "    make chuck_architect_train  Loss Architect on SimpleLLM / HeVLM"
	@echo "    make check_chuck_future    Measured future-credit and v1 state gates"
	@echo "    make check_chuck_conditioned  Conditioned credit and frozen-feedback gates"
	@echo "    make check_chuck_lived    Synchronous action/consequence and native-history gates"
	@echo "    make check_chuck_durability   Checkpoint syscall and directory-durability gates"
	@echo "    make check_chuck_scenarios  Chuck state, actions, locale and continuation gates"
	@echo "    make check_chuck_device_host  Chuck host/device mirror emulation"
	@echo "    make check_chuck_device_cuda  Chuck native CUDA gate (toolkit/device required)"
	@echo "    make train_q          PostGPT-Q 1.65M (char-level research)"
	@echo "    make train_yent       Yent 9.8M char-level"
	@echo "    make train_llama3_char LLaMA 3 char-level (GQA, ~9.5M)"
	@echo "    make train_llama3_bpe  LLaMA 3 BPE 2048 (MHA, ~15.7M)"
	@echo "    make train_dpo        DPO alignment"
	@echo "    make train_grpo       GRPO self-play RL"
	@echo "    make train_distillation  Knowledge distillation"
	@echo ""
	@echo "  make test               Build and run tests"
	@echo "  make clean              Remove build artifacts"
