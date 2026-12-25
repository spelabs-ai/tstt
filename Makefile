# tstt build.
#   make             build/tstt (runtime-dispatched SIMD build) and build/tstt-scalar (portable scalar reference)
#                    On macOS with Apple silicon the Whisper encoder attention goes through Accelerate (a system framework):
#                    checked at load against the built-in kernel, same transcripts. ACCELERATE=0 builds without it.
#   make test        kernel unit tests (every kernel table vs a naive reference), loader/WAV robustness tests, the
#                    `tstt serve` protocol tests (SHA-1/base64/HTTP/WebSocket/JSON units + fuzzing, a live server
#                    attacked with malformed traffic, segmenter parity with demo/segmenter.py when numpy is there),
#                    and the same under AddressSanitizer + UndefinedBehaviorSanitizer
#   make release     dist/: release binaries for this OS (tools/release.sh does every platform)
#   make test-x86    (Apple Silicon) kernel tests of the x86-64 build (AVX2 + baseline tables) under Rosetta 2
#   make shared      build/libtstt.dylib (macOS) or build/libtstt.so (elsewhere), same code as libtstt.a, for FFI
#                    users such as demo/ (Python ctypes). Not part of `all`.
#   make wasm        wasm/tstt-simd128.wasm + wasm/tstt-relaxed.wasm (WASI; run with node wasm/tstt.mjs), and the
#                    browser library builds web/wasm/tstt-lib-{simd128,relaxed}[-mt].wasm (the web app, docs/WEB.md)
#                    plus their Cohere variants web/wasm/tstt-lib-cohere-*.wasm (loaded only for the Best model)
#   make test-wasm   the kernel unit tests of both WASM builds, in Node
#   make test-web    web app: WASM library (one thread and threaded) vs WASM CLI vs native, segmenter port (Node; also
#                    the Accurate model if models/accurate.q8.tstt exists, and the Best model on the Cohere builds if
#                    models/cohere_nano.q4.tstt exists), then headless Chrome (Playwright; use PYTHON=.venv/bin/python)
#   make build/bench_gemm   GEMM GMAC/s by number of rows M (build/bench_gemm [-t N] [-b] [-n])
#
# Kernel dispatch: src/kernels.c is compiled once per instruction set and src/dispatch.c picks a table at load from
# the CPU features, so one binary runs everywhere on its architecture:
#   arm64  : tstt_kernels_neon (ARMv8.0) + tstt_kernels_dotprod (ARMv8.2 sdot) + tstt_kernels_fp16 (sdot + FP16
#            arithmetic: f16 GEMM); everything else built for ARMv8.0
#   x86-64 : tstt_kernels_base (SSE2) + tstt_kernels_avx2 (AVX2+FMA) + tstt_kernels_vnni (+AVX-VNNI) +
#            tstt_kernels_avx512 (AVX-512+VNNI); the last two add only their GEMMs to the AVX2 table
#   other  : one table built with $(SIMDFLAGS)
# -O3 (not -O2): at -O2 GCC vectorizes only with its "very cheap" cost model (no alias versioning) and does not unroll,
# which leaves the scalar loops of the baseline-ISA library (model.c, frontend.c) scalar; measured 0.0184 -> 0.0153 RTF on an x86-64 desktop. It does not change results: -std=c99 keeps GCC from
# contracting a*b+c into FMA, and no -march flag is added, so the binary stays portable (kernels are dispatched).
CC      ?= cc
CFLAGS  ?= -O3 -std=c99 -Wall -Wextra -Wno-unused-function
ARCH    ?= $(shell uname -m)
OS      := $(shell uname -s)
PYTHON  ?= python3
LIBS    ?= -lm -pthread
# The SIMD kernel tables are written with intrinsics and say themselves which loops to unroll: at -O3 GCC only adds vectorized
# and peeled copies of their scalar tails (30 KB on x86-64, no faster).
KOPT    := -O2 -fno-tree-vectorize
X86_avx2   := $(KOPT) -mavx2 -mfma
X86_vnni   := $(X86_avx2) -mavxvnni
X86_avx512 := $(X86_avx2) -mavx512f -mavx512dq -mavx512bw -mavx512vl -mavx512vnni
KEXTRA_x86 := -DTSTT_EMIT_X86_VNNI_TABLE
SAN     := -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -g
# ASan's fake stack (detect_stack_use_after_return, on by default from GCC 13) aligns frames to 32 bytes, while GCC gives local
# arrays 64 when it zeroes them with AVX-512 stores: a crash in the sanitizer build only (GCC bug 110027)
ASAN_RUN := detect_stack_use_after_return=0

ifneq (,$(filter $(ARCH),arm64 aarch64))
  BASEFLAGS ?= -march=armv8-a
  DISPATCH  := -DTSTT_DISPATCH_ARM64
  KVARIANTS := neon dotprod fp16
  KFLAGS_neon    := $(KOPT) -march=armv8-a -DTSTT_NO_DOTPROD
  KFLAGS_dotprod := $(KOPT) -march=armv8.2-a+dotprod
  KFLAGS_fp16    := $(KOPT) -march=armv8.2-a+dotprod+fp16
  KSRC_neon      := src/kernels.c
  KSRC_dotprod   := src/kernels_arm64_sdot.c
  KSRC_fp16      := src/kernels_arm64_fp16.c
  KEXTRA_neon    := -DTSTT_EMIT_ARM64_TABLES
else ifeq ($(ARCH),x86_64)
  BASEFLAGS ?=
  DISPATCH  := -DTSTT_DISPATCH_X86
  KVARIANTS := base avx2 vnni avx512
  KFLAGS_base   := $(KOPT)
  KFLAGS_avx2   := $(X86_avx2)
  KFLAGS_vnni   := $(X86_vnni)
  KFLAGS_avx512 := $(X86_avx512)
  KSRC_base     := src/kernels.c
  KSRC_avx2     := src/kernels.c
  KSRC_vnni     := src/kernels_x86_vnni.c
  KSRC_avx512   := src/kernels_x86_avx512.c
  KEXTRA_avx2   := $(KEXTRA_x86)
else
  BASEFLAGS ?= $(SIMDFLAGS)
  DISPATCH  :=
  KVARIANTS := default
  KFLAGS_default := $(SIMDFLAGS)
  KSRC_default   := src/kernels.c
endif
# Accelerate: only for a macOS arm64 target (cross builds for Linux pass ARCH=aarch64)
ifeq ($(OS)-$(ARCH),Darwin-arm64)
  ACCELERATE ?= 1
endif
ifeq ($(ACCELERATE),1)
  DISPATCH += -DTSTT_ACCELERATE
  LIBS     += -framework Accelerate
endif

KSRC_scalar := src/kernels.c
SRC_COMMON = src/frontend.c src/model.c src/wav.c src/dispatch.c src/threads.c
# `tstt serve` (the local app for the web app): HTTP + WebSocket server, segmenter. POSIX only (not in WASM builds).
SERVE_SRC  = cli/serve.c cli/ws.c cli/segmenter.c
SERVE_HDRS = cli/ws.h cli/segmenter.h
VERSION   ?= $(shell git describe --tags --match 'v[0-9]*' --always --dirty 2>/dev/null || echo dev)
VERFLAG    = -DTSTT_VERSION='"$(VERSION)"'
HDRS       = src/*.h src/*.inc
COHERE_DEF ?= -DTSTT_COHERE
WHISPER_DEF ?= -DTSTT_WHISPER
LIBOBJ     = $(patsubst src/%.c,build/%.o,$(SRC_COMMON)) $(foreach v,$(KVARIANTS),build/kernels_$(v).o)
KNAME      = $(if $(filter default,$(1)),,-DTSTT_KNAME=tstt_kernels_$(1))

all: build/tstt build/tstt-scalar

build/%.o: src/%.c $(HDRS) | build
	$(CC) $(CFLAGS) $(BASEFLAGS) $(DISPATCH) $(COHERE_DEF) $(WHISPER_DEF) -c $< -o $@

build/kernels_%.o: src/kernels*.c $(HDRS) | build
	$(CC) $(CFLAGS) $(WHISPER_DEF) $(KFLAGS_$*) $(KEXTRA_$*) $(call KNAME,$*) -c $(KSRC_$*) -o $@

build/libtstt.a: $(LIBOBJ)
	@rm -f $@
	$(AR) rcs $@ $^

build/tstt: cli/main.c $(SERVE_SRC) $(SERVE_HDRS) build/libtstt.a
	$(CC) $(CFLAGS) $(BASEFLAGS) $(VERFLAG) cli/main.c $(SERVE_SRC) build/libtstt.a $(LIBS) -o $@

# shared library. Darwin: the static objects are already position-independent (always PIC on macOS), so reuse them.
# Elsewhere: separate -fPIC objects in build/pic/ so the static/CLI build keeps its flags.
ifeq ($(OS),Darwin)
SHLIB = build/libtstt.dylib
$(SHLIB): $(LIBOBJ)
	$(CC) $(CFLAGS) -dynamiclib -install_name @rpath/libtstt.dylib $^ $(LIBS) -o $@
else
SHLIB = build/libtstt.so
PICOBJ = $(patsubst build/%,build/pic/%,$(LIBOBJ))
build/pic/kernels_%.o: src/kernels*.c $(HDRS)
	@mkdir -p build/pic
	$(CC) $(CFLAGS) -fPIC $(WHISPER_DEF) $(KFLAGS_$*) $(KEXTRA_$*) $(call KNAME,$*) -c $(KSRC_$*) -o $@
build/pic/%.o: src/%.c $(HDRS)
	@mkdir -p build/pic
	$(CC) $(CFLAGS) -fPIC $(BASEFLAGS) $(DISPATCH) $(COHERE_DEF) $(WHISPER_DEF) -c $< -o $@
$(SHLIB): $(PICOBJ)
	$(CC) $(CFLAGS) -shared $^ $(LIBS) -o $@
endif
shared: $(SHLIB)

# scalar reference build (no SIMD intrinsics, no dispatch)
ifneq (,$(findstring clang,$(shell $(CC) --version 2>/dev/null)))
  SCALARFLAGS ?= -fno-vectorize -fno-slp-vectorize
else
  SCALARFLAGS ?= -fno-tree-vectorize
endif
build/tstt-scalar: cli/main.c src/*.c $(HDRS) | build
	$(CC) $(CFLAGS) -DTSTT_SCALAR -DTSTT_NO_SERVE $(COHERE_DEF) $(WHISPER_DEF) $(SCALARFLAGS) cli/main.c $(SRC_COMMON) src/kernels.c -lm -o $@
scalar: build/tstt-scalar

# ------------------------------------------------------------------ tests
KFLAGS_scalar := -DTSTT_SCALAR
TEST_KOBJ = $(foreach v,$(KVARIANTS) scalar,build/kernels_$(v).o)
ASAN_LIB  = $(patsubst build/%,build/asan/%,$(LIBOBJ))
ASAN_KOBJ = $(patsubst build/%,build/asan/%,$(TEST_KOBJ))

build/test_kernels: tests/test_kernels.c $(TEST_KOBJ) build/dispatch.o build/threads.o | build
	$(CC) $(CFLAGS) $(BASEFLAGS) $^ $(LIBS) -o $@
build/test_loader: tests/test_loader.c build/libtstt.a | build
	$(CC) $(CFLAGS) $(BASEFLAGS) $^ $(LIBS) -o $@
build/test_serve: tests/test_serve.c cli/ws.c cli/segmenter.c $(SERVE_HDRS) | build
	$(CC) $(CFLAGS) tests/test_serve.c cli/ws.c cli/segmenter.c -lm -o $@
build/bench_gemm: tests/bench_gemm.c build/libtstt.a | build
	$(CC) $(CFLAGS) $(BASEFLAGS) -DTSTT_BENCH_THREADS $^ $(LIBS) -o $@

# sanitizer builds: everything compiled with ASan + UBSan, abort on the first report
build/asan/kernels_%.o: src/kernels*.c $(HDRS)
	@mkdir -p build/asan
	$(CC) $(CFLAGS) $(SAN) $(WHISPER_DEF) $(KFLAGS_$*) $(KEXTRA_$*) $(call KNAME,$*) -c $(KSRC_$*) -o $@
build/asan/%.o: src/%.c $(HDRS)
	@mkdir -p build/asan
	$(CC) $(CFLAGS) $(SAN) $(BASEFLAGS) $(DISPATCH) $(COHERE_DEF) $(WHISPER_DEF) -c $< -o $@
build/asan/tstt: cli/main.c $(SERVE_SRC) $(SERVE_HDRS) $(ASAN_LIB)
	$(CC) $(CFLAGS) $(SAN) $(BASEFLAGS) cli/main.c $(SERVE_SRC) $(ASAN_LIB) $(LIBS) -o $@
build/asan/test_serve: tests/test_serve.c cli/ws.c cli/segmenter.c $(SERVE_HDRS)
	@mkdir -p build/asan
	$(CC) $(CFLAGS) $(SAN) tests/test_serve.c cli/ws.c cli/segmenter.c -lm -o $@
build/asan/test_loader: tests/test_loader.c $(ASAN_LIB)
	$(CC) $(CFLAGS) $(SAN) $(BASEFLAGS) $^ $(LIBS) -o $@
build/asan/test_kernels: tests/test_kernels.c $(ASAN_KOBJ) build/asan/dispatch.o build/asan/threads.o
	$(CC) $(CFLAGS) $(SAN) $(BASEFLAGS) $^ $(LIBS) -o $@

test: build/tstt build/test_kernels build/test_loader build/asan/tstt build/asan/test_loader build/asan/test_kernels \
      build/test_serve build/asan/test_serve
	./build/test_kernels
	ASAN_OPTIONS=$(ASAN_RUN) ./build/asan/test_kernels
	./build/test_serve
	ASAN_OPTIONS=$(ASAN_RUN):detect_leaks=0 ./build/asan/test_serve --fuzz 50000
	PYTHON=$(PYTHON) sh tests/run_tests.sh

# release binaries for this machine's OS/arch into dist/ (see tools/release.sh for all platforms)
release:
	sh tools/release.sh native

# x86-64 kernel tests under Rosetta 2 (Apple Silicon only). Rosetta hides AVX unless ROSETTA_ADVERTISE_AVX=1, so the
# first run checks the no-AVX2 fallback dispatch and the second the AVX2 table.
test-x86: tests/test_kernels.c src/*.c $(HDRS)
	mkdir -p build/x86
	cc -arch x86_64 $(CFLAGS) $(X86_avx2) $(KEXTRA_x86) -c src/kernels.c -o build/x86/kernels_avx2.o
	cc -arch x86_64 $(CFLAGS) $(X86_vnni) -c src/kernels_x86_vnni.c -o build/x86/kernels_vnni.o
	cc -arch x86_64 $(CFLAGS) $(X86_avx512) -c src/kernels_x86_avx512.c -o build/x86/kernels_avx512.o
	cc -arch x86_64 $(CFLAGS) $(KOPT) -DTSTT_KNAME=tstt_kernels_base -c src/kernels.c -o build/x86/kernels_base.o
	cc -arch x86_64 $(CFLAGS) -DTSTT_SCALAR -DTSTT_KNAME=tstt_kernels_scalar -c src/kernels.c -o build/x86/kernels_scalar.o
	cc -arch x86_64 $(CFLAGS) -DTSTT_DISPATCH_X86 -c src/dispatch.c -o build/x86/dispatch.o
	cc -arch x86_64 $(CFLAGS) -c src/threads.c -o build/x86/threads.o
	cc -arch x86_64 $(CFLAGS) tests/test_kernels.c build/x86/kernels_*.o build/x86/dispatch.o build/x86/threads.o $(LIBS) -o build/x86/test_kernels
	./build/x86/test_kernels
	ROSETTA_ADVERTISE_AVX=1 ./build/x86/test_kernels

# WebAssembly (WASI): full engine, kernel tests and GEMM benchmark, SIMD128 and relaxed-SIMD variants (wasm/build.sh)
wasm:
	sh wasm/build.sh
test-wasm: wasm
	node --no-warnings wasm/tstt.mjs --wasm build/wasm/test_kernels-simd128.wasm
	node --no-warnings wasm/tstt.mjs --wasm build/wasm/test_kernels-relaxed.wasm

test-web: wasm build/tstt shared
	node demo/tests/test_resampler.mjs
	$(PYTHON) web/tests/test_parity.py
	if [ -e models/accurate.q8.tstt ]; then $(PYTHON) web/tests/test_parity.py --model models/accurate.q8.tstt --files 40; fi
	if [ -e models/cohere_nano.q4.tstt ]; then $(PYTHON) web/tests/test_parity.py --model models/cohere_nano.q4.tstt --files 6; fi
	$(PYTHON) web/tests/test_web.py
	$(PYTHON) web/tests/test_web_best.py

build:
	mkdir -p build

clean:
	rm -rf build

.PHONY: all scalar shared test test-x86 wasm test-wasm test-web release clean
