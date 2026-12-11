# Architecture

tstt is a C99 inference engine for NVIDIA NeMo Conformer-CTC / FastConformer TDT/CTC and Cohere Transcribe 2
(`cohere_asr_v2`) speech models. It decodes a whole utterance (or chunk) at a time on the CPU, with no dependencies
beyond libc and libm.

```mermaid
flowchart LR
    A["16 kHz audio"] --> B["log-mel front end<br/>(80-bin NeMo or 128-bin Cohere)"]
    B --> C["subsampling<br/>×4 conv or ×8 depthwise"]
    C --> D["Conformer / FastConformer blocks<br/>int8 GEMMs, int8 attention"]
    D --> E{"decoder"}
    E -->|CTC| F["greedy CTC"]
    E -->|TDT| G["greedy TDT<br/>LSTM + joint"]
    E -->|cohere_asr_v2| I["4L GQA Transformer<br/>cross-attn + tied LM head"]
    F --> H["text"]
    G --> H
    I --> H
    W[("model.tstt<br/>memory-mapped")] -.-> C & D & E
```

## Source layout

```
src/tstt.h        public API: load / load_ex flags / transcribe / transcribe_chunked / language & mode / WAV helper
src/model.c       .tstt loader (mmap) with full validation, Conformer forward pass, greedy CTC and greedy TDT decoding
src/cohere.inc    Cohere Transcribe 2 (v3) loader, RoPE + QK-Norm + SwiGLU encoder, 4L GQA decoder (included when
                  -DTSTT_COHERE is set; omitted in the default WASM library builds, included in the
                  web/wasm/tstt-lib-cohere-*.wasm builds and the WASM CLI)
src/frontend.c    log-mel front ends: 80-bin NeMo and 128-bin Cohere Slaney (own real FFT)
src/kernels.c     every hot loop: f32 / f16 / int8 GEMM, activation quantization, LayerNorm, softmax, SiLU, GLU,
                  depthwise and subsampling convolutions, int4 unpack, LSTM cell; written once over simd.h and
                  compiled once per instruction set
src/kernels_arm64_sme.c  ARM64 SME `smopa` int8 GEMM with ZA packing (Apple M4+ / 64-byte SVL)
src/dispatch.c    picks a kernel table from the CPU's features at load; GEMM entry point (splits work over threads,
                  optional Accelerate sgemm)
src/threads.c     optional thread pool (pthreads; compiled out with -DTSTT_NO_THREADS)
src/simd.h        SIMD abstraction: NEON (+dotprod, +fp16) / AVX2+FMA (+AVX-VNNI) / WASM SIMD128 (+relaxed) / scalar
src/wav.c         RIFF/WAVE reader (16 kHz PCM16 or float32, mono or stereo)
cli/main.c        the `tstt` command line
tests/            kernel unit tests, loader / WAV robustness tests, thread determinism, tiny model generator,
                  GEMM microbenchmark (bench_gemm.c)
ref/              plain-PyTorch reference implementation (loads the .nemo weights strict=True), used by the GPTQ
                  quantizer and the parity tools
tools/            convert.py (.nemo -> .tstt), convert_cohere.py (HF cohere_asr_v2 -> .tstt v3), gptq.py,
                  add_rowsums.py, make_models.sh, bench.py, parity.py, tdt_parity.py, prep_librispeech.py,
                  transcribe.sh
wasm/             WebAssembly (WASI) build script and Node runner
demo/             live microphone demo: localhost page + Python server over ctypes
```

About 8,100 lines of C in `src/` and `cli/` (including ~1,250 lines for Cohere v3 in `src/cohere.inc`).

## One binary per architecture: runtime kernel dispatch

`src/kernels.c` is compiled several times, once per instruction set, and `src/dispatch.c` picks a table when a
model is loaded. The rest of the library is built for the architecture's baseline, so one binary runs on every CPU
of its architecture.

| Architecture | Kernel tables | Selected by |
|---|---|---|
| arm64 | `neon` (ARMv8.0), `neon+dotprod` (ARMv8.2 `sdot`), `neon+dotprod+fp16` (adds the f16 GEMM), `neon+dotprod+fp16+sme` (Apple M4+ / 64-byte SVL SME `smopa`; `TSTT_FLAG_NO_SME` in the library) | macOS `sysctlbyname`: `FEAT_DotProd` / `FEAT_FP16` / `FEAT_SME` + `SME_I8I32` + `sme_max_svl_b == 64`; Linux `getauxval(AT_HWCAP)` for dotprod/FP16 (no SME table yet) |
| x86-64 | `x86-64-base` (compiler SSE2), `avx2` (AVX2+FMA), `avx2+vnni` (+AVX-VNNI `vpdpbusd`) | `__builtin_cpu_supports("avx2")` / `("fma")`; AVX-VNNI from CPUID leaf 7 subleaf 1, EAX bit 4 |
| anything else | one table built with `$(SIMDFLAGS)` | – |

The `[tstt]` line on stderr names the table in use (`kernels=…`). `--baseline` ignores optional features.

## int8 kernels

Weights are int8 with one float scale per output row (per channel). Activations are quantized per row to int8 just
before each GEMM. Every table computes the integer dot products **exactly**, so the int8 GEMM output is the same on
every CPU.

- **NEON:** `sdot` (ARMv8.2) or `vmull`/`vpadal` (ARMv8.0). 4×4 register tiles; 3×8 / 2×8 / 1×16 tiles for the 1–3
  leftover rows.
- **ARM64 SME:** `smopa` in 32×32 ZA tiles with on-the-fly ZA horizontal/vertical transpose packing of the weight
  panel into 16-row `[K/4][16][4]` strips. `dispatch.c` pre-packs activations (`Xp`) once in parallel across threads.
  It uses the SME path only for per-channel int8 with `M > 16`, `N >= 8` and `K <= 4096`; at `M = 17..32` the GEMM must also be at
  least about 8M MACs. Smaller or grouped-int4 GEMMs stay on `sdot`, with bit-identical outputs.
- **x86 AVX2:** the "sign trick", Σ a·b = Σ |a|·(b·sign(a)), so the unsigned operand of `vpmaddubsw` is |a| ≤ 127
  and the pair sums never saturate. Requires that no operand is −128 (the quantizers and the converter clamp to ±127).
- **x86 AVX-VNNI:** the "offset trick". Activations go in as unsigned `x + 128` and the kernel subtracts
  128 · Σₖ w[n][k], using per-row weight sums: one `vpdpbusd` per 32 multiply-adds. The 3×4 tile needs all 16 ymm
  registers, so its inner loop is inline assembly (compilers spill the accumulators; `-DTSTT_NO_ASM` uses the
  intrinsic version). For large M the columns go in 64-wide panels so a panel's weights stay in L1. The row sums
  are computed at load, or read from the file if `tools/add_rowsums.py` stored them (load drops from ~8 ms to
  ~0.6 ms on the 110M model); stored sums are range-checked as untrusted input.
- **WASM relaxed SIMD:** `i32x4.relaxed_dot_i8x16_i7x16_add` with the sign trick, so the result does not depend on
  how the host lowers the instruction.

The float code around the GEMMs (front end, LayerNorm, softmax) uses FMA where the table has it, so int8 transcripts
can differ by a word between CPU families, at the same accuracy.

## Inference

- **Front end.** 80-bin log-mel (n_fft 512, window 400, hop 160, per-utterance normalization) for NeMo models, or
  128-bin constant-zero-padded Slaney log-mel for Cohere v3 models.
- **Subsampling.** Conformer `striding` (two 3×3 stride-2 convolutions, ×4) or FastConformer `dw_striding` (×8,
  depthwise + pointwise), computed in strips of 8 output frames (16 for Cohere) so the full-resolution feature map is
  never held.
- **Blocks.** NeMo: Macaron FFN, relative-position multi-head self-attention, convolution module (pointwise, GLU,
  depthwise, SiLU), FFN, LayerNorm, with int8 attention products and optional quantized position-row cache. Cohere v3:
  RMSNorm, Macaron SwiGLU FFNs, RoPE + QK-Norm self-attention, and depthwise convolution module. Several passes are
  fused: Q/K/V share one quantization, FFN linear1 → SiLU → quantize runs in strips, residual adds happen in the GEMM
  epilogue.
- **Decoding.** Greedy CTC, greedy TDT following NeMo (token and duration argmax per joint step; 4-frame batched joint
  GEMM when threaded), or Cohere's 4-layer GQA self-attention + MHA cross-attention Transformer decoder (offline-fused
  cross-KV projections, batched 6-token prompt prefill, tied LM head, UTF-8 byte-fallback reconstruction, CJK space
  handling).
- **Memory.** Weights are used in place from the memory map (int4 weights are unpacked to int8 on the heap at load).
  The work buffers are one arena per model/state, grown to the longest utterance seen; in Cohere v3, disjoint-lifetime
  regions (subsampling, encoder, and decoder buffers) overlay the same arena (`~12.5 MiB` at 10 s).

## Threads

`tstt_set_threads(m, n)` or `tstt -t N` (default 1). The pool is owned by the model; workers spin for ~0.1 ms after a
job, then sleep, so an idle model uses no CPU. Work is split only where every output is computed by the same code
whatever the split: GEMMs over (rows, column blocks of 16), attention over (head, 32-query block), elementwise work
over rows. **Results are bit-identical for any thread count**; `make test` checks every activation dump at `-t 1/2/3`
under ASan. Small GEMMs (under ~0.26 M multiply-adds) stay on the calling thread.

A model object must not be used from two threads at once; load one per caller thread.

## Errors and limits

- `tstt_load*` validates the whole file and returns NULL on any problem (see [MODELS.md](MODELS.md#validation)).
- `tstt_transcribe` returns −1 for a NULL model, `n_samples < 0` or above `TSTT_MAX_SAMPLES` (1 hour; 35 s per call for
  Cohere v3), NaN/Inf samples, or out of memory. Audio shorter than about 30 ms gives an empty transcript.
- **Long audio.** Encoder attention is O(T²). Use `tstt_transcribe_chunked` (or `--chunk` in the CLI) to split long
  recordings on low-energy pauses (default 30 s for Cohere, 20 s for NeMo) and run chunks in parallel when threads are
  available.

## Load options

`tstt_load_ex(path, flags)`, or the CLI flags. The defaults are the fastest measured configuration; most flags exist
for A/B measurements.

| Flag | CLI | Effect |
|---|---|---|
| `TSTT_FLAG_CTC` | `--ctc` | files with a TDT head: decode with the CTC head instead |
| `TSTT_FLAG_BASELINE_KERNELS` | `--baseline` | ignore optional CPU features (no `sdot`, no AVX2) |
| `TSTT_FLAG_NO_VNNI` | `--no-vnni` | x86: use the AVX2 table even when the CPU has AVX-VNNI |
| `TSTT_FLAG_NO_FP16` | `--no-fp16` | arm64: no f16 GEMM; f16 weights are widened to f32 at load |
| `TSTT_FLAG_F32_ATTENTION` | `--attn-f32` | quantized models: keep the attention products in fp32 |
| `TSTT_FLAG_Q4_GROUPED` | `--q4-grouped` | keep int4 weights on the grouped-scale kernel instead of requantizing to per-channel int8 |
| `TSTT_FLAG_DEQUANT` | `--dequant` | dequantize weights to fp32 at load (for the Accelerate build) |
| `TSTT_FLAG_NO_POS_CACHE` | `--no-pos-cache` | recompute the attention position rows every utterance (saves ~7 MiB, ~5% slower) |
| `TSTT_FLAG_FAST_LSTM` | `--fast-lstm` | TDT: vectorized LSTM sigmoid/tanh (faster decoding; not bit-exact, off by default) |
| `TSTT_FLAG_NO_FILE_ROWSUMS` | `--no-file-rowsums` | x86 AVX-VNNI: ignore row sums stored in the file |
| `tstt_set_threads(m, n)` | `-t N` | N threads; same results for any N |
| `tstt_set_language(m, code)` | `--lang CODE` | Cohere v3: two-letter ISO code (`en`, `fr`, `ja`, ...) or `auto` (default) |
| `tstt_set_mode(m, mode)` | `--clean` / `--verbatim` | Cohere v3: clean (default) or verbatim transcript mode |
| `tstt_transcribe_chunked(...)` | `--chunk [--chunk-s SEC]` | split long recordings at low-energy pauses (default 30 s Cohere, 20 s NeMo) |

## Build targets

```sh
make                 # build/libtstt.a, build/tstt (runtime-dispatched SIMD), build/tstt-scalar (portable reference)
make test            # kernel unit tests on every table + loader/WAV robustness, plain and under ASan + UBSan
make shared          # build/libtstt.dylib (macOS) or build/libtstt.so, for FFI users such as demo/
make wasm            # wasm/tstt-simd128.wasm + wasm/tstt-relaxed.wasm (WASI); see WASM.md
make test-wasm       # kernel unit tests of both WASM builds, in Node
make test-x86        # Apple Silicon only: x86-64 kernel tests under Rosetta 2 (baseline and AVX2 tables)
make accelerate      # Apple only, optional: build/tstt-accel, fp32 GEMM through Accelerate's cblas_sgemm
make build/bench_gemm   # GEMM throughput by number of rows: build/bench_gemm [-t threads] [-b] [-n] [-l]
```

Other builds:

- **Plain C99, any CPU:** `cc -O2 -std=c99 -DTSTT_SCALAR -DTSTT_COHERE cli/main.c src/*.c -lm`
- **Without Cohere v3 (minimal NeMo-only build):** `make COHERE_DEF=`
- **Profiling:** add `-DTSTT_PROFILE` to print per-stage timings at exit.
- **No threads:** `-DTSTT_NO_THREADS`.

`-O3` is the default because at `-O2` GCC leaves the scalar loops of the baseline-ISA library code unvectorized
(about 17% slower on x86). Results do not change: `-std=c99` keeps GCC from contracting `a*b+c` into FMA, and no
`-march` flag is added, so the binary stays portable.

## Correctness checks

- **Reference parity.** `ref/conformer_ref.py` is an independent plain-PyTorch implementation that loads the NeMo
  checkpoint with `strict=True`. `tools/parity.py` compares the C engine against it layer by layer;
  `tools/tdt_parity.py` does the same for TDT decoding. fp32 transcripts of the 13M model are identical to the
  reference on all 5,559 LibriSpeech test utterances.
- **Kernel tests** (`tests/test_kernels.c`): every kernel of every table against a naive reference, including batch
  size and column-split invariance.
- **Robustness** (`tests/test_loader.c`, `tests/run_tests.sh`): a crafted malformed-file corpus and ~1,000 random
  header/directory mutations per model, WAV edge cases, thread determinism, stored row-sum checks, all under
  AddressSanitizer + UndefinedBehaviorSanitizer.
