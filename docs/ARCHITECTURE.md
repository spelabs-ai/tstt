# Architecture

tstt is a C99 inference engine for NVIDIA NeMo Conformer-CTC / FastConformer TDT/CTC, Cohere Transcribe 2
(`cohere_asr_v2`) and OpenAI Whisper speech models. It decodes a whole utterance (or chunk) at a time on the CPU, with no dependencies
beyond libc and libm.

```mermaid
flowchart LR
    A["16 kHz audio"] --> B["log-mel front end<br/>(80/128-bin NeMo or 128-bin Cohere)"]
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
src/whisper.inc   OpenAI Whisper (v4) loader, encoder, decoder and greedy decoding rules (included when -DTSTT_WHISPER is
                  set: native builds; not in any WASM build yet)
src/seq2seq.inc   helpers shared by the two encoder-decoder models: tied embedding lookup, strict UTF-8 output
src/frontend.c    log-mel front ends: 80/128-bin NeMo, 128-bin Cohere Slaney, 80/128-bin Whisper (own real FFTs)
src/kernels.c     every hot loop: f32 / f16 / int8 GEMM, activation quantization, LayerNorm, softmax, SiLU, GLU,
                  depthwise and subsampling convolutions, int4 unpack, LSTM cell; written once over simd.h and
                  compiled once per instruction set. Shared parts: kernels_panel.inc (GELU, the packed attention
                  GEMMs), kernels_x86.inc (x86 f32 and int8 GEMM tiles for 256 and 512 bits)
src/kernels_*.c   what one instruction set adds to a table: arm64 sdot and f16 GEMMs, x86 AVX-VNNI and AVX-512
src/dispatch.c    picks a kernel table from the CPU's features at load; GEMM entry point (splits work over threads);
                  on macOS arm64 the Whisper encoder attention through Accelerate
src/threads.c     optional thread pool (pthreads; compiled out with -DTSTT_NO_THREADS)
src/simd.h        SIMD abstraction: NEON (+dotprod, +fp16) / AVX2+FMA / SSE2 / WASM SIMD128 (+relaxed) / scalar; `vf` has 4
                  float lanes everywhere, `vp` is the widest vector of the table (4, 8 or 16)
src/wav.c         RIFF/WAVE reader (16 kHz PCM16 or float32, mono or stereo)
cli/main.c        the `tstt` command line
tests/            kernel unit tests, loader / WAV robustness tests, thread determinism, tiny model generator,
                  GEMM microbenchmark (bench_gemm.c)
ref/              plain-PyTorch reference implementation (loads the .nemo weights strict=True), used by the GPTQ
                  quantizer and the parity tools
tools/            convert.py (.nemo -> .tstt), convert_cohere.py (HF cohere_asr_v2 -> .tstt v3),
                  convert_whisper.py (HF whisper -> .tstt v4), gptq.py, add_rowsums.py, make_models.sh, bench.py,
                  parity.py, tdt_parity.py, parity_whisper.py, prep_librispeech.py, transcribe.sh
wasm/             WebAssembly (WASI) build script and Node runner
demo/             live microphone demo: localhost page + Python server over ctypes
```

About 9,800 lines of C in `src/` and `cli/` (including ~1,100 for Cohere v3 in `src/cohere.inc` and ~1,200 for Whisper in
`src/whisper.inc`).

## One binary per architecture: runtime kernel dispatch

`src/kernels.c` is compiled several times, once per instruction set, and `src/dispatch.c` picks a table when a
model is loaded. The rest of the library is built for the architecture's baseline, so one binary runs on every CPU
of its architecture.

| Architecture | Kernel tables | Selected by |
|---|---|---|
| arm64 | `neon` (ARMv8.0), `neon+dotprod` (ARMv8.2 `sdot`), `neon+dotprod+fp16` (adds the f16 GEMM) | `sysctlbyname("hw.optional.arm.FEAT_DotProd")` / `FEAT_FP16` on macOS, `getauxval(AT_HWCAP)` on Linux |
| x86-64 | `x86-64-base` (SSE2), `avx2` (AVX2+FMA), `avx2+vnni` (+AVX-VNNI `vpdpbusd`), `avx512+vnni` (AVX-512 F, DQ, BW, VL, VNNI) | CPUID and XGETBV (`src/dispatch.c`) |
| anything else | one table built with `$(SIMDFLAGS)` | – |

Tables of one architecture share kernels: the AVX-VNNI table is the AVX2 one with another int8 GEMM, and the AVX-512 one
replaces only what is measurably faster on 512 bits (int8 and f32 GEMMs, the packed attention GEMMs, GELU). The SIMD
objects are built with `-O2` and without the auto-vectorizer: they use intrinsics and mark the loops to unroll, and at `-O3`
GCC adds 30 KB of vectorized copies of scalar tail loops.

The `[tstt]` line on stderr names the table in use (`kernels=…`). `--baseline` ignores optional features.

## int8 kernels

Weights are int8 with one float scale per output row (per channel). Activations are quantized per row to int8 just
before each GEMM. Every table computes the integer dot products **exactly**, so the int8 GEMM output is the same on
every CPU.

- **NEON:** `sdot` (ARMv8.2) or `vmull`/`vpadal` (ARMv8.0). 4×4 register tiles; 3×8 / 2×8 / 1×16 tiles for the 1–3
  leftover rows.
- **x86 AVX2:** the "sign trick", Σ a·b = Σ |a|·(b·sign(a)), so the unsigned operand of `vpmaddubsw` is |a| ≤ 127
  and the pair sums never saturate. Requires that no operand is −128 (the quantizers and the converter clamp to ±127).
- **x86 SSE2:** operands widened to 16 bits, `pmaddwd`. 2×4 and 1×8 tiles.
- **x86 AVX-VNNI and AVX-512:** the "offset trick". Activations go in as unsigned `x + 128` and the kernel subtracts
  128 · Σₖ w[n][k], using per-row weight sums: one `vpdpbusd` per 32 or 64 multiply-adds. One tile template
  (`kernels_x86.inc`) gives both: 3×4 on 16 ymm registers, 6×4 on 32 zmm registers, with a masked load for the last
  K % 64 bytes. These tiles use every register, so `vpdpbusd` is a one-instruction `asm` that ties the accumulator to its
  register; with the intrinsic, compilers spill (`-DTSTT_NO_ASM` uses it). For large M the columns go in 64-wide panels so
  a panel's weights stay in L1. The row sums
  are computed at load, or read from the file if `tools/add_rowsums.py` stored them (load drops from ~8 ms to
  ~0.6 ms on the 110M model); stored sums are range-checked as untrusted input.
- **WASM relaxed SIMD:** `i32x4.relaxed_dot_i8x16_i7x16_add` with the sign trick, so the result does not depend on
  how the host lowers the instruction.

The float code around the GEMMs (front end, LayerNorm, softmax) uses FMA where the table has it, so int8 transcripts
can differ by a word between CPU families, at the same accuracy.

## Inference

- **Front end.** 80- or 128-bin log-mel (n_fft 512, window 400, hop 160, reflect padding, per-utterance normalization)
  for NeMo models, as NeMo 2.4 and earlier compute it (NeMo 2.5 moved to zero padding and one frame fewer), or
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
  GEMM when threaded; a prediction LSTM of up to 4 layers), or Cohere's 4-layer GQA self-attention + MHA cross-attention Transformer decoder (offline-fused
  cross-KV projections, batched 6-token prompt prefill, tied LM head, UTF-8 byte-fallback reconstruction, CJK space
  handling). Cohere decoding adds a punctuation guard: after 96 tokens with no punctuation (or a stop after 24), it
  rewinds to the step in that run where a mark scored best, emits it there and decodes on, which pulls the model out of
  its unpunctuated lowercase style. It never fires on normal speech; `--no-style-guard` turns it off.
- **Memory.** Weights are used in place from the memory map (int4 weights are unpacked to int8 on the heap at load).
  The work buffers are one arena per model/state, grown to the longest utterance seen; in Cohere v3, disjoint-lifetime
  regions (subsampling, encoder, and decoder buffers) overlay the same arena (`~12.5 MiB` at 10 s).

### Whisper

`src/whisper.inc` runs `openai/whisper-*` checkpoints (converted with `tools/convert_whisper.py`) and follows
openai-whisper's greedy decoding: temperature 0, no timestamps.

- **Front end.** 400-point periodic Hann window and a 400-point DFT (a 200-point complex Stockham FFT, 4·5·5·2), Slaney
  mel, `log10`, clamp to 8 decades below the window's maximum. Frames that hold only padding are filled with their
  constant value.
- **Window.** The encoder always sees 30 s, padded with silence: the model was trained that way, and with less padding it
  repeats itself after the end of the speech. A 5 s clip therefore costs as much as a 30 s one. Longer audio goes through
  `tstt_transcribe_chunked` with chunks of at most 30 s.
- **Encoder.** Two 1-D convolutions as GEMMs over gathered rows, exact (erf) GELU, pre-LN blocks. The attention products are
  f32 on a packed kernel (`gemm_packed`: 16-column panels, no horizontal sums). Only the keys and values need every frame, so
  a layer is two parallel passes over strips of 48 frames (one per thread, up to 768, from d = 1024 on, where the weights no longer stay in
  the L3 cache between strips): keys and values, then everything else (query, attention output,
  MLP) with the strip updated in place. The encoder holds three [T][d] maps (x, K, V) and a small strip buffer per thread.
  On macOS arm64 both products go through Accelerate's `cblas_sgemm` (`tstt_attend_blas`), which runs on the matrix unit of
  Apple CPUs: about 9 times faster on one M2 core and 3 times on four, which share the unit. Accelerate sums each output in
  ascending order with fused multiply-adds, as `gemm_packed` does, so the transcripts are the same. Apple does not promise
  that order, so `tstt_attend_pick` checks it at load (about 0.5 ms) and keeps `gemm_packed` if any bit differs. Only this
  attention uses Accelerate: other f32 GEMMs through it summed in another order and changed transcripts.
- **Decoder.** Cross-attention keys and values are computed and packed once per window. With int8 weights they are kept as the
  GEMM's exact integer sums (`tstt_ipack_t`: 16 bits per value, and 8 more for the few vectors of 16 that need them), and the
  attention kernel rebuilds the floats on the fly, bit for bit: about 2.3 bytes per value instead of 4 (61 MiB instead of 106
  for small), and as much less to read from memory per token. The self-attention cache has the same form, in slabs of 16
  tokens, so only the memory a transcript reaches is touched. The prompt goes
  in one batch. The logits of its first row give the no-speech probability and, with `--lang auto`, the language.
- **Long audio.** Windows are encoded one after the other, each on all threads, so there is one encoder in memory whatever the
  thread count. Then 2 windows (f32 weights with several threads: up to 4, as many as fit in 220 MiB of cross-attention cache)
  are decoded as one batch, one token each per step, so the decoder weights are read from memory once per step for all of
  them. Windows of similar length go together, so that they finish at about the same step.
- **Rules.** `suppress_tokens` and `begin_suppress_tokens` from the checkpoint, timestamp tokens masked, at most 224
  tokens, and OpenAI's silence rule (no-speech probability above 0.6 and average log-probability at or below −1 give an
  empty transcript). One addition: decoding stops when the last tokens are 24 equal ones or 8 rounds of a phrase of 2 to 16
  tokens, and one round is kept. openai-whisper runs such loops to the token cap.
- **Not implemented:** beam search, temperature fallback, timestamps, initial prompt. whisper.cpp's command line uses beam
  search and fallback by default, so its text can differ.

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
  recordings on low-energy pauses (default 30 s for Cohere and Whisper, 20 s for NeMo) and run chunks in parallel when threads are
  available (Whisper: see above). It applies the `TSTT_MAX_SAMPLES` cap only to each window, not to the whole input, so memory and compute grow
  linearly with length.

## Load options

`tstt_load_ex(path, flags)`, or the CLI flags. The defaults are the fastest measured configuration; most flags exist
for A/B measurements.

| Flag | CLI | Effect |
|---|---|---|
| `TSTT_FLAG_CTC` | `--ctc` | files with a TDT head: decode with the CTC head instead |
| `TSTT_FLAG_BASELINE_KERNELS` | `--baseline` | ignore optional CPU features (no `sdot`, only SSE2) |
| `TSTT_FLAG_NO_VNNI` | `--no-vnni` | x86: use the AVX2 table even when the CPU has AVX-VNNI or AVX-512 |
| `TSTT_FLAG_NO_FP16` | `--no-fp16` | arm64: no f16 GEMM; f16 weights are widened to f32 at load |
| `TSTT_FLAG_F32_ATTENTION` | `--attn-f32` | quantized models: keep the attention products in fp32 |
| `TSTT_FLAG_Q4_GROUPED` | `--q4-grouped` | keep int4 weights on the grouped-scale kernel instead of requantizing to per-channel int8 |
| `TSTT_FLAG_DEQUANT` | `--dequant` | dequantize weights to fp32 at load (slower than int8; for checks) |
| `TSTT_FLAG_NO_POS_CACHE` | `--no-pos-cache` | recompute the attention position rows every utterance (saves ~7 MiB, ~5% slower) |
| `TSTT_FLAG_FAST_LSTM` | `--fast-lstm` | TDT: vectorized LSTM sigmoid/tanh (faster decoding; not bit-exact, off by default) |
| `TSTT_FLAG_NO_FILE_ROWSUMS` | `--no-file-rowsums` | x86 AVX-VNNI / AVX-512: ignore row sums stored in the file |
| `TSTT_FLAG_NO_STYLE_GUARD` | `--no-style-guard` | Cohere v3: turn off the punctuation guard and keep the reference greedy output |
| `tstt_set_threads(m, n)` | `-t N` | N threads; same results for any N |
| `tstt_set_language(m, code)` | `--lang CODE` | Cohere v3, Whisper: ISO code (`en`, `fr`, `ja`, ...) or `auto` (default) |
| `tstt_set_task(m, task)` | `--task TASK` | Whisper: `transcribe` (default) or `translate` (to English) |
| `tstt_set_mode(m, mode)` | `--clean` / `--verbatim` | Cohere v3: clean (default) or verbatim transcript mode |
| `tstt_transcribe_chunked(...)` | `--chunk [--chunk-s SEC]` | split long recordings at low-energy pauses (default 30 s Cohere and Whisper, 20 s NeMo) |

## Build targets

```sh
make                 # build/libtstt.a, build/tstt (runtime-dispatched SIMD), build/tstt-scalar (portable reference)
make test            # kernel unit tests on every table + loader/WAV robustness, plain and under ASan + UBSan
make shared          # build/libtstt.dylib (macOS) or build/libtstt.so, for FFI users such as demo/
make wasm            # wasm/tstt-simd128.wasm + wasm/tstt-relaxed.wasm (WASI); see WASM.md
make test-wasm       # kernel unit tests of both WASM builds, in Node
make test-x86        # Apple Silicon only: x86-64 kernel tests under Rosetta 2 (baseline and AVX2 tables)
make ACCELERATE=0    # macOS arm64: build without Accelerate (no framework at all; Whisper encoder about 1.5x slower)
make build/bench_gemm   # GEMM throughput by number of rows: build/bench_gemm [-t threads] [-b] [-n] [-l]
```

Other builds:

- **Plain C99, any CPU:** `cc -O2 -std=c99 -DTSTT_SCALAR -DTSTT_COHERE cli/main.c src/*.c -lm`
- **Without Cohere v3 or Whisper (minimal NeMo-only build):** `make COHERE_DEF= WHISPER_DEF=`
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
