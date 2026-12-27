# Benchmarks

The headline numbers, how they were measured, and what they do **not** show. Everything here is CPU-only.

- [Same model, four engines (x86 desktop)](#same-model-four-engines-x86-desktop)
- [Cohere Transcribe 2 Nano (456M, multilingual)](#cohere-transcribe-2-nano-456m-multilingual)
- [Accuracy (LibriSpeech)](#accuracy-librispeech)
- [Tiny model (13M)](#tiny-model-13m)
- [Apple M2](#apple-m2)
- [Whisper (OpenAI)](#whisper-openai)
- [WebAssembly](#webassembly)
- [Size and load time](#size-and-load-time)
- [Methodology](#methodology)
- [Caveats](#caveats)
- [Reproduce the tstt numbers](#reproduce-the-tstt-numbers)

## Same model, four engines (x86 desktop)

Every engine runs the **same checkpoint**, NVIDIA's
[`parakeet-tdt_ctc-110m`](https://huggingface.co/nvidia/parakeet-tdt_ctc-110m) (FastConformer, 114M parameters),
with 8-bit weights and the **TDT** decoder head, on the same machine.

**Machine:** Intel Core Ultra 7 265K, WSL2 Ubuntu 24.04 on Windows 11 (8 vCPUs, all on P-cores), gcc 13.3. AVX2,
FMA, F16C and AVX-VNNI; no AVX-512. No GPU was used.

### One CPU core

| Engine | Weights | RTF, 1 thread | Time for 1 hour of audio | Peak memory, 35 s clip |
|---|---|---:|---:|---:|
| **tstt** | int8 | **0.0068** | **~25 s** | **131 MiB** ¹ |
| ONNX Runtime 1.28.2 (via sherpa-onnx 2.0.3, native C API) | int8 | 0.01305 | ~47 s | 427 MiB ² |
| transcribe.cpp 0.5.2 (ggml) | Q8_0 | 0.0360 ² | ~2 min 10 s | 415 MiB ² |
| parakeet.cpp (ggml) | q8_0 | 0.0375 ² | ~2 min 15 s | 356 MiB ² |

RTF (real-time factor) is compute time divided by audio duration; "time for 1 hour" is 3,600 s × RTF. Medians of 3
runs over 1,319.5 s of LibriSpeech audio (see [Methodology](#methodology)).

1. **131 MiB is from the build just before the final speed round.** The final engine (the one that runs at 0.0068)
   keeps a cache of the attention's quantized position rows by default, which adds about 7 MiB on this clip:
   **138 MiB** by default, **130 MiB** with `--no-pos-cache` (identical transcripts, about 5% slower).
2. **The ggml engines and the memory column of ONNX Runtime were measured in an earlier pass** on the same machine,
   with the same files, audio and protocol, not in the same pass as the final tstt build. Same-pass factors are
   below.

So at one thread, tstt is **1.9× ONNX Runtime** (same pass) and about **5× the ggml engines** (earlier pass; against
the tstt build of that earlier pass the factor was 2.0×, and the speedups since then are tstt's own).

Memory values are MiB (2²⁰ bytes), from `/usr/bin/time -v`; the launch film rounds them as "MB".

### More threads

Same pass as the final tstt build, except the ggml rows (earlier pass).

| Engine | Head | 1 thread | 4 threads | 8 threads |
|---|---|---:|---:|---:|
| **tstt** int8 | TDT | **0.00680** | **0.00235** | **0.00175** |
| **tstt** int8 | CTC | **0.00647** | **0.00214** | **0.00153** |
| ONNX Runtime int8 | TDT | 0.01305 | – ³ | – ³ |
| ONNX Runtime int8 | CTC | 0.01253 | 0.00746 | 0.00736 |
| transcribe.cpp Q8_0 (earlier pass) | TDT | 0.0360 | 0.01072 | 0.0110 |
| parakeet.cpp q8_0 (earlier pass) | TDT | 0.0375 | 0.01172 | – |
| parakeet.cpp q8_0 (earlier pass) | CTC | 0.0353 | 0.01094 | 0.00816 |

3. sherpa-onnx's TDT pipeline runs three ONNX Runtime sessions, each with its own thread pool; with more than one
   thread they oversubscribe the 8 vCPUs (780% CPU at `num_threads=4`), so that number would not be fair. The CTC
   row (one session) is the fair multi-thread figure for ONNX Runtime.

tstt is 3.5× ONNX Runtime at 4 threads and 4.8× at 8 (CTC vs CTC). The 8-thread column is indicative: every engine
competes with the host for the 8 vCPUs.

### Long audio (one 300.7 s file, 1 thread)

| Engine | Peak memory |
|---|---:|
| **tstt** int8 TDT | **249 MiB** |
| transcribe.cpp Q8_0 (switches to a 256-frame local attention window above 20.5 s) | 1,074 MiB |
| ONNX Runtime int8 TDT | 3,086 MiB |
| parakeet.cpp q8_0 (full attention) | 4,322 MiB |

The other engines are from the earlier pass. tstt has no chunking yet and its attention cost is O(T²), so its RTF on
this 5-minute file is about 2.3× its short-utterance RTF (0.0418 vs 0.0181, both from the earlier pass). Split long recordings
at silences (see the [README](../README.md#limitations)).

## Cohere Transcribe 2 Nano (456M, multilingual)

Same checkpoint, [`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
(24-layer FastConformer encoder with RoPE and SwiGLU, 4-layer GQA Transformer decoder, 456M parameters, 14 languages),
8-bit weights. All timings are medians of 3 runs over 20 LibriSpeech clips (183.61 s of audio), or a single 10.02 s
English clip from Cohere's test set (`en_us-1671__row_000110.wav`), warm page cache.

<p align="center">
  <img src="assets/benchmark-cohere.png" alt="Cohere Transcribe 2 Nano 8-bit throughput on Apple M2 and Intel Core Ultra 7 265K." width="640">
</p>

### Same machine: Apple M2 (head to head)

Apple M2 MacBook (4 performance + 4 efficiency cores, 8 GB), macOS, 20 LibriSpeech clips (183.61 s):

| Engine | Backend | Compute (183.6 s) | RTF | Speed | Binary / model / load |
|---|---|---:|---:|---:|---|
| **tstt** int8 | CPU, 4 threads (`sdot`) | **2.90 s** | **0.0158** | **63.3×** | 287 KB / 446 MB / 3.2 ms |
| transcribe.cpp Q8_0 | Metal GPU | 4.48 s | 0.0244 | 41.0× | 9.9 MB / 503 MB / 478 ms (+7.7 s cold compile) |
| **tstt** int8 | CPU, 1 thread (`sdot`) | 7.23 s | 0.0394 | 25.4× | 287 KB / 446 MB / 3.2 ms |
| transcribe.cpp Q8_0 | CPU, 4 threads | 10.61 s | 0.0578 | 17.3× | 9.9 MB / 503 MB / 478 ms |
| transcribe.cpp Q8_0 | CPU + Accelerate, 4t | 12.14 s | 0.0661 | 15.1× | 9.9 MB / 503 MB / 478 ms |
| mlx-audio 8-bit | Metal GPU (Python) | 13.99 s | 0.0762 | 13.1× | Python + MLX / 568 MB / ~1.5 s |
| transcribe.cpp Q8_0 | CPU, 1 thread | 31.47 s | 0.1714 | 5.8× | 9.9 MB / 503 MB / 478 ms |

On the M2, tstt on 4 CPU threads is 3.66× faster than `transcribe.cpp` on 4 CPU threads, 1.54× faster than
`transcribe.cpp` on Metal GPU, and 4.8× faster than `mlx-audio` on Metal GPU. On a 5-minute file (`300.6 s`) with
`--chunk` (30 s chunks, 4 threads), tstt finishes in 4.27 s (70.4× real time). On a short 1.74 s clip at 4 threads,
it takes 0.040 s (43.5× real time).

### x86 desktop (Intel Core Ultra 7 265K, CPU only)

Same WSL2 Ubuntu 24.04 machine as above (8 vCPUs, gcc 13.3). Converted with `--quant q8 --rowsums` (336 stored row
sum tensors; model loads in 2.0 ms):

| Kernel path | Threads | 10.02 s clip | Speed (10 s) | 20-clip list (183.61 s) | Speed (20 clips) |
|---|---:|---:|---:|---:|---:|
| **avx2+vnni** | 1 | 0.356 s | 28.1× | 6.821 s | 26.9× |
| **avx2+vnni** | 4 | 0.122 s | 82.1× | 2.038 s | 90.1× |
| **avx2+vnni** | 8 | **0.095 s** | **105.5×** | **1.767 s** | **103.9×** |
| avx2 (`--no-vnni`) | 1 | 0.731 s | 13.7× | 12.526 s | 14.7× |
| avx2 (`--no-vnni`) | 4 | 0.211 s | 47.5× | 3.524 s | 52.1× |
| avx2 (`--no-vnni`) | 8 | 0.155 s | 64.6× | 2.621 s | 70.1× |

### Accuracy and memory

- **14-language FLEURS suite** (Cohere's official 28-clip test set, 2 clips per language, `tests/samples.json`):
  - **fp32:** 28/28 exact match to NeMo fp32 (10.72% avg WER/CER).
  - **fp16:** 56/56 exact match across clean and verbatim modes (10.72% avg WER/CER, 0.00 pp delta).
  - **int8 (`q8`):** 10.54% avg WER/CER (22/28 verbatim, 23/28 clean, 25/28 auto-LID exact matches to fp32).
  - **int4 (`q4`, group 32):** 11.28% avg WER/CER.
- **English LibriSpeech** (200-clip `test-clean` subset): Cohere Nano `q8` 2.79% WER (`q4` 2.87%) vs Accurate 110M
  3.98% and Tiny 13M 6.27% on the same 200 clips.
- **Memory:** disjoint-lifetime arena overlay keeps the work arena at 12.54 MiB for a 10 s clip (~13.1 MiB peak dirty
  RAM with mmap'd `q8` weights). The default WASM library builds omit `-DTSTT_COHERE`, so
  `web/wasm/tstt-lib-relaxed.wasm` stays unchanged at 130,316 bytes; the web app's Best model loads separate Cohere
  builds (below).

### Indian-accented English (Svarah)

[Svarah](https://huggingface.co/datasets/ai4bharat/Svarah) (AI4Bharat, CC-BY-4.0) is 9.6 h of English read and
spontaneous speech from 117 speakers across India: 6,656 clips of up to 30 s. Full test set, corpus-level WER after
Whisper's `EnglishTextNormalizer` (the Open ASR leaderboard normalizer) on reference and hypothesis, same script for
every row (`tools/bench_svarah.py`):

| Model | Engine | Size | WER |
|---|---|---|---:|
| Whisper large-v3 (1.55B) | Hugging Face transformers, fp16, GPU | 3.1 GB | **6.41%** |
| **Cohere Transcribe 2 Nano (456M)** | **tstt** int8, `--lang en` | 446 MB | **6.85%** |
| Cohere Transcribe 2 Nano (456M) | tstt int4 (group 32), `--lang en` | 257 MB | 6.97% |
| Whisper large-v3-turbo (809M) | Hugging Face transformers, fp16, GPU | 1.6 GB | 7.45% |
| parakeet-tdt_ctc-110m (Accurate) | tstt int8 | 117 MB | 11.04% |
| stt_en_conformer_ctc_small (Tiny) | tstt int8 | 14 MB | 18.66% |

By the speaker's first language (10 largest groups), WER %:

| Model | Nepali | Kannada | Urdu | Malayalam | Maithili | Odia | Bodo | Tamil |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Whisper large-v3 | 9.0 | 5.7 | 5.9 | 6.8 | 4.5 | 5.9 | 9.8 | 4.0 |
| Cohere Nano (tstt) | 9.8 | 5.9 | 6.3 | 7.3 | 5.3 | 5.0 | 9.5 | 5.2 |
| Whisper large-v3-turbo | 10.3 | 6.8 | 6.7 | 7.9 | 5.5 | 5.8 | 11.4 | 5.7 |
| Accurate (tstt) | 14.6 | 11.3 | 10.8 | 11.1 | 9.1 | 8.7 | 15.8 | 8.4 |

Cohere Transcribe 2 Nano in tstt is within 0.44 points of Whisper large-v3 at under a third of its parameters, and
ahead of Whisper large-v3-turbo. Whisper ran with `openai/whisper-large-v3` and `openai/whisper-large-v3-turbo`
(transformers 5.27, PyTorch 2.11, fp16 on an RTX 5060 Ti, greedy, `language="en"`, no previous-text conditioning);
only its accuracy is compared here, not its speed. The tstt models ran on an Apple M2 as 8 single-thread processes
(9.6 h of audio in 46 s for Tiny, 105 s for Accurate and 656 s for Cohere Nano). Earlier papers report 7.1 to 7.2%
for Whisper large-v3 on Svarah with their own scripts; the table above uses one script for every model.

Cohere Nano by weight format and engine build, full Svarah, `--lang en` (the M2 rows are those above; x86: Intel Core
Ultra 7 265K, WSL2, 8 single-thread processes; WASM: the web app's library, `tstt-lib-cohere-relaxed-mt.wasm`, 4
threads, Node 24, which is the Best model's configuration in the browser):

| Weights | Engine | WER | Wall time (9.6 h of audio) |
|---|---|---:|---:|
| int8 (`q8`) | native, Apple M2 | 6.85% | 656 s |
| int8 (`q8`) | native, x86 (AVX-VNNI) | 6.83% | 342 s |
| int4 (`q4`), unpacked to int8 at load | native, x86 | 6.97% | 367 s |
| int4 (`q4`), `--q4-grouped` | native, x86 | 6.96% | 1,382 s |
| int4 (`q4`), unpacked to int8 at load | **WASM** (relaxed SIMD, 4 threads) | **6.95%** | 589 s (2 processes) |

The WASM transcripts are identical to the native `q4` ones on 6,332 of 6,656 clips (the rest differ by a word or a
punctuation mark, see WEB.md for why). 4-bit costs 0.1 to 0.15 points against 8-bit; `--q4-grouped` gives the same
accuracy as the default 4-bit path but is 3.8× slower natively, 1.9× slower in WASM, and uses more memory, because it
also unpacks the weights to int8 (with per-group scales).

## Accuracy (LibriSpeech)

Corpus-level word error rate on the **full** LibriSpeech test-clean (2,620 utterances, 5.4 h) and test-other (2,939
utterances, 5.3 h), after Whisper's `EnglishTextNormalizer` on reference and hypothesis (the normalizer of the Open
ASR leaderboard).

| Model | Engine | Weights | Head | test-clean | test-other |
|---|---|---|---|---:|---:|
| **Accurate** (parakeet-tdt_ctc-110m) | tstt | int8 | TDT | **2.40** (M2: 2.37) | **5.30** (M2: 5.27) |
| Accurate | tstt | fp32 | TDT | 2.35 | 5.19 |
| Accurate | tstt | f16 (M2) | TDT | 2.36 | 5.20 |
| Accurate | tstt | int4 GPTQ | TDT | 2.49 (M2: 2.52) | 5.43 (M2: 5.46) |
| Accurate | tstt | int8 | CTC (`--ctc`) | 2.92 | 5.93 |
| Accurate | ONNX Runtime | int8 | TDT | 2.48 | 5.33 |
| Accurate | transcribe.cpp | Q8_0 | TDT | 2.37 | 5.20 |
| Accurate | parakeet.cpp | q8_0 | TDT | 2.36 | 5.19 |
| **Tiny** (stt_en_conformer_ctc_small) | tstt | int8 | CTC | **3.49** | **7.89** |
| Tiny | tstt | fp32 | CTC | 3.48 | 7.82 |
| Tiny | tstt | int4 GPTQ | CTC | 3.91 | 8.61 |

- **fp32 matches the reference.** tstt fp32 transcripts of the Tiny model are identical to a PyTorch
  re-implementation that loads NVIDIA's checkpoint on all 5,559 utterances, and the Accurate model's fp32 TDT WER
  matches NVIDIA's published 2.36 / 5.20 to within 0.01. Without the normalizer (lowercase, punctuation stripped)
  Tiny fp32 scores 3.67 / 8.09, against 3.7 / 8.1 on NVIDIA's model card.
- **int8 costs little:** +0.05 / +0.11 (Accurate, x86) and +0.01 / +0.07 (Tiny).
- **Different CPUs give slightly different int8 transcripts** (15–20% of utterances differ by a word or a
  punctuation mark between the M2 and the x86 desktop), at the same WER. The integer matrix products are exact on
  every CPU, but the float code around them (front end, LayerNorm, softmax) rounds differently with and without FMA,
  and re-quantizing the activations amplifies that. The same happens to every int8 engine measured. On one machine,
  tstt's output is bit-identical for any thread count.
- The CTC head of the Accurate checkpoint is NVIDIA's auxiliary head; the TDT head is the one to use (default).

## Tiny model (13M)

NVIDIA [`stt_en_conformer_ctc_small`](https://huggingface.co/nvidia/stt_en_conformer_ctc_small), int8. The other
engines above cannot run it (they support FastConformer only), so there is no same-model comparison here.

| Machine | RTF 1 thread | 4 threads | 8 threads | 1 hour of audio, 1 thread | Peak memory, 35 s |
|---|---:|---:|---:|---:|---:|
| Core Ultra 7 265K (x86, final build) | **0.00340** | 0.00135 | 0.00105 | ~12 s | 36 MiB (31 MiB with `--no-pos-cache`) |
| Apple M2 (earlier build) | 0.0053 | 0.0022 | – | ~19 s | 30 MiB |

The model file is 13.9 MB (8.6 MB at int4).

## Apple M2

Apple M2 MacBook (4 performance + 4 efficiency cores, 8 GB), macOS, Apple clang, the `neon+dotprod+fp16` kernel
table. **These passes are older and noisier than the x86 ones:** the machine was shared with other work (load
average 2–9, swap in use), and the tstt build is from before the final speed round. That round was x86-focused; on
the M2 it reduced retired instructions by 5–7% at 1 thread, with bit-identical output.

Same 110M checkpoint, 8-bit, TDT, 1 thread unless noted:

| Engine | RTF 1 thread | RTF 4 threads (median) | Peak memory, 35 s clip |
|---|---:|---:|---:|
| **tstt** int8 | **0.0128** | **0.0050** | **128 MiB** |
| tstt f16 (f16 GEMM on the M2's FP16 arithmetic) | 0.0296 | 0.0119 | 232 MiB |
| ONNX Runtime int8 (sherpa-onnx, Python process) | 0.0199 | – | 580 MiB ⁴ |
| transcribe.cpp Q8_0 | 0.0432 | 0.0231 | 341 MiB |
| parakeet.cpp q8_0 | 0.0435 | 0.0274 | – |

4. Includes the Python interpreter and numpy; a native process would be smaller.

The ggml engines were built two ways on Apple silicon; the faster configuration is shown (`GGML_NATIVE=OFF`, which
keeps ggml's tinyBLAS path; the default `-mcpu=native` build with i8mm was 1.5× slower here). transcribe.cpp on the
M2's **GPU** (Metal) ran at 0.0094, which tstt on 4 CPU threads beats (0.0050).

## Whisper (OpenAI)

tstt against [whisper.cpp](https://github.com/ggml-org/whisper.cpp) on the same OpenAI checkpoints. Both decode greedily
without timestamps (whisper.cpp: `-bs 1 -bo 1 -nt`). tstt uses its int8 files (`convert_whisper.py --quant q8
--rowsums`), whisper.cpp both its f16 and its Q8_0 files; the faster of the two is shown for time. Compute time is wall
time without model load, median of 3 runs (large-v3-turbo on one thread: 1 run). "20 clips" is 156 s of LibriSpeech
test-clean in 20 files; "5 min" is one 303 s file of LibriSpeech speech, passed with `--chunk` to tstt.

**Machine:** AMD EPYC Turin VM, 8 cores (16 vCPUs), AVX-512 with VNNI, Ubuntu 22.04, gcc 11.4. Runs pinned to one
vCPU per core. whisper.cpp `c331e9c`, `cmake -DCMAKE_BUILD_TYPE=Release` (native, AVX-512 on), CPU only.

| Model | Audio | tstt 1 / 4 / 8 threads | whisper.cpp 1 / 4 / 8 threads | Speedup 1 / 4 / 8 | Peak RSS tstt / whisper.cpp f16 / Q8_0 |
|---|---|---|---|---|---|
| tiny | 20 clips | 5.24 / 1.71 / 1.05 s | 18.89 / 5.94 / 3.63 s | 3.6 / 3.5 / 3.4× | 61 / 152 / 120 MiB |
| tiny | 5 min | 4.93 / 1.61 / 1.26 s | 16.91 / 6.23 / 3.81 s | 3.4 / 3.9 / 3.0× | 87 / 263 / 231 MiB |
| base | 20 clips | 10.44 / 3.34 / 2.26 s | 40.74 / 12.22 / 7.30 s | 3.9 / 3.7 / 3.2× | 106 / 242 / 178 MiB |
| base | 5 min | 9.85 / 3.33 / 2.63 s | 35.74 / 11.74 / 7.17 s | 3.6 / 3.5 / 2.7× | 143 / 352 / 290 MiB |
| small | 20 clips | 40.92 / 14.74 / 10.38 s | 143.84 / 43.74 / 27.44 s | 3.5 / 3.0 / 2.6× | 312 / 637 / 425 MiB |
| small | 5 min | 33.57 / 14.42 / 11.53 s | 105.12 / 37.23 / 25.11 s | 3.1 / 2.6 / 2.2× | 386 / 750 / 537 MiB |
| large-v3-turbo | 20 clips | 143.1 / 40.7 / 23.0 s | 712.9 / 176.5 / 91.5 s | 5.0 / 4.3 / 4.0× | 858 / 1,743 / 1,026 MiB |
| large-v3-turbo | 5 min | 98.0 / 30.7 / 19.4 s | 419.0 / 111.8 / 62.2 s | 4.3 / 3.6 / 3.2× | 913 / 1,862 / 1,146 MiB |

**Accuracy** (WER after Whisper's `EnglishTextNormalizer`), 20 clips: tiny 6.34% (whisper.cpp f16 5.85%, Q8_0 6.34%),
base 2.68% (1.95%, 1.95%), small 0.73% (both 0.73%), large-v3-turbo 0.24% (f16 0.24%, Q8_0 0.49%). On the 5 min file
tstt scores 5.07, 1.52, 0.89 and 0.51%. whisper.cpp with `-nt` moves through long audio in fixed 30 s windows and scores
much worse there (5.2 to 39%); with timestamps on (8 threads, one run) it scores 4.31, 2.28, 1.01 and 0.38% in 4.5, 9.0,
31.5 and 95.9 s. Compare long-form accuracy with those numbers.

**Apple M2** (MacBook Air, 4 performance cores, no fan), compute seconds, median of 3 alternating runs with pauses:

| Model | Audio | tstt 4 threads | tstt 1 thread | whisper.cpp CPU 4 threads | whisper.cpp CPU 1 thread | whisper.cpp Metal (GPU) |
|---|---|---:|---:|---:|---:|---:|
| tiny | 20 clips | **1.43** | 3.62 | 3.64 | 8.31 | 2.16 |
| tiny | 5 min | **1.28** | 3.14 | 3.80 | 7.74 | 3.03 |
| base | 20 clips | **2.84** | 7.78 | 6.22 | 15.64 | 3.55 |
| base | 5 min | **2.54** | 6.59 | 6.29 | 13.80 | 4.54 |

On macOS arm64 the encoder attention runs on Apple's matrix unit through Accelerate (checked at load to give the same
bits as the built-in kernel; `make ACCELERATE=0` builds without it, about 1.5× slower on the encoder). The transcripts
are the same with and without it.

**Caveats.** The x86 machine is a cloud VM: runs were pinned, alternated and repeated, but other tenants add noise.
tstt's base model loses 0.7 points on the 20 clips against whisper.cpp; on the 5 min file it is ahead. Peak memory
includes memory-mapped weights. tstt has no beam search and no timestamps yet.

## Parakeet TDT 0.6B (NVIDIA)

tstt against three engines that run the same checkpoints, `nvidia/parakeet-tdt-0.6b-v2` (English) and
`nvidia/parakeet-tdt-0.6b-v3` (25 European languages), each with its own published 8-bit file: tstt int8
(`convert.py --quant q8 --fold-ln --tdt`, 623 / 646 MB), transcribe.cpp Q8_0 GGUF (730 / 740 MB), parakeet.cpp q8_0
GGUF (904 / 941 MB) and sherpa-onnx's int8 ONNX export (631 / 642 MB). All decode greedy TDT in one process per run,
model load excluded. "20 clips" is 156.5 s of LibriSpeech test-clean in 20 files; "5 min" is one 302.7 s file of
LibriSpeech speech, given whole to every engine (no `--chunk` for tstt).

**Machine:** AMD EPYC Turin VM, 8 cores (16 vCPUs), AVX-512 with VNNI, Ubuntu 22.04, gcc 11.4. Runs pinned to one
vCPU per core, engines alternated within each round. transcribe.cpp 0.6.0 (`fcdf11c`) and parakeet.cpp `01abde8` (ggml
0.13.0) built with `cmake -DCMAKE_BUILD_TYPE=Release` (native), CPU only; sherpa-onnx 2.0.4 prebuilt with ONNX Runtime
1.28.2, through its C API with one stream per file. Compute seconds, best run:

| Model | Audio | Threads | tstt | transcribe.cpp | parakeet.cpp | ONNX Runtime | tstt vs the next fastest |
|---|---|---:|---:|---:|---:|---:|---:|
| v2 | 20 clips | 1 | **6.61** | 37.37 | 38.66 | 16.01 | 2.4× |
| v2 | 20 clips | 4 | **2.02** | 9.48 | 10.32 | 6.71 | 3.3× |
| v2 | 20 clips | 8 | **1.34** | 5.26 | 5.65 | 6.76 | 3.9× |
| v2 | 5 min | 1 | **22.57** | 73.07 | 157.02 | 66.75 | 3.0× |
| v2 | 5 min | 4 | **6.27** | 20.21 | 46.23 | 37.60 | 3.2× |
| v2 | 5 min | 8 | **3.86** | 11.77 | 29.37 | 32.25 | 3.0× |
| v3 | 20 clips | 1 | **6.96** | 38.68 | 40.74 | 15.31 | 2.2× |
| v3 | 20 clips | 8 | **1.41** | 5.57 | 5.66 | 5.21 | 3.7× |
| v3 | 5 min | 1 | **23.27** | 90.59 | 173.16 | 76.21 | 3.3× |
| v3 | 5 min | 8 | **3.77** | 11.99 | 27.97 | 21.71 | 3.2× |

The v3 8-thread rows were measured again on a quieter day (5 rounds); every engine ran faster than in the first run, so
compare within a row, not across rows.

Peak RSS, v2, 8 threads: on the 5 min file tstt 973 MiB, transcribe.cpp 2,372 MiB, ONNX Runtime 3,831 MiB, parakeet.cpp
5,972 MiB; on one 10 s clip 618, 1,097, 796 and 953 MiB. tstt's figure includes the 594 MiB memory-mapped weights.

**Accuracy.** WER after Whisper's `EnglishTextNormalizer`. On the benchmark files all four engines agree: v2 0.24% on
the 20 clips and 0.13% on the 5 min file (ONNX Runtime 0.51%); v3 0.24 to 0.49% and 0.13%. On the full LibriSpeech test
sets (`tools/bench.py acc`):

| | test-clean | test-other |
|---|---:|---:|
| v2, tstt int8 | 1.63% | 3.20% |
| v2, NVIDIA model card | 1.69% | 3.19% |
| v3, tstt int8 | 1.93% | 3.55% |
| v3, NVIDIA model card | 1.93% | 3.59% |

Against NeMo itself (200 random clips, 100 from each test set): converted with `--quant f32`, tstt gives the same text
as NeMo on 200 of 200 clips for both v2 and v3 (on one v2 clip, every layer's output is within 3e-5 of NeMo's,
relative). The int8
files give the same text on 178 (v2) and 166 (v3) of the 200; the rest differ by a comma, a capital or one word. The
reference is NeMo's front end as of 2.4, which these checkpoints were trained with: NeMo 2.5 and later pad the
spectrogram with zeros instead of reflecting and count one frame fewer, which moves a comma here and there.

**Apple M2** (4 threads, v2, 20 clips): 2.46 s, the same text as on x86 except one comma.

**Caveats.** The x86 machine is a shared cloud VM and other jobs ran during part of the measurements, so the table
shows each engine's best run (3 runs for 1 thread and for v3, 8 for v2 at 4 and 8 threads); medians are 5 to 40%
higher for every engine. transcribe.cpp always switches the 0.6B models to local attention (a 256-frame window each
side), which changes nothing up to about 20 s and makes the 5 min file cheaper for it; the other three run full
attention. sherpa-onnx's TDT pipeline uses three ONNX Runtime sessions, and its time barely changes between 4 and 8
threads. parakeet.cpp's bench mode runs one untimed warm-up first; the others do not. tstt does not batch files
together, and has no timestamps yet.

## WebAssembly

The full engine compiled to WebAssembly (WASI), single-threaded, run in **Node** (Tiny model, int8, earlier build):

| Host | Build | RTF | vs native |
|---|---|---:|---:|
| Apple M2, Node 24 | relaxed SIMD | 0.0129 | ~2.4× slower |
| Apple M2, Node 24 | SIMD128 | 0.0266 | |
| Core Ultra 7 265K, Node on Windows | SIMD128 | 0.0185 | ~2.2× slower |

Cohere Transcribe 2 Nano (Best model of the web app) through the browser library (`web/tests/bench_wasm.mjs`), Node
24.22 on Windows 11, Intel Core Ultra 7 265K, 20 LibriSpeech test-clean clips (156.5 s), `--lang en`, median of 3
(grouped 1-thread rows: 1 run). WASM memory is the size of the linear memory after the run (it never shrinks, so it
is the peak):

| Weights | Build | 1 thread | 4 threads | 8 threads | WASM memory | Load |
|---|---|---:|---:|---:|---:|---:|
| int4 (`q4`, 257 MB) | relaxed SIMD | 6.9× | 24.9× | | 705 to 708 MiB | 1.0 s |
| int4 (`q4`) | SIMD128 | 3.6× | 13.8× | 25.5× | 705 to 715 MiB | 1.0 s |
| int4 (`q4`), `TSTT_FLAG_Q4_GROUPED` | relaxed SIMD | 3.7× | 15.1× | | 754 to 757 MiB | 0.5 s |
| int4 (`q4`), `TSTT_FLAG_Q4_GROUPED` | SIMD128 | 3.1× | 11.9× | 21.6× | 754 to 763 MiB | 0.5 s |
| int8 (`q8`, 446 MB) | relaxed SIMD | 6.9× | 25.1× | | 480 to 483 MiB | 0.1 s |
| int8 (`q8`) | SIMD128 | 3.6× | 13.9× | 25.6× | 480 to 490 MiB | 0.1 s |
| Accurate 110M, int8, for comparison | relaxed SIMD | 25.8× | 108.7× | | 126 to 133 MiB | 0.03 s |
| Accurate 110M, int8 | SIMD128 | 13.1× | 52.3× | | 126 to 133 MiB | 0.03 s |

A browser has no mmap, so the whole file sits in WASM memory; a `q4` file is then unpacked next to it (the int8 copy
is what the kernels use), which is why it needs more memory than a `q8` file at the same speed. On this x86 CPU,
relaxed SIMD was about 2× faster than SIMD128 for both models, unlike the earlier measurement in WASM.md (about 5%
slower on x86 V8). Native on the same CPU runs Cohere `q4` at about 27× on one thread, so
one WASM thread is ~4× slower than native here (relaxed SIMD), more than the 2.2 to 2.5× of the smaller models.
Chrome numbers are in [WEB.md](WEB.md#numbers).

WASM transcripts are identical across hosts and builds, and the fp32 WASM build matches the PyTorch reference on all
5,559 LibriSpeech test utterances. The browser build (web app, both models, optional threads) is measured in [WEB.md](WEB.md#numbers).

## Size and load time

| | tstt | ONNX Runtime (sherpa-onnx) | transcribe.cpp | parakeet.cpp |
|---|---:|---:|---:|---:|
| Binary, stripped (x86-64, gcc 11) | **364 KB** (libc + libm only) | 27 KB driver + 5.8 MB + 27.0 MB | 4.65 MB + libstdc++ | 2.97 MB + libstdc++, libgomp |
| Binary, stripped (arm64, Apple clang) | **289 KB** | | | |
| Load, Accurate int8 | **0.6 ms** ⁵ | ~500 ms | 51 ms | 78–92 ms |
| Model file, Accurate 8-bit | 117 MB | 137 MB | 135 MB | 178 MB |

5. tstt memory-maps the model, so "load" is the map plus validation; pages are read in during the first
   transcription (about 0.5 s more on a cold cache). 0.6 ms is with row sums stored in the file
   (`tools/add_rowsums.py`); a plain file loads in about 8 ms on AVX-VNNI CPUs, which compute them at load.

## Methodology

- **Audio.** Speed: a fixed subset of 200 utterances (100 random from each LibriSpeech test set, seed 0; 1,319.5 s).
  Accuracy: the full test sets. Peak memory: the longest test-clean utterance (35.0 s, `4507-16021-0047`).
- **Speed.** Each engine is one process that loads the model once and transcribes the list; only the transcription
  is timed (each engine's own feature extraction included, model load and WAV reading excluded). Engines run
  round-robin (run 1 of every engine, then run 2, ...), 3 runs, median reported, warm page cache. On the x86 machine
  run-to-run spread was ≤ 2% at 1 and 4 threads.
- **Threads.** "1 thread" means each engine's own thread setting = 1 (tstt `-t 1`, ONNX Runtime intra/inter-op 1,
  ggml `n_threads` 1), checked at 99–100% CPU.
- **Builds.**
  - tstt: plain `make` (`-O3`, no `-march`; kernels for every instruction set, picked at run time: `avx2+vnni` on
    the 265K), model files converted by `tools/convert.py --quant q8 --fold-ln --tdt` plus `tools/add_rowsums.py`.
  - ONNX Runtime: sherpa-onnx 2.0.3's C API with its bundled ONNX Runtime 1.28.2, in a native process, on the int8
    ONNX exports of the same checkpoint published by sherpa-onnx.
  - ggml engines: mudler/parakeet.cpp @ 01abde8 and handy-computer/transcribe.cpp @ af4ea6d (0.5.2), CMake Release,
    static, `GGML_NATIVE=ON`, BLAS and GPU backends off, driven through their public C/C++ APIs.
- **Memory.** Peak resident set size from `/usr/bin/time -v` (Linux) or `-l` (macOS), one process that loads the
  model and transcribes the 35 s clip; one run.
- **Correctness.** Every speed-up to tstt was checked to leave the int8 transcripts of all 5,559 test utterances
  byte-identical, at 1 and 8 threads on the x86 machine and 1 and 4 on the M2.

## Caveats

- **The ggml engines were measured in an earlier pass** than the final tstt build (same machine, files, audio and
  protocol). The ONNX Runtime speed numbers are from the same pass as the final tstt build.
- **One x86 CPU and one Mac.** Nothing here was measured on a phone, a Raspberry Pi, an AMD CPU, an AVX2-only CPU,
  or native Windows. On CPUs without AVX-VNNI tstt uses its AVX2 kernels: on the 265K, forcing them (`--no-vnni`)
  made the Accurate model 1.9× slower.
- **WSL2.** The x86 numbers are from WSL2, not bare-metal Linux. The 8 vCPUs ran on P-cores (checked from the Windows
  host), and pinning made no difference.
- **LibriSpeech is read speech.** Conversational, noisy and telephone audio give much higher error rates for every
  model here.
- **The drivers for the third-party engines are not included in this repository.** The tstt numbers can be
  reproduced with the tools below.

## Reproduce the tstt numbers

```sh
uv pip install -p .venv/bin/python jiwer whisper-normalizer soundfile
# LibriSpeech test sets -> data/librispeech/{test-clean,test-other}.tsv + 16 kHz WAVs
for s in test-clean test-other; do
  curl -sL https://www.openslr.org/resources/12/$s.tar.gz | .venv/bin/python tools/prep_librispeech.py data/librispeech $s
done

.venv/bin/python tools/bench.py acc   models/accurate.q8.tstt          # WER, full test sets
.venv/bin/python tools/bench.py speed models/accurate.q8rs.tstt        # RTF, median of 3 (idle machine!)
.venv/bin/python tools/bench.py speed models/accurate.q8rs.tstt -t 4
.venv/bin/python tools/bench.py rss   models/accurate.q8rs.tstt        # peak memory, 35 s clip
```

Indian-accented English (Svarah is gated: accept its terms on Hugging Face and run `hf auth login` first):

```sh
uv pip install -p .venv/bin/python jiwer whisper-normalizer pyarrow
.venv/bin/python tools/bench_svarah.py prep                                   # -> data/svarah/
.venv/bin/python tools/bench_svarah.py run models/cohere_nano.q8.tstt --lang en
.venv/bin/python tools/bench_svarah.py score other_engine_hyps.tsv            # rows: id<TAB>text
```

`build/tstt` prints a timing line (`load … ms, audio … s, compute … s, RTF …`) on stderr for every run, and
`build/bench_gemm` measures the matrix kernels alone (`make build/bench_gemm`).
