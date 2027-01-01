<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/spe-labs-logo-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/spe-labs-logo-light.png">
    <img alt="SPE Labs" src="docs/assets/spe-labs-logo-light.png" width="200">
  </picture>
</p>

<h1 align="center">tstt</h1>

<p align="center">
  <b>Speech to text that never leaves your device.</b><br>
  A tiny, fast speech recognition engine in plain C. No cloud, no GPU, no dependencies.
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#try-it-in-your-browser">Try it in your browser</a> ·
  <a href="docs/BENCHMARKS.md">Benchmarks</a> ·
  <a href="docs/MODELS.md">Models</a> ·
  <a href="docs/ARCHITECTURE.md">How it works</a> ·
  <a href="#roadmap">Roadmap</a>
</p>

<p align="center">
  <img src="docs/assets/hero.gif" alt="A voxel cube, the tstt engine, turning on a black background, with the line: Speech to text that stays on your device." width="720">
</p>

tstt turns speech into text on your own computer. It runs NVIDIA's open speech recognition models, Cohere's
multilingual Transcribe 2 models and OpenAI's Whisper models with an engine of 300 to 400 KB, written in C99, that needs
nothing but libc. The audio
never goes anywhere: there is no server, no account and no network call. On a single desktop CPU core it transcribes an
hour of audio in about 25 seconds on Parakeet 110M, and it uses a third of the memory of the other engines we measured
on the same model.

*Speak freely.*

## Why tstt

- 🔒 **Private and offline.** Everything runs locally. Turn the Wi-Fi off and it keeps working.
- ⚡ **Fast on one core.** An hour of audio in **~25 s** on one core of an Intel Core Ultra 7 (NVIDIA Parakeet
  110M, 8-bit): 1.9× ONNX Runtime and over 4× the ggml engines on the same model. More threads go further.
- 🪶 **Tiny.** The whole engine is **290–420 KB** (stripped release binary, macOS arm64 / Linux x86-64), with no dependencies beyond
  libc and libm (on macOS, also Apple's built-in Accelerate framework). Models are memory-mapped and load in milliseconds. The Tiny model is a 14 MB file that runs in
  30–36 MiB of RAM.
- 🧩 **Portable.** One binary per architecture picks the best kernels for the CPU at run time (NEON, dotprod,
  FP16, AVX2, AVX-VNNI, AVX-512). The same engine compiles to **WebAssembly** with SIMD.

## Benchmarks

Same model (NVIDIA `parakeet-tdt_ctc-110m`, 8-bit, TDT head), same computer (Intel Core Ultra 7 265K), one CPU core:

<p align="center">
  <img src="docs/assets/benchmark.png" alt="Bar charts. Time to transcribe 1 hour of audio: tstt about 25 s, ONNX Runtime about 47 s, transcribe.cpp about 2 min 10 s, parakeet.cpp about 2 min 15 s. Peak memory on a 35 s clip: tstt 131 MB, ONNX Runtime 427 MB, transcribe.cpp 415 MB, parakeet.cpp 356 MB." width="640">
</p>

| Engine | Time for 1 h of audio | RTF | Peak memory (35 s clip) | WER clean / other |
|---|---:|---:|---:|---:|
| **tstt** | **~25 s** | **0.0068** | **131 MiB** | 2.40 / 5.30 |
| ONNX Runtime (sherpa-onnx) | ~47 s | 0.01305 | 427 MiB | 2.48 / 5.33 |
| transcribe.cpp | ~2 min 10 s | 0.036 | 415 MiB | 2.37 / 5.20 |
| parakeet.cpp | ~2 min 15 s | 0.0375 | 356 MiB | 2.36 / 5.19 |

Median of 3 runs over 22 minutes of LibriSpeech; WER on the full LibriSpeech test sets. The ggml engines (and the
memory figures of the other engines) come from an earlier pass on the same machine than the final tstt build, and the
131 MiB is from the build just before it; the final build uses 138 MiB by default (130 MiB with `--no-pos-cache`).
All of that, the thread scaling, Apple M2 and WebAssembly numbers, and the methodology are in
**[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**.

### Multilingual: Cohere Transcribe 2 Nano (456M, 8-bit)

Same checkpoint (`CohereLabs/cohere-transcribe-2.0-nano`, 14 languages, 8-bit), median of 3 runs over 20 LibriSpeech
clips (183.6 s of audio):

<p align="center">
  <img src="docs/assets/benchmark-cohere.png" alt="Bar charts for Cohere Transcribe 2 Nano (456M, 8-bit). Time for 1 hour of audio on Apple M2: tstt CPU 4 threads about 57 s, transcribe.cpp Metal GPU about 1 min 28 s, tstt CPU 1 thread about 2 min 22 s, transcribe.cpp CPU 4 threads about 3 min 28 s, mlx-audio Metal GPU about 4 min 34 s. On Intel Core Ultra 7 265K CPU: tstt AVX-VNNI 8 threads about 35 s, 4 threads about 40 s, AVX2 8 threads about 51 s, AVX-VNNI 1 thread about 2 min 14 s." width="640">
</p>

| Engine | Machine / backend | Time for 1 h | Speed | File / load |
|---|---|---:|---:|---|
| **tstt** int8 | Core Ultra 7 265K, CPU 8t (AVX-VNNI) | **~35 s** | **103.9×** | 446 MB / 2.0 ms |
| **tstt** int8 | Core Ultra 7 265K, CPU 4t (AVX-VNNI) | **~40 s** | **90.1×** | 446 MB / 2.0 ms |
| **tstt** int8 | Apple M2, CPU 4t | **~57 s** | **63.3×** | 446 MB / 3.2 ms |
| transcribe.cpp Q8_0 | Apple M2, Metal GPU | ~1 min 28 s | 41.0× | 503 MB / 478 ms |
| **tstt** int8 | Apple M2, CPU 1t | ~2 min 22 s | 25.4× | 446 MB / 3.2 ms |
| transcribe.cpp Q8_0 | Apple M2, CPU 4t | ~3 min 28 s | 17.3× | 503 MB / 478 ms |
| mlx-audio 8-bit | Apple M2, Metal GPU | ~4 min 34 s | 13.1× | 568 MB / ~1.5 s |

On Indian-accented English ([Svarah](https://huggingface.co/datasets/ai4bharat/Svarah), 9.6 h, 117 speakers), Cohere
Transcribe 2 Nano in tstt scores 6.85% WER, close to Whisper large-v3 (6.41%) at under a third of its size and ahead
of Whisper large-v3-turbo (7.45%), scored with the same script.

On a 10 s clip, tstt uses a 12.5 MiB work arena (~13 MiB peak dirty RAM with mmap'd int8 weights). Full numbers,
AVX2 (`--no-vnni`), and 14-language FLEURS accuracy are in
**[docs/BENCHMARKS.md](docs/BENCHMARKS.md#cohere-transcribe-2-nano-456m-multilingual)**.

### Whisper (OpenAI): tiny to large-v3-turbo

The same Whisper checkpoints as whisper.cpp, both greedy, 8-bit weights, compute time without load:

| Model | 5 min of audio, 8 threads: tstt / whisper.cpp | Peak memory: tstt / whisper.cpp | WER, 20 clips: tstt / whisper.cpp |
|---|---:|---:|---:|
| tiny | **1.26 s** / 3.81 s (3.0×) | **88** / 232 MiB | 6.34 / 6.34% |
| base | **2.63 s** / 7.17 s (2.7×) | **145** / 292 MiB | 2.68 / 1.95% |
| small | **11.5 s** / 25.1 s (2.2×) | **390** / 537 MiB | 0.73 / 0.73% |
| large-v3-turbo | **19.4 s** / 62.2 s (3.2×) | **921** / 1,146 MiB | 0.24 / 0.24% |

AMD EPYC Turin, 8 cores, AVX-512; whisper.cpp's faster of f16 and Q8_0 for time, its Q8_0 for memory. On one core tstt
is 3.1 to 5.0× faster. On an Apple M2 with 4 threads tstt's CPU run beats whisper.cpp on the M2's GPU (Metal): base, 20
clips, 2.84 s against 3.55 s. Details, every thread count and the caveats: **[docs/BENCHMARKS.md](docs/BENCHMARKS.md#whisper-openai)**.

### Parakeet TDT 0.6B (NVIDIA): v2 English, v3 25 languages

The same `nvidia/parakeet-tdt-0.6b-v2` checkpoint in four engines, 8-bit weights, greedy TDT, compute time without load:

| Engine | 5 min of audio, 8 threads | 20 clips, 1 thread | Peak memory (5 min) |
|---|---:|---:|---:|
| **tstt** | **3.9 s** | **6.6 s** | **973 MiB** |
| transcribe.cpp 0.6.0 (ggml) | 11.8 s (3.0×) | 37.4 s (5.7×) | 2,372 MiB |
| parakeet.cpp (ggml) | 29.4 s (7.6×) | 38.7 s (5.8×) | 5,972 MiB |
| ONNX Runtime 1.28.2 (sherpa-onnx) | 32.3 s (8.4×) | 16.0 s (2.4×) | 3,831 MiB |

AMD EPYC Turin, 8 cores, AVX-512; best of 3 to 8 runs. All four engines score the same on these files (WER 0.24% on the
20 clips). On full LibriSpeech tstt scores 1.63% / 3.20% (test-clean / other) for v2 and 1.93% / 3.55% for v3, against
NVIDIA's 1.69% / 3.19% and 1.93% / 3.59%. Unquantized, tstt gives the same text as NeMo on 200 of 200 test clips.
Details and the caveats: **[docs/BENCHMARKS.md](docs/BENCHMARKS.md#parakeet-tdt-06b-nvidia)**.

## Quick start

You need a C compiler and `make`. Converting a model also needs Python 3.10+ (once).

**1. Get the code, build and test**

```sh
git clone https://github.com/spelabs-ai/tstt.git
cd tstt
make          # build/tstt, plus a portable scalar reference build
make test     # kernel tests on every SIMD table, loader fuzzing and WAV edge cases (also under ASan + UBSan)
```

**2. Get a model.** tstt does not ship model weights: download NVIDIA's checkpoint and convert it.

```sh
uv venv -p 3.13 .venv && uv pip install -p .venv/bin/python numpy pyyaml torch
# (without uv: python3 -m venv .venv && .venv/bin/pip install numpy pyyaml torch)

mkdir -p models/tiny
curl -fL https://huggingface.co/nvidia/stt_en_conformer_ctc_small/resolve/main/stt_en_conformer_ctc_small.nemo \
  -o models/tiny.nemo && tar -xf models/tiny.nemo -C models/tiny
.venv/bin/python tools/convert.py models/tiny models/tiny.q8.tstt --quant q8 --fold-ln
```

For the more accurate model (437 MB download, 117 MB converted):

```sh
mkdir -p models/accurate
curl -fL https://huggingface.co/nvidia/parakeet-tdt_ctc-110m/resolve/main/parakeet-tdt_ctc-110m.nemo \
  -o models/accurate.nemo && tar -xf models/accurate.nemo -C models/accurate
.venv/bin/python tools/convert.py models/accurate models/accurate.q8.tstt --quant q8 --fold-ln --tdt
```

For the multilingual model (Cohere Transcribe 2 Nano, 14 languages, 446 MB converted):

```sh
# download config.json, generation_config.json, processor_config.json, tokenizer.json, model.safetensors
# from https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano into models/cohere-nano/
.venv/bin/python tools/convert_cohere.py models/cohere-nano models/cohere_nano.q8.tstt --quant q8 --rowsums
```

**3. Transcribe.** Input is a 16 kHz WAV (16-bit PCM or float32, mono or stereo).

```sh
say -o hello.wav --data-format=LEI16@16000 "Speech to text that never leaves your device."   # macOS
# any audio file: ffmpeg -i input.m4a -ar 16000 -ac 1 -c:a pcm_s16le hello.wav

build/tstt -m models/tiny.q8.tstt hello.wav
```

```text
speech to text that never leaves your device
```

The transcript goes to stdout; the engine's info lines (model, kernel table, timing) go to stderr. More options:

```sh
build/tstt -m models/accurate.q8.tstt -t 4 hello.wav              # 4 threads (same output for any thread count)
build/tstt -m models/cohere_nano.q8.tstt -t 4 --lang en hello.wav # Cohere: omit --lang for auto language detection
build/tstt -m models/cohere_nano.q8.tstt -t 4 --chunk long.wav    # split long audio at pauses (30 s chunks)
build/tstt -m models/tiny.q8.tstt a.wav b.wav c.wav               # several files, model loaded once
build/tstt -m models/tiny.q8.tstt -l list.tsv                     # rows: id<TAB>wav_path  ->  id<TAB>transcript
tools/transcribe.sh -m models/tiny.q8.tstt memo.m4a               # macOS: any format afconvert reads
```

**4. Live demo.** Talk into your microphone and watch the text appear (needs [uv](https://docs.astral.sh/uv/)):

```sh
demo/run.sh      # builds the shared library, starts a server on 127.0.0.1:8765 and opens the page
```

The page sends microphone audio to the local server, which re-decodes the current utterance every 250 ms and
finalizes it after 700 ms of silence. Nothing leaves `127.0.0.1`. See [demo/README.md](demo/README.md).

**Use it as a library.** Link `build/libtstt.a` (or `make shared`) and include `src/tstt.h`:

```c
#include <stdio.h>
#include <stdlib.h>
#include "tstt.h"

int main(void) {
    tstt_model *m = tstt_load("models/tiny.q8.tstt");   /* NULL on any error; the file is fully validated */
    if (!m) return 1;
    float *pcm; int n;
    if (tstt_read_wav("hello.wav", &pcm, &n)) return 1;   /* or pass your own 16 kHz mono float samples */
    char text[4096];
    if (tstt_transcribe(m, pcm, n, text, sizeof text) >= 0) puts(text);
    free(pcm);
    tstt_free(m);
    return 0;
}
```

```sh
cc -O2 -std=c99 -Isrc example.c build/libtstt.a -lm -pthread -o example && ./example
```

## Try it in your browser

**https://tstt.spelabs.ai/** is a single page with two tabs. Tap the cube and talk.

- **In browser:** the engine compiled to WebAssembly runs in the tab. Pick **Tiny** (14 MB, fastest), **Accurate**
  (the 110M model, 117 MB) or, on a desktop, **Best** (Cohere Transcribe 2 Nano, 4-bit, 257 MB, 14 languages,
  English by default); it downloads on your first tap and is cached for later visits. With 4 threads (the page makes
  itself cross-origin isolated through its service worker) Accurate runs ~90× real time in Chrome on an M2 (~55×
  Firefox, ~100× Safari's engine), Tiny ~200×, and Best ~30× in Chrome on an x86 desktop, at 6.95% WER on
  Indian-accented English (Svarah) vs 11.04% for Accurate. Audio never leaves the tab.
- **Local app:** the page talks to the native engine on your own computer over `ws://127.0.0.1:8765`. Install and
  start it with one line (see [Local app](#local-app)).

Either way, nothing is sent to a remote server, and the page loads nothing from third parties. To run the page
yourself: `make wasm && python3 web/serve.py` (http://127.0.0.1:8000/). Browser support: Safari cannot use the
Local app tab from the https page (WebKit treats `ws://127.0.0.1` as mixed content), and Chrome asks for permission
to connect to apps on this device. Details, numbers and tests: [docs/WEB.md](docs/WEB.md).

## Local app

The web app's **Local app** tab talks to `tstt serve`, a small server built into the `tstt` binary. It listens on
127.0.0.1 only, answers only the web app's page (any other website gets HTTP 403), and runs the native engine. No
compiler, Python or sudo needed; on macOS or Linux:

```sh
curl -fsSL https://tstt.spelabs.ai/install.sh | sh                   # Tiny model (14 MB)
curl -fsSL https://tstt.spelabs.ai/install.sh | sh -s -- --accurate  # also the Accurate model (117 MB)
curl -fsSL https://tstt.spelabs.ai/install.sh | sh -s -- --multilingual  # also Cohere Transcribe 2 Nano (446 MB)
```

With `--multilingual` the local app uses Cohere Transcribe 2 Nano: 14 languages and far fewer errors on accented
speech (Indian English, Svarah: 6.85% vs 11.04% for Accurate). It transcribes English unless you pick another language in the web app (the menu
appears in the Local app tab) or start it with `tstt serve --lang CODE` (`auto` detects the language).

The script picks the binary for your OS and CPU (about 0.3–0.4 MB, static on Linux), downloads it and the model(s)
from this repository's GitHub release, checks every file's SHA-256, installs into `~/.tstt`, and starts
`tstt serve`. Then open https://tstt.spelabs.ai/ and pick **Local app**. Next time, run
`~/.tstt/bin/tstt serve`. To uninstall: `rm -rf ~/.tstt`. On Windows, run it in WSL.

From a clone, with a model in `models/`: `make && build/tstt serve`. Hosting `web/` on your own domain? Pass
`--allow-origin https://your-domain.example` to `tstt serve` (or `install.sh -s -- --allow-origin ...`). Options:
`tstt serve --help` (`--port`, `--model`, `--lang`, `--allow-origin`, `--threads`, ...). Details, security notes and numbers are
in [docs/WEB.md](docs/WEB.md#the-local-app-tstt-serve).

| Local app on | Status |
|---|---|
| macOS, Apple silicon | ✅ installer, browser tests (both models) on an M2 |
| macOS, Intel | 🟡 cross-compiled; runs under Rosetta 2, not tried on an Intel Mac |
| Linux x86-64 | ✅ installer + WebSocket client under WSL2 (Ubuntu 24.04, Core Ultra 7 265K); static binary |
| Linux arm64 | 🟡 static binary; installer + WebSocket client in an arm64 Alpine container on the M2, not on a Pi |
| Windows | ❌ no native build yet: use WSL2 |

## Platforms

| Platform | Status |
|---|---|
| macOS, Apple silicon (arm64) | ✅ developed and benchmarked on an M2 |
| Linux x86-64 (AVX2, AVX-VNNI) | ✅ tested and benchmarked under WSL2 (Ubuntu 24.04, gcc 13) on an Intel Core Ultra 7 265K |
| Linux arm64 | 🟡 `make test` passes in an arm64 Debian 12 container; the ARMv8.0 path (no dotprod) checked under QEMU as a Cortex-A72. Not run on real hardware |
| x86-64 without AVX2 | 🟡 baseline kernels selected automatically; tested under Rosetta 2 only |
| WebAssembly (WASI) | ✅ Node 22+ ([docs/WASM.md](docs/WASM.md)) and the browser ([web app](docs/WEB.md); tested in desktop Chrome (macOS, Windows), Firefox and WebKit through Playwright; not yet in real Safari or on phones) |
| Windows (native) | ❌ not yet: use WSL2 (MSVC lacks the POSIX threads/clock APIs used; MinGW untried) |
| Phones, Raspberry Pi, microcontrollers | 🔭 planned, see the [roadmap](#roadmap) |

## Models

tstt runs NVIDIA's open NeMo models and Cohere's open Transcribe 2 models. We built the engine, not the models; all
credit for them goes to NVIDIA and Cohere.

| | Tiny | Accurate | Multilingual |
|---|---|---|---|
| Model | [stt_en_conformer_ctc_small](https://huggingface.co/nvidia/stt_en_conformer_ctc_small) | [parakeet-tdt_ctc-110m](https://huggingface.co/nvidia/parakeet-tdt_ctc-110m) | [cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) |
| Languages | English | English | **14 languages** + auto-detect |
| Size | 13M params, **14 MB** (int8) | 114M params, 117 MB (int8) | 456M params, 446 MB (int8) |
| Memory | ~30–36 MiB (35 s clip) | ~130–138 MiB (35 s clip) | ~12.5 MiB arena / ~13 MiB dirty (10 s) |
| Accuracy | 3.5% / 7.9% (LS clean / other) | **2.4%** / 5.3% (LS clean / other) | 2.8% (200-clip LS clean), 10.5% avg (14-lang) |
| Indian English (Svarah) | 18.7% | 11.0% | **6.85%** (Whisper large-v3: 6.41%) |
| 1 h of audio (Core Ultra 7) | ~12 s (1 core) | ~25 s (1 core) | ~2 min 14 s (1 core), ~35 s (8 cores) |
| Licence | CC-BY-4.0 (NVIDIA) | CC-BY-4.0 (NVIDIA) | Apache-2.0 (Cohere) |

Cohere Transcribe 2 Nano covers Arabic (`ar`), Chinese (`zh`), Dutch (`nl`), English (`en`), French (`fr`), German
(`de`), Greek (`el`), Italian (`it`), Japanese (`ja`), Korean (`ko`), Polish (`pl`), Portuguese (`pt`), Spanish (`es`),
and Vietnamese (`vi`), with automatic language detection (`--lang auto` or omit `--lang`) plus `--clean` (default) and
`--verbatim` modes.

**Whisper.** Any `openai/whisper-*` checkpoint from Hugging Face (tiny, base, small, medium, large-v3, large-v3-turbo and
the `.en` models) converts with `tools/convert_whisper.py`: 99 languages with detection, and `--task translate` for
speech in any language to English text. Long files go through `--chunk`. MIT licence (OpenAI).

**Parakeet TDT 0.6B.** [parakeet-tdt-0.6b-v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) (English) and
[parakeet-tdt-0.6b-v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) (25 European languages, detected
automatically) convert with `tools/convert.py --tdt`: 600M parameters, 623 / 646 MB in int8, punctuation and capitals.
CC-BY-4.0 (NVIDIA).

**The source repository does not include the weights**: you download them from NVIDIA or Cohere and convert them
yourself. The one exception is the [local app](#local-app) installer: its GitHub release carries the two converted
NVIDIA int8 files (`tiny.q8.tstt`, `accurate.q8.tstt`) with NVIDIA's attribution and the CC-BY-4.0 notice
(`MODELS-LICENSE.txt`). If you share converted files, keep the upstream attribution and licence. Formats (f32, f16,
int8, int4), conversion options and the file format: [docs/MODELS.md](docs/MODELS.md).

## How it works

```mermaid
flowchart LR
    A["🎙️ 16 kHz audio"] --> B["log-mel<br/>front end"]
    B --> C["int8 Conformer /<br/>FastConformer encoder"]
    C --> D["CTC, TDT, or<br/>Transformer decoder"]
    D --> E["📝 text"]
    M[("model.tstt<br/>memory-mapped")] -.-> C
    K["CPU check at load:<br/>NEON · dotprod · FP16<br/>AVX2 · AVX-VNNI · AVX-512"] -.-> C
```

- **No framework.** A log-mel front end (80/128-bin NeMo and 128-bin Cohere), the Conformer / FastConformer encoders, and
  greedy CTC, TDT, or Transformer decoding, in plain C99. Cohere support is compiled in by default on native builds
  (`-DTSTT_COHERE`) and omitted from the default WASM library, so the browser binary does not grow by a byte; the web
  app loads a separate Cohere build only for its Best model.
- **int8 everywhere it matters.** Weights are int8 per output channel; activations are quantized on the fly, and
  even the attention products run in int8. The integer arithmetic is exact, so the speed-ups never change the result.
- **Runtime CPU dispatch.** The kernels are compiled once per instruction set and the best table is chosen when the
  model loads, so one portable binary uses `sdot` on Apple silicon and `vpdpbusd` (AVX-VNNI) on recent Intel CPUs.
- **Memory-mapped weights.** The `.tstt` file is used in place: loading is a map plus validation, and the OS shares
  the pages between processes.
- **Deterministic threads.** Work is split so that every output is computed the same way, so transcripts are
  bit-identical for any thread count.
- **Treats model files as untrusted.** Every size, offset and shape is checked at load, and the loader is fuzzed
  under AddressSanitizer in `make test`.

The details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Limitations

- **Offline, not streaming.** All models see the whole utterance (full-context attention). The live demo re-decodes the
  current utterance, which is cheap but not true streaming.
- **Long recordings:** encoder attention cost grows with the square of the length, and Cohere single calls are capped
  at 35 s (`tstt_transcribe` accepts up to one hour). Pass `--chunk` (or call `tstt_transcribe_chunked`) to split long
  files on low-energy pauses (default 30 s for Cohere, 20 s for NeMo); chunked transcription has no one-hour limit.
- **16 kHz WAV input only;** there is no resampler in the engine (use `ffmpeg` or `afconvert`).
- **Languages and audio quality:** Tiny and Accurate are English only; Cohere Transcribe 2 Nano supports 14 languages.
  Accuracy is lower on noisy, accented or telephone audio than on clean read speech.
- **Greedy decoding** only: no beam search, no language model, no timestamps yet. For Whisper this also means no
  temperature fallback; a repetition guard stops the decoding loops greedy Whisper can fall into.
- **Cohere punctuation guard.** On some audio, often audiobooks, Cohere Transcribe 2 Nano drifts into lowercase text
  with no punctuation that also drops numbers. tstt adds punctuation back when the model goes too long without any, so
  on that audio its output differs from the reference implementation. Normal speech is unaffected. Pass
  `--no-style-guard` (`TSTT_FLAG_NO_STYLE_GUARD`) for the plain model output. Numbers the model already skipped are not
  recovered.

## Roadmap

| | Status |
|---|---|
| A streaming model (chunked attention, results while you speak) | 🔭 planned |
| Phones (iOS, Android) | 🔭 planned |
| Raspberry Pi (tested on real hardware) | 🔭 planned |
| Microcontrollers (ESP32-S3 class: int4 kernels, static memory) | 🔭 planned |
| Native Windows build | 🔭 planned |
| Chunking for long audio, timestamps | 🔭 planned |

Nothing in this table works today. If one of these matters to you, open an issue.

## Contributing

Bug reports, platform test results and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md): in short,
`make test` must pass, and a change that touches the kernels or the model code must keep transcripts bit-identical
(or explain why not).

## License

The tstt engine is released under the [MIT License](LICENSE). The models are NVIDIA's (CC-BY-4.0) and Cohere's
(Apache-2.0, see [Models](#models)) and are licensed separately; tstt does not ship model weights.

<p align="center">
  <img src="docs/assets/endcard.png" alt="Speak freely. tstt, on your device, from SPE Labs." width="560"><br>
  Made by <b>SPE Labs</b>.
</p>
