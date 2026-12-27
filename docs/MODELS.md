# Models

tstt runs NVIDIA's open NeMo checkpoints and Cohere's open Transcribe 2 (`cohere_asr_v2`) checkpoints after a one-time
conversion to its own `.tstt` file. **The source repository does not include any model weights**: you download the
checkpoint from Hugging Face and convert it locally. The exception is the local app installer (README, "Local app"):
the GitHub release it downloads from carries `tiny.q8.tstt` and `accurate.q8.tstt`, converted with the commands below
(`.github/workflows/release.yml`), with NVIDIA's attribution and the CC-BY-4.0 notice in `MODELS-LICENSE.txt` (written
by `tools/release.sh`).

| | Tiny | Accurate | Multilingual (Cohere) |
|---|---|---|---|
| Checkpoint | [`nvidia/stt_en_conformer_ctc_small`](https://huggingface.co/nvidia/stt_en_conformer_ctc_small) | [`nvidia/parakeet-tdt_ctc-110m`](https://huggingface.co/nvidia/parakeet-tdt_ctc-110m) | [`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) |
| Architecture | Conformer, 16 blocks, d = 176, CTC | FastConformer, 17 blocks, d = 512, TDT (+ auxiliary CTC head) | FastConformer (RoPE, SwiGLU), 24 enc (d = 768) + 4 dec (d = 1024, GQA) |
| Parameters | 13.2M | 114M | 456M total (442.6M transcription) |
| Languages | English | English | 14 languages + auto-detect |
| Licence | CC-BY-4.0 | CC-BY-4.0 | Apache-2.0 |
| Upstream download | 47 MB (`.nemo`) | 437 MB (`.nemo`) | ~915 MB (bf16 `.safetensors`) |
| `.tstt` int8 | 13.9 MB | 116.5 MB (117.2 MB with row sums) | 444.8 MB (445.9 MB with row sums) |
| Accuracy (int8) | 3.49 / 7.89 (LS clean / other) | 2.40 / 5.30 (LS clean / other) | 2.79 (200-clip LS clean), 10.54 avg (28-clip 14-lang FLEURS) |
| Memory | ~30–36 MiB (35 s clip) | ~130–138 MiB (35 s clip) | 12.5 MiB work arena / ~13 MiB dirty (10 s clip) |

The two NVIDIA checkpoints are published under the
[Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/) licence, and Cohere Transcribe 2 Nano
is published under the [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) licence (as stated on their model
cards). If you distribute a converted `.tstt` file, keep the upstream attribution and licence. Check each model card
for the current terms.

Tiny and Accurate are English-only. Cohere Transcribe 2 Nano supports 14 languages: Arabic (`ar`), Chinese (`zh`),
Dutch (`nl`), English (`en`), French (`fr`), German (`de`), Greek (`el`), Italian (`it`), Japanese (`ja`), Korean
(`ko`), Polish (`pl`), Portuguese (`pt`), Spanish (`es`), and Vietnamese (`vi`). Accuracy on noisy, accented or
telephone audio is lower than on clean read speech.

## Converting

The converter needs Python 3.10+ with `numpy`, `pyyaml` and `torch` (CPU-only is fine). The C engine itself needs
none of this.

```sh
uv venv -p 3.13 .venv && uv pip install -p .venv/bin/python numpy pyyaml torch
# or: python3 -m venv .venv && .venv/bin/pip install numpy pyyaml torch
#     (on Linux, add --index-url https://download.pytorch.org/whl/cpu to avoid the CUDA build)

# Tiny
mkdir -p models/tiny
curl -fL https://huggingface.co/nvidia/stt_en_conformer_ctc_small/resolve/main/stt_en_conformer_ctc_small.nemo \
  -o models/tiny.nemo && tar -xf models/tiny.nemo -C models/tiny
.venv/bin/python tools/convert.py models/tiny models/tiny.q8.tstt --quant q8 --fold-ln

# Accurate (TDT head)
mkdir -p models/accurate
curl -fL https://huggingface.co/nvidia/parakeet-tdt_ctc-110m/resolve/main/parakeet-tdt_ctc-110m.nemo \
  -o models/accurate.nemo && tar -xf models/accurate.nemo -C models/accurate
.venv/bin/python tools/convert.py models/accurate models/accurate.q8.tstt --quant q8 --fold-ln --tdt
# optional, x86 with AVX-VNNI: store the weight row sums so the model loads in ~1 ms instead of ~8 ms
python3 tools/add_rowsums.py models/accurate.q8.tstt models/accurate.q8rs.tstt

# Parakeet TDT 0.6B v2 (English) or v3 (25 European languages): TDT only, so --tdt is required
mkdir -p models/pk06v2
curl -fL https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2/resolve/main/parakeet-tdt-0.6b-v2.nemo \
  -o models/pk06v2.nemo && tar -xf models/pk06v2.nemo -C models/pk06v2
.venv/bin/python tools/convert.py models/pk06v2 models/pk06v2.q8.tstt --quant q8 --fold-ln --tdt

# Multilingual (Cohere Transcribe 2 Nano)
# Download config.json, generation_config.json, processor_config.json, tokenizer.json, model.safetensors
# from https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano into models/cohere-nano/
.venv/bin/python tools/convert_cohere.py models/cohere-nano models/cohere_nano.q8.tstt --quant q8 --rowsums
```

OpenAI Whisper (multilingual and `.en` checkpoints; needs config.json, generation_config.json, preprocessor_config.json,
vocab.json, added_tokens.json and model.safetensors from Hugging Face):

```sh
# https://huggingface.co/openai/whisper-base into models/whisper-base/
.venv/bin/python tools/convert_whisper.py models/whisper-base models/whisper-base.q8.tstt --quant q8 --rowsums
build/tstt -m models/whisper-base.q8.tstt -t 4 --lang en hello.wav      # omit --lang to detect the language
build/tstt -m models/whisper-base.q8.tstt -t 4 --task translate rede.wav  # any language -> English
```

`tools/convert_cohere.py` reads `.safetensors` directly with `numpy` and `torch` (no `transformers` or `safetensors`
package needed). It folds encoder BatchNorm into the depthwise convolutions in fp64, folds the 0.5 Macaron scale into
FFN down projections, folds `1/sqrt(d_k)` into `q_norm`, fuses `encoder_bridge` into decoder cross-attention K/V
(dropping 2.9M parameters and one GEMM per clip), and ties `embed_tokens` and `lm_head` into a single `d.emb.w`
matrix. Pass `--rowsums` to include the 336 int32 `<name>.ws` tensors so x86 AVX-VNNI loads in ~2 ms. For Cohere
456M models, prefer `--quant q8`: `--quant q4` shrinks the file to 257 MB on disk, but unpacking at load allocates
~459 MB of private heap whereas mmap'd `q8` stays at ~13 MiB of dirty RAM. `--q4-grouped` does not keep the weights
4-bit either: it unpacks them to int8 with per-group scales (535 MB peak RSS vs 491 MB without it on x86, and 1.9x
slower in WASM), so it is only useful for A/B measurements. The web app's Best model uses the `q4` file without it:
there is no mmap in a browser, so the 257 MB file stays in WASM memory next to the unpacked int8 weights (~690 MB),
while a `q8` file would need ~480 MB but a 446 MB download.

A `.nemo` file is a tar archive; the converter reads `model_config.yaml`, `model_weights.ckpt` and the vocabulary
from the extracted directory. Conversion takes seconds (int4 with GPTQ: a few minutes). The extracted directory can
be deleted afterwards.

`tools/make_models.sh` builds every Tiny variant (f32, int8, int4) from `models/nemo`.

### Weight formats (`--quant`)

| `--quant` | What is stored | Notes |
|---|---|---|
| `f32` | float32 | the reference; 4× the int8 size |
| `f16` | every matrix-multiply weight as IEEE half | runs on an f16 GEMM on arm64 CPUs with FP16 arithmetic (Apple M-series); elsewhere it is widened to f32 at load, which costs memory: prefer int8 or f32 on x86 |
| `q8` | int8, one f32 scale per output row | **recommended**; use with `--fold-ln` |
| `q4` | 4-bit, one f16 scale per group of 32 (or 16) along K | smaller download; unpacked and requantized to per-channel int8 at load, so it runs at int8 speed with int8 memory. `--gptq data/calib.tsv` uses GPTQ calibration (needs calibration audio, never test data) |

- `--fold-ln` folds each LayerNorm's γ/β into the following linear layer. It is exact in fp32 and helps the
  quantized files.
- `--tdt` (hybrid TDT/CTC checkpoints) adds the TDT head; the engine then decodes with TDT by default and `--ctc`
  selects the CTC head.
- `--group 32|16` sets the int4 group size. When K is not a multiple of 32 the converter falls back to 16 and says so
  (`--strict-group` makes it an error). The Tiny model's d = 176 means most of its matrices use group 16.

The converter also folds, exactly in fp32: xscale √d into the subsampling output layer (if the model uses it),
BatchNorm into the depthwise convolution, the 0.5 macaron factor into FFN linear2, and 1/√d_k into the query
projection and the positional biases.

Supported: NeMo Conformer-CTC with `striding` ×4 subsampling, FastConformer with `dw_striding` ×8 subsampling (CTC or
hybrid TDT/CTC), and Cohere Transcribe 2 (`cohere_asr_v2`, via `tools/convert_cohere.py`). Both converters reject
unsupported variants with an assertion (another preprocessor, limited attention context, causal convolutions, ...).
Other checkpoints of these families (including larger `cohere_asr_v2` checkpoints) should work when converted, though
only the three checkpoints above have been tested end to end.

## The `.tstt` file format

Little-endian:

1. **Header:** `TSTT`, version (u32), tensor count (u32), 16 hyper-parameters (u32).
2. **Directory:** one 128-byte entry per tensor: name (64 bytes, NUL-terminated), dtype, ndim, shape[4], group size,
   data offset and size, scale offset and size.
3. **Data.** Every tensor starts on a 64-byte boundary, so the engine uses the weights directly from the memory map.

dtypes: 0 = f32; 1 = int8 with one f32 scale per (row, group), per-channel being group = K; 2 = 4-bit, two per byte,
one f16 scale per (row, group); 3 = raw bytes (vocabulary, TDT config, stored row sums); 4 = f16.

Hyper-parameter 13 is the subsampling type (0 = `striding` ×4, 1 = `dw_striding` ×8) and 11 its channel count.
**Version 1** has a CTC head only. **Version 2** (`--tdt`) adds a TDT head: hyper-parameters 14 and 15 are the
prediction-network and joint hidden sizes, and the tensors `tdt.cfg` (max symbols, durations, and the LSTM layer count
when it is not 1), `tdt.gx` (embedding × W_ihᵀ + LSTM biases, one row per previous token), `tdt.whh.w`, `tdt.l<i>.*` for
LSTM layers 2 and up (`[W_ih | W_hh]` and the summed biases), `tdt.pred.*`, `tdt.enc.*` and `tdt.out.*`. Hyper-parameter
5 is the mel bin count (80, or 128 for Parakeet TDT 0.6B). A TDT-only checkpoint (Parakeet TDT 0.6B) has no CTC head
(`dec.*`), so `--ctc` is refused for it.
**Version 3** (`tools/convert_cohere.py`) stores a `cohere_asr_v2` encoder-decoder model: `cohere.cfg` (versioned
architecture parameters, prompt token IDs, and the supported language code table; no token IDs are hardcoded in C),
`tok.meta` (`u16[V]` token classes for normal pieces, special tokens, and `<0xNN>` UTF-8 byte fallbacks), 128-bin
`fe.window` and `fe.fb`, encoder layers `e{i}.*`, decoder layers `d{i}.*` with fused cross-KV, and the single tied
`d.emb.w` matrix.
**Version 4** (`tools/convert_whisper.py`) stores a Whisper model: `whisper.cfg` (architecture, every special token ID, the
language table and the suppressed token lists, all from the checkpoint's own files), `tok.bytes` (each token's raw bytes
with a length prefix), the conv stem `sub.c1` / `sub.c2` as `[out][3 × in]` matrices, encoder layers `e{i}.*`, decoder
layers `d{i}.*` (`s` self-attention, `x` cross-attention, `m` MLP), positions `e.pos` / `d.pos`, and the tied `d.emb.w`.
1/√d_k is folded into the query projections.

`tools/add_rowsums.py` (or `--rowsums` in `convert_cohere.py` and `convert_whisper.py`) adds one raw-bytes tensor `<matrix>.ws` (N little-endian
int32) per int8 per-channel matrix. The version and every existing tensor stay the same, so older engines read these
files and ignore the extra tensors.

### Validation

The file is treated as untrusted input. At load tstt checks: header size and magic; the tensor count against the file
size; every hyper-parameter's range and the front-end constants (80 or 128 mels for v1/v2, 128 mels for v3, n_fft 512,
hop 160, window 400, plus head dimension caps such as `dk <= 256`); for every tensor a NUL-terminated name, a known
dtype, 1–4 dimensions, a byte size matching dtype × shape, a 64-byte-aligned offset inside the file (overflow-safe),
and for quantized tensors a group that divides K with a scale block of exactly the right size; every matrix and vector
shape against the values implied by the hyper-parameters; stored row sums within the range a sum of K int8 values can
have; and a bounded walk over the vocabulary and the `cohere.cfg` / `whisper.cfg` tables. A malformed file returns NULL, never crashes;
`make test` runs crafted-file corpora (including v3 `tinycohere` and v4 `tinywhisper`) and random mutations under AddressSanitizer.
