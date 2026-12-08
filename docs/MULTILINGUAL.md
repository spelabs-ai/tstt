# Multilingual Models & Live Language Whitelist in `tstt`

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/morpux/tstt/blob/feat/multilingual-whitelist/notebooks/convert_multilingual_tstt.ipynb)

`tstt` ships with English-only release models (`stt_en_conformer_ctc_small` and `parakeet-tdt_ctc-110m`), but its C99 FastConformer engine and `tools/convert.py` already match **NVIDIA's open 10-language FastConformer Hybrid Large P&C** checkpoint (`80` mel bands, `dw_striding x8`, `d_model=512`, `L=17`, `aux_ctc`) with zero retraining required.

---

## 1. Convert NVIDIA's 10-Language Model to `.q8.tstt` (~111.6 MB)

Model: **`nvidia/nemo/stt_multilingual_fastconformer_hybrid_large_pc`** (v1.21.0, ~114M params, CC-BY-4.0, trained on ~20,000 hours across 10 languages: `by`, `de`, `en`, `es`, `it`, `ru`, `ua`, `fr`, `hr`, `pl`).

### Option A — Google Colab (recommended, ~20s on free CPU, no local PyTorch)
Click the badge above or open [`notebooks/convert_multilingual_tstt.ipynb`](../notebooks/convert_multilingual_tstt.ipynb) directly in Colab to generate and download `multi.q8.tstt` (~111.6 MB).

### Option B — Local CLI
```sh
# 1. Build tstt (C99, AVX2/NEON/WASM)
make -j
make shared -j

# 2. Download the official NVIDIA NGC checkpoint (~450 MB, no API key needed)
mkdir -p models/multi
curl -fL \
  "https://api.ngc.nvidia.com/v2/models/nvidia/nemo/stt_multilingual_fastconformer_hybrid_large_pc/versions/1.21.0/files/stt_multilingual_fastconformer_hybrid_large_pc.nemo" \
  -o models/multi.nemo
tar -xf models/multi.nemo -C models/multi

# 3. Convert the CTC branch to per-channel int8 with folded LayerNorm (~111.6 MB)
python3 tools/convert.py models/multi models/multi.q8.tstt --quant q8 --fold-ln

# 4. Run inference on 16 kHz mono WAV (no Python or PyTorch at runtime)
./build/tstt -m models/multi.q8.tstt -t 4 sample_es.wav
```

### Measured Performance (x86-64 AVX2, 4 threads)
- **File size:** `111.6 MB` (`107 MiB`, 476 tensors, `int8` per-channel)
- **Load time (`mmap`):** `~0.8 ms`
- **Compute:** `~19 ms` per 1.0 s of audio (`RTF ~0.018`, >50× real-time on CPU, 0 VRAM)
- **Working heap:** `~2.6 MiB`

---

## 2. Live Language Whitelist (Prevent Cross-Language Confusion)

Because the 10-language model uses NVIDIA NeMo's `AggregateTokenizer`, each language occupies an **exact contiguous block of 256 tokens** inside the 2,560-token vocabulary (verified directly from `multi.q8.tstt`):

| Block | Token Range | Code | Language |
| :---: | :---: | :---: | :--- |
| 0 | `0 .. 255` | `by` | Belarusian |
| 1 | `256 .. 511` | `de` | German |
| 2 | `512 .. 767` | `en` | English |
| 3 | `768 .. 1023` | `es` | Spanish |
| 4 | `1024 .. 1279` | `it` | Italian |
| 5 | `1280 .. 1535` | `ru` | Russian |
| 6 | `1536 .. 1791` | `ua` | Ukrainian |
| 7 | `1792 .. 2047` | `fr` | French |
| 8 | `2048 .. 2303` | `hr` | Croatian |
| 9 | `2304 .. 2559` | `pl` | Polish |

*(Token `2560` is the CTC blank symbol and is always kept enabled.)*

### Dynamic C99 API (zero reload, applied on the next decode call)

Apply the included C99 patch (`git apply patches/live-token-mask.patch && make && make shared`) to add three functions to `src/tstt.h`:

```c
int tstt_vocab_size(const tstt_model *m);
int tstt_set_token_mask(tstt_model *m, const uint8_t *mask, int n_vocab);
int tstt_state_set_token_mask(tstt_state *st, const uint8_t *mask, int n_vocab);
```

- Pass a `n_vocab`-byte array (`1` = allowed token, `0` = suppressed token).
- Pass `NULL` (or `n_vocab == 0`) to clear the whitelist and allow all 10 languages again.
- Works for both **CTC** and **TDT** greedy decoding, and propagates automatically to worker states in `tstt_transcribe_chunked()`.

### Example in Python (`ctypes`, zero dependencies)

```python
import ctypes

lib = ctypes.CDLL("./build/libtstt.so")
lib.tstt_load.argtypes = [ctypes.c_char_p]
lib.tstt_load.restype = ctypes.c_void_p
lib.tstt_vocab_size.argtypes = [ctypes.c_void_p]
lib.tstt_vocab_size.restype = ctypes.c_int
lib.tstt_set_token_mask.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
lib.tstt_set_token_mask.restype = ctypes.c_int

model = lib.tstt_load(b"models/multi.q8.tstt")
n_vocab = lib.tstt_vocab_size(model)  # 2560

# Restrict dynamically to Spanish (768..1024) + English (512..768)
mask = bytearray(n_vocab)
for i in range(512, 1024):
    mask[i] = 1
lib.tstt_set_token_mask(model, bytes(mask), n_vocab)

# Later, switch live to Spanish-only or clear the filter without reloading:
# lib.tstt_set_token_mask(model, None, 0)
```

---

## 3. Licensing & Attribution

- **`tstt` engine & C99 whitelist additions:** MIT License (upstream: [`spelabs-ai/tstt`](https://github.com/spelabs-ai/tstt)).
- **Converted weights (`multi.q8.tstt`):** Derived from NVIDIA's `stt_multilingual_fastconformer_hybrid_large_pc`, licensed separately under **CC-BY-4.0** by NVIDIA. Keep NVIDIA's attribution and CC-BY-4.0 notice if you redistribute converted `.tstt` files.
