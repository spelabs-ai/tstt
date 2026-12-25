"""Convert a Hugging Face Whisper checkpoint (openai/whisper-*, distil-whisper/*) into a single flat .tstt v4 file.

  python tools/convert_whisper.py /path/to/whisper-base out.tstt --quant f32|f16|q8|q4 [--group 32] [--rowsums]

MODEL_DIR holds config.json, generation_config.json, preprocessor_config.json, vocab.json, added_tokens.json and
model.safetensors (or the sharded *.index.json). Every ID (special tokens, language table, suppressed tokens) comes
from those files; the engine has no built-in token numbers.

Format v4 (little endian, 64-byte aligned blobs, the 76-byte header and 128-byte directory entries of v1-v3):
  header      : 'TSTT' u32 version=4, u32 n_tensors, u32 hparams[16]
  whisper.cfg (dtype 3): u32[29] + (char[4] code, u32 id)[n_langs] + u32[n_suppress] + u32[n_begin_suppress]
                (field order: CFG_FIELDS below and whisper_load in src/whisper.inc)
  tok.bytes   (dtype 3): V tokens, each u8 length + raw bytes (length-prefixed: some tokens contain a 0 byte); special
                and timestamp tokens have length 0
Folds (exact in FP32 up to rounding): 1/sqrt(dk) into every q projection (weights and bias). Convolutions are stored
as [out][kw * in], the layout of the engine's im2col rows. The LM head is tied to d.emb.w (q8 even in --quant q4).
"""
import argparse, json, math, os, re, struct, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convert_cohere import load_safetensors, q4, q8, slaney_mel_filter_bank

CFG_FIELDS = ("cfg_ver", "arch", "L_enc", "d", "H_enc", "dff_enc", "n_mel", "n_fft", "hop", "win", "n_ctx_enc",
              "L_dec", "H_dec", "dff_dec", "n_ctx_dec", "V", "multilingual", "sot", "eot", "transcribe", "translate",
              "no_speech", "no_timestamps", "ts_begin", "max_new", "n_langs", "n_suppress", "n_begin_suppress", "reserved")


def load_weights(model_dir):
    idx = os.path.join(model_dir, "model.safetensors.index.json")
    if not os.path.exists(idx):
        return load_safetensors(os.path.join(model_dir, "model.safetensors"))
    sd = {}
    for f in sorted(set(json.load(open(idx))["weight_map"].values())):
        sd.update(load_safetensors(os.path.join(model_dir, f)))
    return sd


def byte_decoder():
    """Inverse of GPT-2's bytes_to_unicode(): the printable stand-in character of each byte -> the byte."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out")
    ap.add_argument("--quant", choices=["f32", "f16", "q8", "q4"], default="q8")
    ap.add_argument("--group", type=int, default=32)
    ap.add_argument("--keep-f32", default="", metavar="REGEX", help="matrices to leave in f32 (A/B of quantized files)")
    ap.add_argument("--rowsums", action="store_true", help="also write <name>.ws int32 row sums for x86 AVX-VNNI")
    args = ap.parse_args()
    rd = lambda f: json.load(open(os.path.join(args.model_dir, f), encoding="utf-8"))
    cfg, gen, pre = rd("config.json"), rd("generation_config.json"), rd("preprocessor_config.json")
    vocab, added = rd("vocab.json"), rd("added_tokens.json")

    assert cfg["model_type"] == "whisper" and cfg["activation_function"] == "gelu" and not cfg.get("scale_embedding")
    d, V, n_mel = cfg["d_model"], cfg["vocab_size"], cfg["num_mel_bins"]
    L_enc, H_enc, dff_enc = cfg["encoder_layers"], cfg["encoder_attention_heads"], cfg["encoder_ffn_dim"]
    L_dec, H_dec, dff_dec = cfg["decoder_layers"], cfg["decoder_attention_heads"], cfg["decoder_ffn_dim"]
    n_ctx_enc, n_ctx_dec = cfg["max_source_positions"], cfg["max_target_positions"]
    n_fft, hop = pre["n_fft"], pre["hop_length"]
    assert pre["sampling_rate"] == 16000 and pre["feature_size"] == n_mel and pre["nb_max_frames"] == 2 * n_ctx_enc
    assert d % 16 == 0 and d // H_enc % 16 == 0 and d // H_dec % 16 == 0 and dff_enc % 16 == 0 and dff_dec % 16 == 0

    # tokens: ids from added_tokens.json / generation_config.json only
    ids = dict(added); ids.update({k: v for k, v in vocab.items() if k.startswith("<|") and k.endswith("|>")})
    def tid(*names):
        for n in names:
            if n in ids: return int(ids[n])
        raise SystemExit(f"token not found: {names}")
    sot, eot, no_ts = int(gen["decoder_start_token_id"]), int(gen["eos_token_id"]), int(gen["no_timestamps_token_id"])
    assert sot == tid("<|startoftranscript|>") and eot == tid("<|endoftext|>") and no_ts == tid("<|notimestamps|>")
    transcribe, translate = tid("<|transcribe|>"), tid("<|translate|>")
    no_speech = tid("<|nospeech|>", "<|nocaptions|>")
    multilingual = int(bool(gen.get("is_multilingual", True)))
    langs = [(k[2:-2], int(v)) for k, v in gen["lang_to_id"].items()] if multilingual else []
    langs.sort(key=lambda t: t[1])
    assert all(len(c.encode("ascii")) <= 4 for c, _ in langs)
    suppress = sorted({int(t) for t in gen["suppress_tokens"] or [] if 0 <= t < V})
    begin = sorted({int(t) for t in gen["begin_suppress_tokens"] or [] if 0 <= t < V})
    ts_begin = no_ts + 1  # every id from here on is a timestamp <|0.00|> ... <|30.00|>
    max_new = n_ctx_dec // 2
    dec = byte_decoder()
    toks = [b""] * V
    for piece, i in vocab.items():
        if i < V and piece not in ids: toks[i] = bytes(dec[c] for c in piece)
    assert max(map(len, toks)) < 256
    assert set(range(min(sot, eot))) <= set(vocab.values()), "a text token is missing from vocab.json"
    print(f"V={V} multilingual={multilingual} sot={sot} eot={eot} transcribe={transcribe} translate={translate} "
          f"no_speech={no_speech} no_timestamps={no_ts} langs={len(langs)} suppress={len(suppress)} begin={begin}")

    sd = load_weights(args.model_dir)
    sd = {(k if k.startswith("model.") else "model." + k): v for k, v in sd.items()}
    T, used = {}, set()
    def g(n):
        used.add("model." + n)
        return sd["model." + n].astype(np.float32)
    def put(name, a, q=False):
        T[name] = (np.ascontiguousarray(a, dtype=np.float32), q)

    n = np.arange(n_fft, dtype=np.float64)
    put("fe.window", 0.5 - 0.5 * np.cos(2 * np.pi * n / n_fft))      # torch.hann_window(n_fft): periodic
    put("fe.fb", slaney_mel_filter_bank(n_fft, n_mel, 16000))
    for i, (o, k_in) in enumerate((("sub.c1", n_mel), ("sub.c2", d)), 1):
        w = g(f"encoder.conv{i}.weight")                             # [d][in][3]
        assert w.shape == (d, k_in, 3)
        put(o + ".w", w.transpose(0, 2, 1).reshape(d, 3 * k_in), True)
        put(o + ".b", g(f"encoder.conv{i}.bias"))
    pos = g("encoder.embed_positions.weight"); assert pos.shape == (n_ctx_enc, d); put("e.pos", pos)

    def attn(src, o, H):
        s = 1.0 / math.sqrt(d // H)
        put(o + "q.w", g(src + "q_proj.weight") * np.float32(s), True); put(o + "q.b", g(src + "q_proj.bias") * np.float32(s))
        put(o + "k.w", g(src + "k_proj.weight"), True)
        put(o + "v.w", g(src + "v_proj.weight"), True); put(o + "v.b", g(src + "v_proj.bias"))
        put(o + "o.w", g(src + "out_proj.weight"), True); put(o + "o.b", g(src + "out_proj.bias"))
    def ln(src, o):
        put(o + ".g", g(src + ".weight")); put(o + ".b", g(src + ".bias"))
    def mlp(p, o):
        ln(p + "final_layer_norm", o + "m.ln")
        for a, b in (("fc1", "m.up"), ("fc2", "m.down")):
            put(o + b + ".w", g(p + a + ".weight"), True); put(o + b + ".b", g(p + a + ".bias"))
    for i in range(L_enc):
        p, o = f"encoder.layers.{i}.", f"e{i}."
        ln(p + "self_attn_layer_norm", o + "s.ln"); attn(p + "self_attn.", o + "s.", H_enc); mlp(p, o)
    ln("encoder.layer_norm", "e.ln")
    for i in range(L_dec):
        p, o = f"decoder.layers.{i}.", f"d{i}."
        ln(p + "self_attn_layer_norm", o + "s.ln"); attn(p + "self_attn.", o + "s.", H_dec)
        ln(p + "encoder_attn_layer_norm", o + "x.ln"); attn(p + "encoder_attn.", o + "x.", H_dec); mlp(p, o)
    ln("decoder.layer_norm", "d.ln")
    pos = g("decoder.embed_positions.weight"); assert pos.shape == (n_ctx_dec, d); put("d.pos", pos)
    emb = g("decoder.embed_tokens.weight"); assert emb.shape == (V, d); put("d.emb.w", emb, True)
    left = [k for k in sd if k not in used and k not in ("model.proj_out.weight",)]
    assert not left, f"unused checkpoint tensors: {left[:5]}"

    entries, blobs, off = [], [], 0
    def add(b):
        nonlocal off
        off = (off + 63) & ~63
        blobs.append((off, b)); s = off; off += len(b)
        return s
    def raw(name, b):
        entries.append((name, 3, (len(b),), 0, add(b), len(b), 0, 0))
    for name, (a, quant) in T.items():
        if not quant or args.quant == "f32" or (args.keep_f32 and re.search(args.keep_f32, name)):
            b = a.astype("<f4").tobytes()
            entries.append((name, 0, a.shape, 0, add(b), len(b), 0, 0))
        elif args.quant == "f16":
            h = a.astype("<f2"); assert np.isfinite(h).all(), f"{name}: f16 overflow"
            entries.append((name, 4, a.shape, 0, add(h.tobytes()), h.nbytes, 0, 0))
        elif args.quant == "q8" or name == "d.emb.w":
            qv, s, G = q8(a); s = s.astype("<f4")
            entries.append((name, 1, a.shape, G, add(qv.tobytes()), qv.nbytes, add(s.tobytes()), s.nbytes))
            if args.rowsums: raw(name + ".ws", qv.astype(np.int32).sum(1).astype("<i4").tobytes())
        else:
            qv, s, G = q4(a, args.group); s = s.astype("<f2")
            entries.append((name, 2, a.shape, G, add(qv.tobytes()), qv.nbytes, add(s.tobytes()), s.nbytes))
    raw("tok.bytes", b"".join(bytes([len(t)]) + t for t in toks))
    vals = dict(cfg_ver=1, arch=1, L_enc=L_enc, d=d, H_enc=H_enc, dff_enc=dff_enc, n_mel=n_mel, n_fft=n_fft, hop=hop,
                win=n_fft, n_ctx_enc=n_ctx_enc, L_dec=L_dec, H_dec=H_dec, dff_dec=dff_dec, n_ctx_dec=n_ctx_dec, V=V,
                multilingual=multilingual, sot=sot, eot=eot, transcribe=transcribe, translate=translate,
                no_speech=no_speech, no_timestamps=no_ts, ts_begin=ts_begin, max_new=max_new, n_langs=len(langs),
                n_suppress=len(suppress), n_begin_suppress=len(begin), reserved=0)
    cb = struct.pack(f"<{len(CFG_FIELDS)}I", *(vals[f] for f in CFG_FIELDS))
    cb += b"".join(struct.pack("<4sI", c.encode("ascii"), i) for c, i in langs)
    cb += struct.pack(f"<{len(suppress) + len(begin)}I", *suppress, *begin)
    raw("whisper.cfg", cb)

    hp = [L_enc, d, H_enc, dff_enc, 0, n_mel, n_fft, hop, n_fft, V, n_ctx_enc, L_dec, H_dec, dff_dec, n_ctx_dec, 0]
    base = (76 + 128 * len(entries) + 63) & ~63
    with open(args.out, "wb") as f:
        f.write(struct.pack("<4sII16I", b"TSTT", 4, len(entries), *hp))
        for name, dt, shape, G, o1, n1, o2, n2 in entries:
            sh = list(shape) + [1] * (4 - len(shape))
            f.write(struct.pack("<64sII4IIIQQQQ", name.encode(), dt, len(shape), *sh, G, 0, base + o1, n1,
                                (base + o2) if n2 else 0, n2))
        for start, b in blobs:
            f.write(b"\0" * (base + start - f.tell()))
            f.write(b)
    print(f"wrote {args.out}: {len(entries)} tensors, {(base + off) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
