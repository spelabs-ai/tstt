"""Convert a Hugging Face Cohere Transcribe 2 (cohere_asr_v2) checkpoint into a single flat .tstt v3 file.
Supports CohereLabs/cohere-transcribe-2.0-nano (442.6M core transcription params; timestamp heads omitted).

  python tools/convert_cohere.py /path/to/cohere-nano out.tstt --quant f32|f16|q8|q4 [--group 32] [--emb-f16] [--rowsums]

Format v3 (little endian, 64-byte aligned blobs, identical 76-byte header + 128-byte directory layout as v1/v2):
  header   : 'TSTT' u32 version=3, u32 n_tensors, u32 hparams[16]
  directory: n_tensors x 128-byte entries
  cohere.cfg (dtype 3): versioned architecture + tokenizer/prompt metadata (no hardcoded IDs in C)
  tok.meta   (dtype 3): u16[V] per-token class: 0x0000 normal, 0xFFFF special (skip), 0x0100|byte fallback
  vocab      (dtype 3): NUL-separated UTF-8 pieces [V]
Exact FP64/FP32 offline folds:
  - encoder.layers.*.conv.batch_norm (eps=1e-5) -> conv.dw.{w,b}
  - encoder.layers.*.feed_forward{1,2}.down_proj *= feed_forward_residual_scale (0.5)
  - encoder/decoder q_norm.weight *= 1 / sqrt(head_dim)
  - decoder cross_attention.{k,v}_proj @ encoder_bridge -> d{i}.x.{k,v}.w [d_dec, d_enc] (saves 2.9M params + 1 GEMM)
RMSNorm weights are kept unfolded; embed_tokens / lm_head are tied into one matrix (d.emb.w, q8 even in --quant q4).
"""
import argparse, json, math, os, struct, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tstt_io import Writer, q4, q8


def slaney_mel_filter_bank(n_fft: int, n_mels: int, sr: int = 16000) -> np.ndarray:
    """Exact match to transformers.audio_utils.mel_filter_bank(..., norm='slaney', mel_scale='slaney')."""
    n_bins = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sr / 2.0, n_bins, dtype=np.float64)

    def hz_to_mel(f):
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = math.log(6.4) / 27.0
        f = np.asarray(f, dtype=np.float64)
        m = f / f_sp
        mask = f >= min_log_hz
        m = np.where(mask, min_log_mel + np.log(np.maximum(f, min_log_hz) / min_log_hz) / logstep, m)
        return m

    def mel_to_hz(m):
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = math.log(6.4) / 27.0
        m = np.asarray(m, dtype=np.float64)
        f = f_sp * m
        mask = m >= min_log_mel
        f = np.where(mask, min_log_hz * np.exp(logstep * (m - min_log_mel)), f)
        return f

    m_min, m_max = float(hz_to_mel(0.0)), float(hz_to_mel(sr / 2.0))
    mel_pts = np.linspace(m_min, m_max, n_mels + 2, dtype=np.float64)
    hz_pts = mel_to_hz(mel_pts)
    fdiff = np.diff(hz_pts)
    ramps = hz_pts[:, None] - fft_freqs[None, :]
    fb = np.zeros((n_mels, n_bins), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        fb[i] = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / (hz_pts[2 : n_mels + 2] - hz_pts[:n_mels])
    fb *= enorm[:, None]
    return fb.astype(np.float32)


def load_safetensors(path: str):
    """Read BF16/F32/F16 tensors from a safetensors file using only struct + torch (no safetensors pkg needed)."""
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        base = 8 + hlen
        out = {}
        for k, info in hdr.items():
            if k == "__metadata__" or k.startswith("aux_ctc.") or k.startswith("preprocessor.") or k.endswith("num_batches_tracked"):
                continue
            s, e = info["data_offsets"]
            f.seek(base + s)
            raw = f.read(e - s)
            dt = info["dtype"]
            if dt == "BF16":
                arr = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(info["shape"]).float().numpy()
            elif dt == "F32":
                arr = np.frombuffer(raw, dtype=np.float32).reshape(info["shape"]).copy()
            elif dt == "F16":
                arr = np.frombuffer(raw, dtype=np.float16).reshape(info["shape"]).astype(np.float32)
            else:
                raise RuntimeError(f"unsupported dtype {dt} for {k}")
            out[k] = arr
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir", help="Directory with config.json, tokenizer.json, processor_config.json, model.safetensors")
    ap.add_argument("out", help="Output .tstt v3 path")
    ap.add_argument("--quant", choices=["f32", "f16", "q8", "q4"], default="q8")
    ap.add_argument("--group", type=int, default=32)
    ap.add_argument("--emb-f16", action="store_true", help="Keep tied embed/lm_head as f16 (A/B test)")
    ap.add_argument("--keep-dec-q8", action="store_true", help="With --quant q4, keep decoder matrices in q8")
    ap.add_argument("--rowsums", action="store_true", help="Also write <name>.ws int32 rowsums for x86 AVX-VNNI")
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(args.model_dir, "config.json")))
    gcfg = json.load(open(os.path.join(args.model_dir, "generation_config.json")))
    pcfg = json.load(open(os.path.join(args.model_dir, "processor_config.json")))
    tok = json.load(open(os.path.join(args.model_dir, "tokenizer.json")))

    assert cfg.get("model_type") == "cohere_asr_v2", f"unsupported model_type {cfg.get('model_type')}"
    ec, dc = cfg["encoder_config"], cfg["decoder_config"]
    fe = pcfg["feature_extractor"]

    L_enc = ec["num_hidden_layers"]
    d_enc = ec["hidden_size"]
    H_enc = ec["num_attention_heads"]
    dk_enc = ec.get("head_dim", d_enc // H_enc)
    dff_enc = ec["intermediate_size"]
    ksz = ec["conv_kernel_size"]
    C = ec["subsampling_conv_channels"]
    n_mel = ec["num_mel_bins"]
    n_fft = fe["n_fft"]
    hop = fe["hop_length"]
    win = fe["win_length"]
    ff_scale = float(ec.get("feed_forward_residual_scale", 0.5))
    rms_eps_enc = float(ec["rms_norm_eps"])
    rope_theta_enc = float(ec["rope_parameters"]["rope_theta"])
    assert ec["subsampling_factor"] == 8 and ec["subsampling_conv_kernel_size"] == 3 and ec["subsampling_conv_stride"] == 2
    assert ec.get("subsampling_act", "silu") == "silu" and ec.get("hidden_act", "silu") == "silu"
    assert fe["sampling_rate"] == 16000 and abs(fe["preemphasis"] - 0.97) < 1e-6

    L_dec = dc["num_hidden_layers"]
    d_dec = dc["hidden_size"]
    H_dec = dc["num_attention_heads"]
    H_kv_dec = dc["num_key_value_heads"]
    dk_dec = dc.get("head_dim", d_dec // H_dec)
    dff_dec = dc["intermediate_size"]
    V = dc["vocab_size"]
    max_length = int(gcfg.get("max_length", 512))
    rms_eps_dec = float(dc["rms_norm_eps"])
    rope_theta_dec = float(dc["rope_parameters"]["rope_theta"])
    assert dc.get("hidden_act", "silu") == "silu" and cfg.get("tie_word_embeddings", True)
    assert d_enc == H_enc * dk_enc and d_dec == H_dec * dk_dec and H_dec % H_kv_dec == 0
    assert dk_enc % 16 == 0 and dk_dec % 16 == 0, "head_dim must be a multiple of 16"

    # Build vocab, per-token class flags, and language table strictly from tokenizer.json + processor_config.json
    vocab_map = tok["model"]["vocab"]
    assert len(vocab_map) == V, f"vocab size mismatch {len(vocab_map)} != {V}"
    vocab = [""] * V
    for piece, tid in vocab_map.items():
        vocab[tid] = piece
    special_ids = {t["id"] for t in tok.get("added_tokens", []) if t.get("special", False)}

    tok_meta = np.zeros(V, dtype=np.uint16)
    n_spec = n_byte = 0
    for i, piece in enumerate(vocab):
        if i in special_ids:
            tok_meta[i] = 0xFFFF
            n_spec += 1
        elif len(piece) == 6 and piece.startswith("<0x") and piece.endswith(">"):
            bval = int(piece[3:5], 16)
            tok_meta[i] = 0x0100 | bval
            n_byte += 1
        else:
            tok_meta[i] = 0x0000
    print(f"Tokenizer: V={V}, special={n_spec}, byte_fallback={n_byte}, normal={V - n_spec - n_byte}")

    def req_tok(s):
        assert s in vocab_map, f"missing required token {s!r}"
        return int(vocab_map[s])

    eos_id = int(cfg["eos_token_id"])
    bos_id = int(cfg["bos_token_id"])
    pad_id = int(cfg["pad_token_id"])
    start_id = int(cfg["decoder_start_token_id"])
    startofcontext_id = req_tok("<|startofcontext|>")
    pnc_id = req_tok("<|pnc|>")
    verbatim_id = req_tok("<|verbatim|>")
    clean_id = req_tok("<|clean|>")
    unklang_id = req_tok("<|unklang|>")
    langs = list(pcfg["prompt_slots"]["language"]["values"])
    assert len(langs) <= 64, f"too many languages ({len(langs)} > 64)"
    for code in langs:
        assert len(code.encode("ascii")) <= 4, f"language code {code!r} exceeds 4 bytes"
    lang_entries = [(code, req_tok(f"<|{code}|>")) for code in langs]
    print(f"Prompt IDs: start={start_id}, ctx={startofcontext_id}, bos={bos_id}, pnc={pnc_id}, "
          f"verb={verbatim_id}, clean={clean_id}, auto={unklang_id}, langs={len(lang_entries)}")

    # Load weights
    st_path = os.path.join(args.model_dir, "model.safetensors")
    sd = load_safetensors(st_path)
    print(f"Loaded {len(sd)} tensors from {st_path}")

    T = {}  # name -> (np.float32 array, quant_mode_hint)
    def put(name, a, q=False):
        T[name] = (np.ascontiguousarray(a, dtype=np.float32), q)

    # Exact FP32 frontend (Hann periodic=False + Slaney mel filterbank)
    win_f32 = torch.hann_window(win, periodic=False, dtype=torch.float32).numpy()
    fb_f32 = slaney_mel_filter_bank(n_fft, n_mel, 16000)
    put("fe.window", win_f32)
    put("fe.fb", fb_f32)

    # Subsampling (dw_striding x8, SiLU, NO xscaling)
    pre = "encoder.pre_encode."
    put("sub.conv0.w", sd[pre + "conv.0.weight"].reshape(C, 9).T)  # [kh*3+kw][C]
    put("sub.conv0.b", sd[pre + "conv.0.bias"])
    for dw, pw, o in ((2, 3, "2"), (5, 6, "3")):
        put(f"sub.dw{o}.w", sd[pre + f"conv.{dw}.weight"].reshape(C, 9).T)
        put(f"sub.dw{o}.b", sd[pre + f"conv.{dw}.bias"])
        put(f"sub.pw{o}.w", sd[pre + f"conv.{pw}.weight"].reshape(C, C), True)
        put(f"sub.pw{o}.b", sd[pre + f"conv.{pw}.bias"])
    Fq = n_mel // 8
    put("sub.out.w", sd[pre + "out.weight"].reshape(d_enc, C, Fq).transpose(0, 2, 1).reshape(d_enc, Fq * C), True)
    put("sub.out.b", sd[pre + "out.bias"])

    # Encoder layers
    max_norm_ratio = (0.0, "")
    def track_norm(name, a):
        nonlocal max_norm_ratio
        r = float(np.abs(a).max() / (np.median(np.abs(a)) + 1e-12))
        if r > max_norm_ratio[0]:
            max_norm_ratio = (r, name)

    inv_sq_enc = 1.0 / math.sqrt(dk_enc)
    for i in range(L_enc):
        p = f"encoder.layers.{i}."
        o = f"e{i}."
        g = lambda n: sd[p + n]
        for fidx in ("1", "2"):
            ln = g(f"norm_feed_forward{fidx}.weight")
            track_norm(f"e{i}.ffn{fidx}.ln", ln)
            put(o + f"ffn{fidx}.ln", ln)
            for proj in ("gate_proj", "up_proj"):
                short = proj.split("_")[0]
                put(o + f"ffn{fidx}.{short}.w", g(f"feed_forward{fidx}.{proj}.weight"), True)
                put(o + f"ffn{fidx}.{short}.b", g(f"feed_forward{fidx}.{proj}.bias"))
            put(o + f"ffn{fidx}.down.w", g(f"feed_forward{fidx}.down_proj.weight") * ff_scale, True)
            put(o + f"ffn{fidx}.down.b", g(f"feed_forward{fidx}.down_proj.bias") * ff_scale)

        ln = g("norm_self_att.weight")
        track_norm(f"e{i}.att.ln", ln)
        put(o + "att.ln", ln)
        put(o + "att.q.w", g("self_attn.linear_q.weight"), True)
        put(o + "att.k.w", g("self_attn.linear_k.weight"), True)
        put(o + "att.v.w", g("self_attn.linear_v.weight"), True)
        put(o + "att.o.w", g("self_attn.linear_out.weight"), True)
        put(o + "att.o.b", g("self_attn.linear_out.bias"))
        put(o + "att.qn", g("self_attn.q_norm.weight") * inv_sq_enc)
        put(o + "att.kn", g("self_attn.k_norm.weight"))

        ln = g("norm_conv.weight")
        track_norm(f"e{i}.conv.ln", ln)
        put(o + "conv.ln", ln)
        put(o + "conv.pw1.w", g("conv.pointwise_conv1.weight").reshape(2 * d_enc, d_enc), True)
        put(o + "conv.pw1.b", g("conv.pointwise_conv1.bias"))
        # BatchNorm fold in FP64
        bn_w = g("conv.batch_norm.weight").astype(np.float64)
        bn_b = g("conv.batch_norm.bias").astype(np.float64)
        bn_m = g("conv.batch_norm.running_mean").astype(np.float64)
        bn_v = g("conv.batch_norm.running_var").astype(np.float64)
        s = bn_w / np.sqrt(bn_v + 1e-5)
        dw_w = g("conv.depthwise_conv.weight").reshape(d_enc, ksz).astype(np.float64)
        dw_b = g("conv.depthwise_conv.bias").astype(np.float64)
        put(o + "conv.dw.w", (dw_w * s[:, None]).T.astype(np.float32))  # [ksz][d_enc]
        put(o + "conv.dw.b", ((dw_b - bn_m) * s + bn_b).astype(np.float32))
        put(o + "conv.pw2.w", g("conv.pointwise_conv2.weight").reshape(d_enc, d_enc), True)
        put(o + "conv.pw2.b", g("conv.pointwise_conv2.bias"))

    enc_fln = sd["encoder.final_norm.weight"]
    track_norm("e.final_ln", enc_fln)
    put("e.final_ln", enc_fln)

    # Decoder layers (with exact offline bridge fusion into cross_attention.{k,v}_proj!)
    dec_pre = "transf_decoder._decoder."
    bridge = sd[dec_pre + "encoder_bridge.weight"].astype(np.float64)  # [d_dec, d_enc]
    inv_sq_dec = 1.0 / math.sqrt(dk_dec)
    for i in range(L_dec):
        p = f"{dec_pre}layers.{i}."
        o = f"d{i}."
        g = lambda n: sd[p + n]
        # Self-attention (GQA)
        ln = g("self_norm.weight"); track_norm(f"d{i}.s.ln", ln); put(o + "s.ln", ln)
        put(o + "s.q.w", g("self_attention.q_proj.weight"), True)
        put(o + "s.k.w", g("self_attention.k_proj.weight"), True)
        put(o + "s.v.w", g("self_attention.v_proj.weight"), True)
        put(o + "s.o.w", g("self_attention.o_proj.weight"), True)
        put(o + "s.qn", g("self_attention.q_norm.weight") * inv_sq_dec)
        put(o + "s.kn", g("self_attention.k_norm.weight"))
        # Cross-attention (MHA, bridge fused into k and v!)
        ln = g("cross_norm.weight"); track_norm(f"d{i}.x.ln", ln); put(o + "x.ln", ln)
        put(o + "x.q.w", g("cross_attention.q_proj.weight"), True)
        wk_fused = (g("cross_attention.k_proj.weight").astype(np.float64) @ bridge).astype(np.float32)
        wv_fused = (g("cross_attention.v_proj.weight").astype(np.float64) @ bridge).astype(np.float32)
        put(o + "x.k.w", wk_fused, True)
        put(o + "x.v.w", wv_fused, True)
        put(o + "x.o.w", g("cross_attention.o_proj.weight"), True)
        put(o + "x.qn", g("cross_attention.q_norm.weight") * inv_sq_dec)
        put(o + "x.kn", g("cross_attention.k_norm.weight"))
        # SwiGLU MLP
        ln = g("ffn_norm.weight"); track_norm(f"d{i}.m.ln", ln); put(o + "m.ln", ln)
        put(o + "m.gate.w", g("ffn.gate_proj.weight"), True)
        put(o + "m.up.w", g("ffn.up_proj.weight"), True)
        put(o + "m.down.w", g("ffn.down_proj.weight"), True)

    dec_fln = sd[dec_pre + "final_norm.weight"]
    track_norm("d.final_ln", dec_fln)
    put("d.final_ln", dec_fln)
    put("d.emb.w", sd[dec_pre + "embedding.token_embedding.weight"], True)
    print(f"Max RMSNorm gain max/median ratio: {max_norm_ratio[0]:.2f}x ({max_norm_ratio[1]})")

    # Quantize & serialize
    W = Writer()
    stats = {"f32": 0, "f16": 0, "i8": 0, "q4": 0}
    f16_subnorm = 0
    for name, (a, quant) in T.items():
        if quant and (args.quant == "f16" or (args.emb_f16 and name == "d.emb.w")):
            f16_subnorm += int(((a != 0) & (np.abs(a) < 6.103515625e-5)).sum())
            stats["f16"] += a.size
            W.f16(name, a)
        elif quant and args.quant != "f32":
            if args.quant == "q8" or name == "d.emb.w" or (args.keep_dec_q8 and name.startswith("d")):
                stats["i8"] += a.size
                W.i8(name, a.shape, *q8(a), rowsums=args.rowsums)
            else:
                stats["q4"] += a.size
                W.i4(name, a.shape, *q4(a, args.group))
        else:
            stats["f32"] += a.size
            W.f32(name, a)

    if stats["f16"] > 0:
        print(f"f16 subnormal/zeroed weights (< 6.1e-5): {f16_subnorm:,} / {stats['f16']:,} ({100*f16_subnorm/stats['f16']:.2f}%)")

    # Vocab + token metadata + versioned cohere.cfg
    W.raw("vocab", b"\0".join(p.encode("utf-8") for p in vocab) + b"\0")
    W.raw("tok.meta", tok_meta.astype("<u2").tobytes())

    cfg_hdr = struct.pack(
        "<30I4fI",
        1, 1,  # cfg_ver=1, arch_tag=1 (cohere_asr_v2)
        L_enc, d_enc, H_enc, dk_enc, dff_enc, ksz, C, n_mel, n_fft, hop, win,
        L_dec, d_dec, H_dec, H_kv_dec, dk_dec, dff_dec, V, max_length,
        eos_id, bos_id, pad_id, start_id, startofcontext_id, pnc_id, verbatim_id, clean_id, unklang_id,
        rms_eps_enc, rms_eps_dec, rope_theta_enc, rope_theta_dec,
        len(lang_entries),
    )
    cfg_langs = b"".join(
        struct.pack("<4sI", code.encode("ascii").ljust(4, b"\0")[:4], tid)
        for code, tid in lang_entries
    )
    W.raw("cohere.cfg", cfg_hdr + cfg_langs)

    # Version 3 header (76 bytes)
    hp = [L_enc, d_enc, H_enc, dff_enc, ksz, n_mel, n_fft, hop, win, V, C, L_dec, d_dec, H_dec, H_kv_dec, dff_dec]
    size = W.write(args.out, 3, hp)
    print(f"wrote {args.out}: {len(W.entries)} tensors, params f32={stats['f32']:,} f16={stats['f16']:,} "
          f"i8={stats['i8']:,} q4={stats['q4']:,}, {size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
