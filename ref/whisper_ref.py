"""PyTorch reference for Whisper: OpenAI's own implementation (the `openai-whisper` package) loaded with the weights of a
Hugging Face checkpoint directory, the same files tools/convert_whisper.py reads.

  python ref/whisper_ref.py MODEL_DIR list.tsv out.jsonl [--lang en|auto] [--task transcribe] [--batch 8] [--threads N] [--numpy]
      greedy transcripts (temperature 0, no timestamps, OpenAI's default suppression): one JSON object per clip with
      token ids, text, avg_logprob and no_speech_prob
  load(MODEL_DIR), mel(audio, n_mels), dump_layers(model, audio, prompt): used by tools/parity_whisper.py

Clips longer than 30 s are cut with tstt's own chunk rule (quiet_spans: the splitter of tstt_transcribe_chunked), so a
WER difference shows the engine and not the splitting.
"""
import argparse, json, os, sys
import numpy as np, torch
import whisper
from whisper.audio import N_SAMPLES, log_mel_spectrogram
from whisper.model import ModelDimensions, Whisper

HF2OA = [("model.", ""), ("encoder.layers", "encoder.blocks"), ("decoder.layers", "decoder.blocks"),
         ("encoder_attn_layer_norm", "cross_attn_ln"), ("self_attn_layer_norm", "attn_ln"), ("final_layer_norm", "mlp_ln"),
         ("encoder_attn.", "cross_attn."), ("self_attn.", "attn."), ("q_proj", "query"), ("k_proj", "key"),
         ("v_proj", "value"), ("out_proj", "out"), ("fc1", "mlp.0"), ("fc2", "mlp.2"),
         ("encoder.layer_norm", "encoder.ln_post"), ("decoder.layer_norm", "decoder.ln"),
         ("encoder.embed_positions.weight", "encoder.positional_embedding"),
         ("decoder.embed_positions.weight", "decoder.positional_embedding"),
         ("decoder.embed_tokens", "decoder.token_embedding")]


def load(model_dir):
    from safetensors.torch import load_file
    c = json.load(open(os.path.join(model_dir, "config.json")))
    dims = ModelDimensions(c["num_mel_bins"], c["max_source_positions"], c["d_model"], c["encoder_attention_heads"],
                           c["encoder_layers"], c["vocab_size"], c["max_target_positions"], c["d_model"],
                           c["decoder_attention_heads"], c["decoder_layers"])
    sd = {}
    for k, v in load_file(os.path.join(model_dir, "model.safetensors")).items():
        for a, b in HF2OA: k = k.replace(a, b)
        if k != "proj_out.weight": sd[k] = v.float()
    m = Whisper(dims)
    m.load_state_dict(sd)
    return m.eval()


def use_numpy_gemm():
    """Large fp32 matrix products through numpy (OpenBLAS): the same sums, 2x faster than PyTorch's MKL on AMD CPUs."""
    from whisper.model import Linear
    slow = Linear.forward
    def forward(self, x):
        if x.shape[-2] < 256: return slow(self, x)
        y = np.matmul(x.reshape(-1, x.shape[-1]).numpy(), self.weight.detach().numpy().T)
        if self.bias is not None: y += self.bias.detach().numpy()
        return torch.from_numpy(y).reshape(*x.shape[:-1], -1)
    Linear.forward = forward


def mel(audio, n_mels):
    """transcribe()'s features of the first window: 30 s of zeros appended, first 3000 frames. [n_mels][3000]"""
    return log_mel_spectrogram(torch.from_numpy(np.asarray(audio, np.float32)), n_mels, padding=N_SAMPLES)[:, :3000]


@torch.no_grad()
def dump_layers(m, audio, prompt):
    """name -> array for every tensor the engine writes with --dump."""
    d, hooks = {}, []
    def keep(name): return lambda mod, a, out: d.__setitem__(name, out[0].numpy().copy())
    x = mel(audio, m.dims.n_mels)[None]
    d["mel"] = x[0].T.numpy()
    for i, b in enumerate(m.encoder.blocks): hooks.append(b.register_forward_hook(keep(f"e{i:02d}")))
    for i, b in enumerate(m.decoder.blocks): hooks.append(b.register_forward_hook(keep(f"d{i:02d}")))
    hooks.append(m.encoder.blocks[0].register_forward_pre_hook(lambda mod, a: d.__setitem__("stem", a[0][0].numpy().copy())))
    enc = m.encoder(x)
    d["enc_out"] = enc[0].numpy()
    d["d_logits0"] = m.decoder(torch.tensor([prompt]), enc)[0, -1].numpy()
    for h in hooks: h.remove()
    return d


def quiet_spans(a, max_s=30.0):
    """Port of the splitter in tstt_transcribe_chunked: cut at the quietest 300 ms in the last 40% of each window."""
    CF, W = 320, 15
    max_f = int(max_s * 50); n = len(a)
    if n <= max_f * CF: return [(0, n)]
    nf, min_f = n // CF, max_f * 3 // 5
    e = (a[:nf * CF].reshape(nf, CF).astype(np.float64) ** 2).mean(1)
    out, f0 = [], 0
    while f0 * CF < n:
        if n - f0 * CF <= max_f * CF: out.append((f0 * CF, n - f0 * CF)); break
        lo, hi = f0 + min_f, min(f0 + max_f, nf)
        best, bf = np.inf, hi
        for f in range(max(lo, f0 + W - 1), hi):
            s = e[f - W + 1:f + 1].sum()
            if s <= best: best, bf = s, f - W // 2
        out.append((f0 * CF, (bf - f0) * CF)); f0 = bf
    return out


@torch.no_grad()
def transcribe(m, clips, lang="en", task="transcribe", no_speech_rule=True):
    """Greedy decode of a batch of clips (each <= 30 s): list of dicts."""
    x = torch.stack([mel(a, m.dims.n_mels) for a in clips])
    opt = whisper.DecodingOptions(language=None if lang == "auto" else lang, task=task, without_timestamps=True,
                                  temperature=0.0, fp16=False)
    tk = whisper.tokenizer.get_tokenizer(m.is_multilingual, num_languages=m.num_languages)
    out = []
    for r in whisper.decode(m, x, opt):
        silent = no_speech_rule and r.no_speech_prob > 0.6 and r.avg_logprob <= -1.0
        out.append(dict(tokens=r.tokens, text="" if silent else r.text, lang=r.language,
                        lang_id=tk.to_language_token(r.language) if m.is_multilingual else None,
                        avg_logprob=r.avg_logprob, no_speech_prob=r.no_speech_prob))
    return out


def main():
    import soundfile as sf
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir"); ap.add_argument("tsv"); ap.add_argument("out")
    ap.add_argument("--lang", default="en"); ap.add_argument("--task", default="transcribe")
    ap.add_argument("--batch", type=int, default=8); ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--numpy", action="store_true", help="large matrix products with numpy (faster on AMD)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.numpy: use_numpy_gemm()
    m = load(a.model_dir)
    rows = [l.rstrip("\n").split("\t") for l in open(a.tsv)]
    if a.limit: rows = rows[:a.limit]
    done = {json.loads(l)["id"] for l in open(a.out)} if os.path.exists(a.out) else set()  # resumable
    rows = [r for r in rows if r[0] not in done]
    with open(a.out, "a") as f:
        for i in range(0, len(rows), a.batch):
            part = []
            for r in rows[i:i + a.batch]:
                x = sf.read(r[1], dtype="int16")[0].astype(np.float32) / 32768.0
                part += [(r[0], x[s:s + n]) for s, n in quiet_spans(x)]
            res = transcribe(m, [p[1] for p in part], a.lang, a.task)
            for r in rows[i:i + a.batch]:
                seg = [q for (k, _), q in zip(part, res) if k == r[0]]
                f.write(json.dumps(dict(id=r[0], text=" ".join(s["text"] for s in seg if s["text"]), seg=seg)) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
