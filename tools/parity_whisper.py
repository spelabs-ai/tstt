"""Whisper parity: C engine vs openai-whisper (ref/whisper_ref.py) with the same checkpoint.

  python tools/parity_whisper.py layers "BINARY [flags]" MODEL.tstt HF_DIR wav [wav ...]
      relative error of every --dump tensor (mel, stem, encoder layers, decoder layers on the prompt, first logits)
  python tools/parity_whisper.py mel "BINARY [flags]" MODEL.tstt HF_DIR
      mel on synthetic edge cases (very short, silence, clipping, exactly 30 s)
  python tools/parity_whisper.py tokens "BINARY [flags]" MODEL.tstt REF.jsonl list.tsv [--limit N] [--jobs J] [--lang en|auto] [--task T]
      token-exact comparison with the output of ref/whisper_ref.py (clips of at most 30 s); auto: detected language too
"""
import json, os, struct, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ref"))


def run(binary, model, wav, td, lang="en", task="transcribe"):
    subprocess.run(binary.split() + ["-m", model, "--lang", lang, "--task", task, "--dump", td, wav], capture_output=True, text=True, check=True)
    return {f[:-4]: np.fromfile(os.path.join(td, f), np.float32) for f in os.listdir(td) if f.endswith(".f32")}


def layers(binary, model, hf, wavs):
    import whisper_ref as R, soundfile as sf
    m, worst = R.load(hf), {}
    for w in wavs:
        a = sf.read(w, dtype="float32")[0]
        with tempfile.TemporaryDirectory() as td: c = run(binary, model, w, td)
        ref = R.dump_layers(m, a, [int(t) for t in c["prompt"]])
        for n, r in ref.items():
            e = np.abs(c[n].reshape(r.shape) - r)
            rel = float(np.sqrt((e.astype(np.float64) ** 2).sum() / (r.astype(np.float64) ** 2).sum()))
            o = worst.get(n, (0, 0, 0))
            worst[n] = (max(o[0], float(e.max())), max(o[1], float(e.max() / np.abs(r).max())), max(o[2], rel))
    print(f"{'tensor':10s} {'max abs err':>12s} {'/ max|ref|':>12s} {'rms rel':>12s}   (worst of {len(wavs)} files)")
    for n, (a, b, r) in worst.items(): print(f"{n:10s} {a:12.3e} {b:12.3e} {r:12.3e}")


def wav16f(path, x):
    b = np.asarray(x, "<f4").tobytes()
    open(path, "wb").write(b"RIFF" + struct.pack("<I", 36 + len(b)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 3, 1, 16000, 64000, 4, 32)
                           + b"data" + struct.pack("<I", len(b)) + b)


def mel(binary, model, hf):
    import whisper_ref as R
    n_mels = json.load(open(os.path.join(hf, "config.json")))["num_mel_bins"]
    rng, t = np.random.default_rng(1), np.arange(480000) / 16000
    tone = (0.4 * np.sin(2 * np.pi * (200 + 40 * t) * t) + 0.02 * rng.standard_normal(480000)).astype(np.float32)
    cases = {"30 s": tone, "29.99 s": tone[:479840], "0.5 s": tone[:8000], "0.1 s": tone[:1600], "401 samples": tone[:401],
             "silence 2 s": np.zeros(32000, np.float32), "clipping": np.clip(tone[:80000] * 9, -1, 1), "noise 1e-4": 1e-4 * rng.standard_normal(48000).astype(np.float32)}
    for n, x in cases.items():
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "a.wav"); wav16f(p, x)
            os.mkdir(td + "/d"); c = run(binary, model, p, td + "/d")["mel"].reshape(3000, n_mels)
        print(f"{n:14s} max abs err {np.abs(c - R.mel(x, n_mels).T.numpy()).max():.2e}")


def tokens(binary, model, ref, tsv, limit, jobs, lang, task):
    R = {r["id"]: r for r in map(json.loads, open(ref))}
    rows = [l.rstrip("\n").split("\t") for l in open(tsv)]
    rows = [r for r in rows if r[0] in R and len(R[r[0]]["seg"]) == 1]
    if limit: rows = rows[:: max(1, len(rows) // limit)][:limit]  # spread over the set, not the first speakers only
    def one(r):
        with tempfile.TemporaryDirectory() as td: c = run(binary, model, r[1], td, lang, task)
        return [int(t) for t in c["tokens"]], int(c["prompt"][1])
    with ThreadPoolExecutor(jobs) as ex: hyp = list(ex.map(one, rows))
    if lang == "auto":
        print("language:", sum(l == R[r[0]]["seg"][0]["lang_id"] for r, (_, l) in zip(rows, hyp)), "/", len(rows), "as the reference")
    bad = [(r[0], h, R[r[0]]["seg"][0]) for r, (h, _) in zip(rows, hyp) if h != R[r[0]]["seg"][0]["tokens"]]
    print(f"token-exact: {len(rows) - len(bad)}/{len(rows)} ({100 * (1 - len(bad) / len(rows)):.2f}%)")
    loop = [b for b in bad if b[1] == b[2]["tokens"][:len(b[1])] and len(b[2]["tokens"]) == 224]
    if loop: print(f"  {len(loop)} of the {len(bad)} differ only by the engine's repetition guard (the reference loops to the 224 token cap)")
    for i, h, s in bad:
        k = next((k for k, (a, b) in enumerate(zip(h, s["tokens"])) if a != b), min(len(h), len(s["tokens"])))
        print(f"  {i}: first difference at token {k}: engine {h[k:k + 4]} ref {s['tokens'][k:k + 4]} (lengths {len(h)} / {len(s['tokens'])}) {s['text']!r}")


def main():
    a = sys.argv[1:]
    def opt(n, d):
        if n in a: i = a.index(n); v = a[i + 1]; del a[i:i + 2]; return v
        return d
    limit, jobs, lang, task = int(opt("--limit", 0)), int(opt("--jobs", 4)), opt("--lang", "en"), opt("--task", "transcribe")
    if a[0] == "layers": layers(a[1], a[2], a[3], a[4:])
    elif a[0] == "mel": mel(*a[1:4])
    elif a[0] == "tokens": tokens(*a[1:5], limit, jobs, lang, task)
    else: sys.exit(__doc__)


if __name__ == "__main__":
    main()
