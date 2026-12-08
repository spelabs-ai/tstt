// One engine interface for the page, two backends:
//   BrowserEngine  the tstt WASM library in a Web Worker (engine-worker.js); the model is downloaded once and kept in
//                  Cache Storage
//   LocalEngine    the native local app (`tstt serve`, or demo/server.py) on this computer, over ws://127.0.0.1:PORT/ws
// Both emit the same events, with demo/server.py's message shapes (see its docstring):
//   progress {loaded,total,cached}   ready {model,info,load_ms}   partial/final {seg,text,decode_ms,seg_sec,...}
//   stopped {segments,audio_sec,peak_db}   error {message}   state {state: "connecting"|"connected"|"offline"}
//   refused {message} (LocalEngine: the app answered with an error instead of hello, e.g. it is busy with another tab)
// Methods: prepare() (download / connect, resolves when it can start), start(), pushAudio(Float32Array 16 kHz mono),
// stop() (resolves after the last final), plus .label (model name for the status line). BrowserEngine also has
// setModel(id) (MODELS), cancel() (stop a download) and isCached().
import { pickVariant, canThread } from "./tstt-wasm.js";

// The browser-mode models. `url` is relative to the page; change it to host a model elsewhere (another origin must
// send CORS headers and be added to connect-src in index.html's CSP; see docs/WEB.md). A URL ending in .json is a
// chunked model: a manifest written by web/tools/split_model.py, listing chunks (each under the 25-100 MB per-file
// limits of static hosts) with their SHA-256. `bytes` is shown before the download starts. `live` overrides the live
// decoding settings (engine-worker.js DEFAULTS). ?model=tiny|accurate picks one, ?model=URL loads another file.
export const MULTILINGUAL_LANGS = [
  { code: "es", label: "ES", name: "Spanish" },
  { code: "en", label: "EN", name: "English" },
  { code: "fr", label: "FR", name: "French" },
  { code: "de", label: "DE", name: "German" },
  { code: "it", label: "IT", name: "Italian" },
  { code: "pl", label: "PL", name: "Polish" },
  { code: "ru", label: "RU", name: "Russian" },
  { code: "ua", label: "UA", name: "Ukrainian" },
  { code: "hr", label: "HR", name: "Croatian" },
  { code: "by", label: "BY", name: "Belarusian" },
];
export const DEFAULT_LANGS = ["es", "en"];

export const MODELS = {
  multi: { id: "multi", label: "Multilingual", note: "10 langs", url: "models/multi.q8.tstt.json", bytes: 111630000,
    flags: 0, live: { max_seg_s: 20 }, multilingual: true },
  tiny: { id: "tiny", label: "Tiny", note: "EN · fastest", url: "models/ctc_small.q8.tstt", bytes: 13939686 },
  accurate: { id: "accurate", label: "Accurate", note: "EN · best", url: "models/accurate.q8.tstt.json", bytes: 116518407,
    flags: 0, live: { max_seg_s: 20 } },
};
export const DEFAULT_MODEL = "multi";
const CACHE_NAME = "tstt-models-v1";
export const DEFAULT_PORT = 8765;

// Threads for the in-browser engine: only on a cross-origin isolated page (the threaded build needs shared memory).
// Up to 4: on an Apple M2 (4 performance cores) 8 threads were no faster than 4. ?threads=N overrides it.
export function defaultThreads(param) {
  if (!canThread()) return 1;
  if (param) return Math.max(1, Math.min(16, Number(param) | 0));
  const hc = navigator.hardwareConcurrency || 1;
  return Math.max(1, Math.min(4, hc - 1));
}

class Emitter {
  constructor() { this.handlers = {}; }
  on(type, fn) { (this.handlers[type] ||= []).push(fn); return this; }
  emit(type, msg = {}) { for (const fn of this.handlers[type] || []) fn(Object.assign({ type }, msg)); }
}

export class BrowserEngine extends Emitter {
  constructor({ model, modelUrl, variant, threads, langs } = {}) {
    super();
    this.kind = "browser";
    this.variant = variant || pickVariant();
    this.threads = threads || defaultThreads();
    this.langs = Array.isArray(langs) && langs.length ? [...langs] : [...DEFAULT_LANGS];
    this.models = Object.fromEntries(Object.entries(MODELS).map(([k, v]) => [k, { ...v }]));
    if (modelUrl) this.models.custom = { id: "custom", label: modelUrl.split("/").pop(), note: "", url: modelUrl, bytes: 0 };
    this.setModel(modelUrl ? "custom" : (model in this.models ? model : DEFAULT_MODEL));
    this.worker = null;
    this.info = null;      // the "loaded" message of the model in the worker
    this.loaded = null;    // promise of the load in progress
    this.seq = 0;
  }
  supported() { return !!this.variant && typeof Worker !== "undefined"; }
  get spec() { return this.models[this.modelId]; }
  get label() { return this.spec.label + " model"; }
  url(id = this.modelId) { return new URL(this.models[id].url, document.baseURI).href; }
  setModel(id) { if (this.models[id]) this.modelId = id; return this.modelId; }
  setLangs(langs) {
    this.langs = Array.isArray(langs) && langs.length ? [...langs] : [...DEFAULT_LANGS];
    if (this.worker) this.worker.postMessage({ type: "set-langs", langs: this.langs });
    return this.langs;
  }
  isLoaded() { return !!(this.info && this.info.id === this.modelId); }

  _worker() {
    if (this.worker) return this.worker;
    this.worker = new Worker(new URL("engine-worker.js", import.meta.url), { type: "module" });
    this.worker.onmessage = (e) => {
      const m = e.data;
      if (m.type === "spawn-thread") { this._thread(m.port); return; }
      if (m.type === "loaded" || (m.type === "error" && m.phase === "load")) { if (this._load) this._load(m); }
      else if (m.type === "memory") { if (this._mem) this._mem(m); }
      else if (m.type === "stopped" && this._stopped) { this._stopped(m); this.emit("stopped", m); }
      else this.emit(m.type, m);
    };
    this.worker.onerror = (e) => {
      if (this._load) this._load({ type: "error", phase: "load", message: e.message || "the engine worker failed to start" });
    };
    return this.worker;
  }

  // A thread worker of the threaded WASM build, connected to the engine worker by `port` (tstt-thread.js).
  _thread(port) {
    const t = new Worker(new URL("tstt-thread.js", import.meta.url), { type: "module" });
    t.onerror = (e) => console.warn("tstt thread worker failed:", e.message); // the engine times out and uses one thread
    t.postMessage({ type: "port", port }, [port]);
  }

  // Download (or read from the cache) and load the selected model. Resolves with the worker's "loaded" message.
  prepare() {
    if (this.isLoaded()) return Promise.resolve(this.info);
    if (this.loaded && this.loadingId === this.modelId) return this.loaded;
    if (!this.supported()) return Promise.reject(new Error("This browser cannot run WebAssembly SIMD. Try a current Chrome, Firefox or Safari, or the Local app tab."));
    const w = this._worker(), seq = ++this.seq, spec = this.spec;
    this.loadingId = this.modelId;
    this.loaded = new Promise((resolve, reject) => {
      this._load = (m) => {
        if (m.seq !== undefined && m.seq !== seq) return;
        this._load = null; this.loaded = null;
        if (m.type === "loaded") { this.info = m; resolve(m); }
        else reject(Object.assign(new Error(m.message), { cancelled: !!m.cancelled }));
      };
    });
    const v = this.variant;
    w.postMessage({ type: "load", seq, variant: v, threads: this.threads, cacheName: CACHE_NAME,
      langs: this.langs,
      wasmUrls: { st: new URL(`wasm/tstt-lib-${v}.wasm`, import.meta.url).href,
        mt: new URL(`wasm/tstt-lib-${v}-mt.wasm`, import.meta.url).href },
      model: { id: spec.id, url: this.url(), bytes: spec.bytes, flags: spec.flags || 0, live: spec.live || {} } });
    return this.loaded;
  }
  // Stop a download in progress (prepare() rejects with .cancelled). Chunks already downloaded stay cached.
  cancel() { if (this.worker && this.loaded) this.worker.postMessage({ type: "cancel" }); }
  start(config) { this.worker.postMessage({ type: "start", config }); }
  pushAudio(x) { this.worker.postMessage({ type: "audio", samples: x }, [x.buffer]); }
  stop() {
    return new Promise((resolve) => {
      this._stopped = (m) => { this._stopped = null; resolve(m); };
      this.worker.postMessage({ type: "stop" });
    });
  }
  memory() {
    if (!this.worker) return Promise.resolve({});
    return new Promise((resolve) => { this._mem = (m) => { this._mem = null; resolve(m); }; this.worker.postMessage({ type: "memory" }); });
  }
  // Fully cached? (for a chunked model: the manifest and every chunk)
  async isCached(id = this.modelId) {
    try {
      if (!self.caches) return false;
      const cache = await caches.open(CACHE_NAME), url = this.url(id);
      if (!/\.json(\?|$)/.test(url)) return !!(await cache.match(url));
      const hit = await cache.match(url);
      if (!hit) return false;
      const man = await hit.json();
      for (const c of man.chunks) if (!(await cache.match(`${new URL(c.url, url).href}?sha=${c.sha256.slice(0, 16)}`))) return false;
      return true;
    } catch (_) { return false; }
  }
}

export class LocalEngine extends Emitter {
  constructor({ port } = {}) {
    super();
    this.kind = "local";
    this.port = port || DEFAULT_PORT;
    this.url = `ws://127.0.0.1:${this.port}/ws`;
    this.ws = null;
    this.state = "offline";
    this.hello = null;
    this.label = "";
    this.retry = null;
    this.wanted = false; // keep (re)connecting while the Local app tab is shown
  }

  // Connect and keep trying every 2 s until stopped with disconnect().
  connect() {
    this.wanted = true;
    if (this.ws || this.retry) return;
    this._open();
  }
  disconnect() {
    this.wanted = false;
    clearTimeout(this.retry); this.retry = null;
    if (this.ws) { const ws = this.ws; this.ws = null; ws.onclose = null; ws.close(); }
    this._set("offline");
  }
  _set(state) { if (this.state !== state) { this.state = state; this.emit("state", { state }); } }
  _open() {
    this.retry = null;
    this._set(this.state === "connected" ? "connected" : "connecting");
    let ws;
    try { ws = new WebSocket(this.url); } catch (e) { this._fail(); return; }
    ws.binaryType = "arraybuffer";
    this.ws = ws;
    let greeted = false;
    ws.onmessage = (e) => {
      const m = JSON.parse(e.data);
      // an error instead of "hello": the app refused this page (e.g. another tab is using it); it closes the socket
      if (!greeted && m.type === "error") { this.emit("refused", { message: m.message }); return; }
      if (m.type === "hello") {
        greeted = true;
        this.hello = m;
        this.model = m.web_default || m.default;
        this.label = modelLabel(this.model);
        if (!this.model) this.emit("error", { message: "The local app found no models (models/*.tstt). See the README, Quick start." });
        this._set("connected");
      } else if (m.type === "stopped" && this._stopped) { this._stopped(m); this.emit("stopped", m); }
      else this.emit(m.type, m);
    };
    ws.onclose = () => {
      const was = this.state;
      this.ws = null;
      if (this._stopped) { this._stopped({ type: "stopped", lost: true }); }
      if (was === "connected") this.emit("lost", {});
      this._fail();
    };
  }
  _fail() {
    this._set("offline");
    if (this.wanted) this.retry = setTimeout(() => this._open(), 2000);
  }
  prepare() {
    if (this.state === "connected") return Promise.resolve(this.hello);
    return Promise.reject(new Error("The local app is not running."));
  }
  start() { this.ws.send(JSON.stringify({ type: "start", model: this.model })); }
  pushAudio(x) { if (this.ws && this.ws.readyState === WebSocket.OPEN) this.ws.send(x.buffer); }
  stop() {
    return new Promise((resolve) => {
      if (!this.ws || this.ws.readyState !== WebSocket.OPEN) { resolve({ type: "stopped", lost: true }); return; }
      const t = setTimeout(() => { this._stopped = null; resolve({ type: "stopped", timeout: true }); }, 15000);
      this._stopped = (m) => { clearTimeout(t); this._stopped = null; resolve(m); };
      this.ws.send(JSON.stringify({ type: "stop" }));
    });
  }
}

export function modelLabel(name) {
  if (!name) return "";
  if (/accurate|parakeet|pk110/i.test(name)) return "Accurate model";
  if (/tiny|ctc_small/i.test(name)) return "Tiny model";
  return name.replace(/\.tstt$/, "");
}

// Chrome 147+ asks before a public page may open a WebSocket to 127.0.0.1 ("loopback-network" permission).
// Returns "granted" | "prompt" | "denied" | "unknown". Never queries the legacy "local-network-access" name (it can
// crash older Chrome renderers, per Chrome's guidance).
export async function loopbackPermission() {
  try {
    const s = await navigator.permissions.query({ name: "loopback-network" });
    return s.state;
  } catch (_) { return "unknown"; }
}

// Microphone -> AudioWorklet (worklet.js: resample to 16 kHz, 50 ms chunks) -> onAudio(Float32Array).
// Also an AnalyserNode for the cube (16 bands). create() must be called inside the click handler (Safari needs the
// AudioContext created by a user gesture); open() can run later.
export class Mic {
  create() {
    const AC = window.AudioContext || window.webkitAudioContext;
    this.ctx = new AC();
    this.ctx.resume().catch(() => {});
  }
  async open(onAudio) {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia)
      throw Object.assign(new Error("insecure"), { name: "InsecureContext" });
    if (!this.ctx) this.create();
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
    await this.ctx.resume();
    await this.ctx.audioWorklet.addModule(new URL("worklet.js", import.meta.url));
    const src = this.ctx.createMediaStreamSource(this.stream);
    this.node = new AudioWorkletNode(this.ctx, "mic-to-16k", { numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1] });
    this.analyser = this.ctx.createAnalyser();
    this.analyser.fftSize = 1024;
    this.analyser.smoothingTimeConstant = 0.6;
    this.fb = new Uint8Array(this.analyser.frequencyBinCount);
    this.node.port.onmessage = (e) => {
      if (e.data.type === "flushed") { if (this._flushed) this._flushed(); return; }
      onAudio(e.data.samples, e.data.rms);
    };
    src.connect(this.node);
    src.connect(this.analyser);
    this.node.connect(this.ctx.destination); // outputs silence; keeps the node pulled by the graph
    this.sampleRate = this.ctx.sampleRate;
    return this.stream;
  }
  // 16 band levels 0..1 (same layout as the mockup's cube)
  bands(out) {
    if (!this.analyser) return false;
    this.analyser.getByteFrequencyData(this.fb);
    const n = out.length, L = this.fb.length;
    for (let i = 0; i < n; i++) {
      const a = Math.floor(Math.pow(i / n, 1.7) * L * 0.45), b = Math.max(a + 1, Math.floor(Math.pow((i + 1) / n, 1.7) * L * 0.45));
      let m = 0;
      for (let k = a; k < b; k++) m += this.fb[k];
      out[i] = Math.min(1, Math.max(0, (m / ((b - a) * 255)) * 1.1 - 0.3));
    }
    return true;
  }
  async close() {
    if (this.node) {
      await Promise.race([new Promise((r) => { this._flushed = r; this.node.port.postMessage("flush"); }),
        new Promise((r) => setTimeout(r, 500))]);
    }
    if (this.stream) this.stream.getTracks().forEach((t) => t.stop());
    if (this.ctx) this.ctx.close().catch(() => {});
    this.ctx = this.stream = this.node = this.analyser = null;
  }
}

export function micError(e) {
  const name = e && e.name;
  if (name === "InsecureContext") return "The microphone needs a secure page (https or localhost).";
  if (name === "NotAllowedError" || name === "SecurityError")
    return "Microphone access is blocked. Allow it in the address bar's site settings, then tap the cube again.";
  if (name === "NotFoundError" || name === "OverconstrainedError") return "No microphone found.";
  if (name === "NotReadableError" || name === "AbortError") return "The microphone is busy in another app.";
  return "Could not start the microphone: " + (e && e.message ? e.message : e);
}
