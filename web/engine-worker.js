// In-browser engine worker: the tstt WASM library + the segmenter, speaking the same messages as demo/server.py.
//
// main -> {type:"load", seq, wasmUrls, threads, model: {id, url, bytes, flags, live}, cacheName}
//         download the model (or read it from Cache Storage) and load it; the WASM module is created on the first
//         load and kept. A model URL ending in .json is a chunked model (web/tools/split_model.py): the manifest
//         lists chunks with their SHA-256; each chunk is checked and written straight into the WASM heap.
// worker -> {type:"progress", loaded, total, cached}      while downloading
// worker -> {type:"loaded", seq, id, info, load_ms, variant, threads, cached, bytes, memory}
// main -> {type:"cancel"}           abort a download in progress  -> {type:"error", phase:"load", cancelled:true}
//         (the model loaded before stays loaded)
// main -> {type:"start", config?}  worker -> {type:"ready", model, info, load_ms}
// main -> {type:"audio", samples: Float32Array (16 kHz mono)}
// worker -> {type:"partial"|"final", seg, text, decode_ms, seg_sec, audio_start, audio_end[, reason, lag_ms]}
// main -> {type:"stop"}            worker -> finals of the rest, then {type:"stopped", segments, audio_sec, peak_db, floor_db}
// main -> {type:"memory"}          worker -> {type:"memory", heap, arena, pos_cache}
// worker -> {type:"error", message, phase}
//
// Decode scheduling follows demo/server.py: finals first; the current utterance is re-decoded ("partial") at most
// every interval_ms, only if it has speech and its audio changed since the last partial. Decoding is synchronous,
// so partials never queue: while one runs, audio waits in the message queue and the next partial covers all of it.
// With a big model a partial of a long utterance can take longer than interval_ms; then the next one starts as soon
// as the previous one is done (partial_gap: optional extra pause, as a fraction of the last partial's decode time).
// Segment cap (adaptive_max_seg, on by default): a final cannot start before the partial in progress ends, so on a
// slow configuration (e.g. the Accurate model on one thread, 14-20x real time) a 20 s segment would make the final
// wait up to two 20 s decodes. The cap is lowered so that a full segment decodes in about max_seg_decode_ms at the
// measured speed (between min_seg_s and max_seg_s). At 20x or faster nothing changes.
import { TsttWasm, canThread } from "./tstt-wasm.js";
import { Segmenter, SR } from "./segmenter.js";

let eng = null, engVariant = "", engThreads = 1, modelName = "", modelId = "", loadMs = 0;
let seg = null, jobs = [], live = false, stopping = false, timer = null, abort = null;
let segIndex = 0, nFinal = 0, lastT = 0, lastVersion = -1, lastPartialMs = 0;
const DEFAULTS = { interval_ms: 250, silence_ms: 700, max_seg_s: 20, partial_gap: 0, adaptive_max_seg: true,
  max_seg_decode_ms: 1000, min_seg_s: 8 };
const LANG_BLOCKS = {
  by: [0, 256], de: [256, 512], en: [512, 768], es: [768, 1024], it: [1024, 1280],
  ru: [1280, 1536], ua: [1536, 1792], fr: [1792, 2048], hr: [2048, 2304], pl: [2304, 2560],
};
let speedEma = 0; // audio seconds per decode second
let cfg = { ...DEFAULTS }, modelLive = {}, pendingLangs = null;

function applyLangs(langs) {
  pendingLangs = Array.isArray(langs) ? langs : null;
  if (!eng || !eng.model) return;
  const nVocab = eng.vocabSize();
  if (nVocab !== 2560 || !pendingLangs || !pendingLangs.length || pendingLangs.length >= 10) {
    eng.setTokenMask(null);
    return;
  }
  const mask = new Uint8Array(nVocab);
  let any = false;
  for (const code of pendingLangs) {
    const span = LANG_BLOCKS[String(code || "").toLowerCase()];
    if (!span) continue;
    mask.fill(1, span[0], span[1]);
    any = true;
  }
  eng.setTokenMask(any ? mask : null);
}

const post = (m) => self.postMessage(m);
const now = () => performance.now();
const round1 = (x) => Math.round(x * 10) / 10;

// ------------------------------------------------------------------ engine (WASM module, optional threads)
async function createEngine(m) {
  if (eng) return;
  const log = (s) => console.warn(s);
  if (m.threads > 1 && canThread()) {
    try {
      const bytes = await (await fetch(m.wasmUrls.mt)).arrayBuffer();
      eng = await TsttWasm.create(bytes, { log, threads: m.threads, newWorker: threadWorker });
      engVariant = m.variant + "-mt";
      return;
    } catch (e) { console.warn("tstt: threaded build unavailable, using one thread:", e); eng = null; }
  }
  const bytes = await (await fetch(m.wasmUrls.st)).arrayBuffer();
  eng = await TsttWasm.create(bytes, { log });
  engVariant = m.variant;
}

// A thread worker for TsttWasm: the page starts it (see tstt-thread.js for why) and hands it one end of a channel.
function threadWorker() {
  const ch = new MessageChannel();
  self.postMessage({ type: "spawn-thread", port: ch.port2 }, [ch.port2]);
  const w = { onerror: null, postMessage: (m) => ch.port1.postMessage(m), terminate: () => { ch.port1.postMessage({ type: "close" }); ch.port1.close(); } };
  Object.defineProperty(w, "onmessage", { set: (f) => { ch.port1.onmessage = f; } });
  return w;
}

// ------------------------------------------------------------------ model download (Cache Storage, chunks, cancel)
async function openCache(name) {
  try { return self.caches ? await caches.open(name) : null; } catch (_) { return null; } // e.g. insecure context
}

const hex = (buf) => Array.from(new Uint8Array(buf), (b) => b.toString(16).padStart(2, "0")).join("");

// Read a response body into `into` (a Uint8Array of the exact size) or, if null, into a new array; onBytes(n) after
// each piece. Throws on a size mismatch.
async function readBody(r, into, onBytes, signal) {
  const reader = r.body.getReader(), parts = [];
  let n = 0;
  for (;;) {
    if (signal.aborted) { reader.cancel().catch(() => {}); throw new DOMException("cancelled", "AbortError"); }
    const { done, value } = await reader.read();
    if (done) break;
    if (into) {
      if (n + value.length > into.length) throw new Error("model download: more bytes than expected");
      into.set(value, n);
    } else parts.push(value);
    n += value.length;
    onBytes(value.length);
  }
  if (into) {
    if (n !== into.length) throw new Error(`model download: ${n} of ${into.length} bytes`);
    return into;
  }
  const out = new Uint8Array(n);
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

// The manifest of a chunked model: network first (a new deploy is picked up), else the cached copy (offline).
async function manifestOf(url, cache, signal) {
  try {
    const r = await fetch(url, { signal, cache: "no-cache" });
    if (!r.ok) throw new Error(`model download failed (HTTP ${r.status})`);
    const m = await r.clone().json();
    if (cache) cache.put(url, r).catch(() => {});
    return m;
  } catch (e) {
    if (e.name === "AbortError") throw e;
    const hit = cache && await cache.match(url);
    if (hit) return hit.json();
    throw e;
  }
}

// Download (or read from the cache) and load the model. Chunks are cached one by one under URL?sha=<hash>, so an
// interrupted or cancelled download resumes where it stopped, and a new model version never matches an old chunk.
async function loadModel(spec, cacheName, signal) {
  const cache = await openCache(cacheName);
  let chunks, total, chunked = /\.json(\?|$)/.test(spec.url);
  if (chunked) {
    const man = await manifestOf(spec.url, cache, signal);
    chunks = man.chunks.map((c) => ({ url: new URL(c.url, spec.url).href, bytes: c.bytes, sha256: c.sha256 }));
    total = man.bytes;
    if (chunks.reduce((a, c) => a + c.bytes, 0) !== total) throw new Error("model manifest: chunk sizes do not add up");
  } else {
    chunks = [{ url: spec.url, bytes: 0, sha256: spec.sha256 || "" }];
    total = spec.bytes || 0;
  }
  const keyOf = (c) => (c.sha256 ? `${c.url}?sha=${c.sha256.slice(0, 16)}` : c.url);
  // how much is cached already (progress starts there)
  const hits = [];
  for (const c of chunks) hits.push(cache ? await cache.match(keyOf(c)) : undefined);
  let loaded = 0, lastPost = 0, allCached = hits.every(Boolean);
  const progress = (force) => {
    if (force || now() - lastPost > 50) { post({ type: "progress", loaded, total, cached: allCached }); lastPost = now(); }
  };
  progress(true);
  let res = null, offset = 0, cachedAny = false;
  try {
    for (let i = 0; i < chunks.length; i++) {
      const c = chunks[i];
      let hit = hits[i], data;
      if (hit) {
        data = await readBody(hit, c.bytes ? new Uint8Array(c.bytes) : null, (n) => { loaded += n; progress(); }, signal);
        cachedAny = true;
      } else {
        const r = await fetch(c.url, { signal });
        if (!r.ok) throw new Error(`model download failed (HTTP ${r.status})`);
        const len = c.bytes || Number(r.headers.get("content-length")) || 0;
        if (!chunked && len) total = len;
        data = await readBody(r, len && !r.headers.get("content-encoding") ? new Uint8Array(len) : null,
          (n) => { loaded += n; progress(); }, signal);
        if (c.sha256) {
          const got = hex(await crypto.subtle.digest("SHA-256", data));
          if (got !== c.sha256) throw new Error(`model download: chunk ${i} is corrupt (SHA-256 mismatch)`);
        }
        if (cache) {
          try { await cache.put(keyOf(c), new Response(data, { headers: { "content-type": "application/octet-stream" } })); }
          catch (_) { /* quota: works, just not cached */ }
        }
      }
      if (!chunked) total = data.length;
      if (!res) res = eng.reserve(total);
      eng.write(res, offset, data);
      offset += data.length;
      data = null;
    }
    if (offset !== total) throw new Error(`model download: ${offset} of ${total} bytes`);
    loaded = total; progress(true);
    const t = now();
    const info = eng.loadReserved(res, spec.flags || 0);
    res = null;
    try { await eng.setThreads(eng.wantThreads); }
    catch (e) { console.warn("tstt: could not start threads, using one:", e); }
    loadMs = now() - t;
    if (cache && chunked) pruneOld(cache, chunks.map(keyOf)).catch(() => {});
    return { info, cached: allCached, partlyCached: cachedAny && !allCached, bytes: total };
  } finally {
    if (res) eng.discard(res);
  }
}

// Drop cached chunks of older versions of this model (same URL, other ?sha=).
async function pruneOld(cache, keep) {
  const want = new Set(keep), bases = new Set(keep.map((k) => k.split("?")[0]));
  for (const req of await cache.keys()) if (bases.has(req.url.split("?")[0]) && !want.has(req.url)) await cache.delete(req);
}

async function load(m) {
  if (abort) abort.abort();
  const ctl = abort = new AbortController();
  try {
    await createEngine(m);
    const r = await loadModel(m.model, m.cacheName, ctl.signal);
    engThreads = eng.threads();
    modelName = m.model.url.split("/").pop().replace(/\.json$/, "");
    modelId = m.model.id || modelName;
    modelLive = m.model.live || {};
    applyLangs(m.langs !== undefined ? m.langs : pendingLangs);
    post({ type: "loaded", seq: m.seq, id: modelId, info: r.info, load_ms: round1(loadMs), variant: engVariant,
      threads: engThreads, cached: r.cached, partly_cached: r.partlyCached, bytes: r.bytes, memory: eng.memory_bytes() });
  } catch (err) {
    const cancelled = err && err.name === "AbortError";
    post({ type: "error", seq: m.seq, phase: "load", cancelled,
      message: cancelled ? "cancelled" : String((err && err.message) || err) });
  } finally {
    if (abort === ctl) abort = null;
  }
}

// ------------------------------------------------------------------ live decoding
function decode(audio) {
  const t = now();
  const text = eng.transcribe(audio);
  const ms = now() - t;
  if (audio.length > SR && ms > 0) {
    const x = audio.length / SR / (ms / 1000);
    speedEma = speedEma ? 0.7 * speedEma + 0.3 * x : x;
    if (seg && cfg.adaptive_max_seg) {
      const s = Math.max(cfg.min_seg_s, Math.min(cfg.max_seg_s, speedEma * cfg.max_seg_decode_ms / 1000));
      seg.max_frames = Math.max(10, Math.round(s * 50)); // 20 ms frames
    }
  }
  return { text, ms };
}

function pump(delay = 0) {
  if (timer !== null) return;
  timer = setTimeout(() => { timer = null; step(); }, delay);
}

function step() {
  if (jobs.length) {
    const s = jobs.shift();
    const lag = now() - s.t; // from the moment the segmenter closed the segment
    const { text, ms } = decode(s.audio);
    if (text.trim()) nFinal += 1;
    post({ type: "final", seg: segIndex, text, decode_ms: round1(ms), seg_sec: s.audio.length / SR,
      audio_start: s.start, audio_end: s.end, reason: s.reason, lag_ms: round1(lag + ms) });
    segIndex += 1;
    lastVersion = -1;
    pump();
    return;
  }
  if (stopping) {
    stopping = false;
    post({ type: "stopped", segments: nFinal, audio_sec: Math.round(seg.total_samples / SR * 100) / 100,
      peak_db: round1(seg.peak_db), floor_db: round1(seg.floor) });
    return;
  }
  if (live && seg.has_speech && seg.version !== lastVersion) {
    const wait = Math.max(cfg.interval_ms, lastPartialMs * (1 + cfg.partial_gap)) - (now() - lastT);
    if (wait > 0) { pump(wait); return; }
    lastVersion = seg.version;
    const start = seg.seg_start, audio = seg.current();
    lastT = now();
    const { text, ms } = decode(audio);
    lastPartialMs = ms;
    post({ type: "partial", seg: segIndex, text, decode_ms: round1(ms), seg_sec: audio.length / SR,
      audio_start: start, audio_end: start + audio.length });
  }
}

function feed(x) {
  if (!live) return;
  const y = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) { const v = x[i]; y[i] = Number.isFinite(v) ? Math.max(-1, Math.min(1, v)) : 0; }
  for (const s of seg.feed(y)) { s.t = now(); jobs.push(s); }
  pump();
}

self.onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === "load") await load(m);
    else if (m.type === "set-langs") applyLangs(m.langs);
    else if (m.type === "cancel") { if (abort) abort.abort(); }
    else if (m.type === "memory") post({ type: "memory", ...(eng ? eng.memory_bytes() : {}) });
    else if (m.type === "start") {
      if (!eng || !eng.model) throw new Error("model not loaded");
      cfg = { ...DEFAULTS, ...modelLive, ...(m.config || {}) };
      seg = new Segmenter({ silence_ms: cfg.silence_ms, max_seg_s: cfg.max_seg_s });
      jobs = []; live = true; stopping = false; nFinal = 0; lastVersion = -1; lastT = 0; lastPartialMs = 0; speedEma = 0;
      post({ type: "ready", model: modelName, id: modelId, info: eng.info(), load_ms: round1(loadMs), threads: engThreads,
        variant: engVariant, config: cfg });
    } else if (m.type === "audio") feed(m.samples);
    else if (m.type === "stop") {
      if (!live) { post({ type: "stopped", segments: nFinal, audio_sec: 0 }); return; }
      live = false;
      const last = seg.flush();
      if (last) { last.t = now(); jobs.push(last); }
      stopping = true;
      pump();
    }
  } catch (err) {
    post({ type: "error", message: String(err && err.message || err), phase: m.type });
  }
};
