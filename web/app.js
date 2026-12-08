// tstt web app: one page, one cube. Idle: the cube replays a recorded demo. Tap: listen and transcribe, with the
// engine either in this browser (WebAssembly worker) or in the local app on 127.0.0.1. Same UI for both.
import { Cube } from "./cube.js";
import { BrowserEngine, LocalEngine, Mic, micError, loopbackPermission, MODELS, MULTILINGUAL_LANGS, DEFAULT_LANGS, DEFAULT_MODEL, DEFAULT_PORT, defaultThreads } from "./engine.js";

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
const port = Number(params.get("port")) || DEFAULT_PORT;
const SR = 16000;

const ui = { cube: $("cube"), setup: $("setup"), lines: $("lines"), hint: $("hint"), copy: $("copy"), sound: $("sound"),
  status: $("status"), copyCmd: $("copy-cmd"), waiting: $("waiting"), tabs: [$("tab-browser"), $("tab-local")],
  cancel: $("cancel"), models: [...document.querySelectorAll("#models button")],
  langsWrap: $("langs"), langBtns: [...document.querySelectorAll("#langs button")],
  bench: $("bench"), benchToggle: $("bench-toggle"), benchClose: $("bench-close"), benchBackdrop: $("bench-backdrop"),
  benchBadge: $("bench-badge"), benchModelTag: $("bench-model-tag"), benchMetrics: $("bench-metrics"),
  benchX: $("bench-x"), benchXLbl: $("bench-x-lbl"), benchMs: $("bench-ms"), benchMsLbl: $("bench-ms-lbl"),
  benchNote: $("bench-note"), benchRun: $("bench-run") };

// ------------------------------------------------------------------ state
// state: demo | idle | loading | listening | stopping | stopped | connecting / setup (local app not reachable)
const st = { mode: "browser", state: "boot", finals: [], partial: "", lastFinalSeg: -1, audioSec: 0, decodeSec: 0,
  events: [], sent: 0, model: null, error: null, demo: null };
window.tsttWeb = st; // for the automated tests (web/tests/test_web.py)
const log = (ev) => { st.events.push(Object.assign({ t: performance.now() }, ev)); if (st.events.length > 4000) st.events.splice(0, 1000); };

// model: ?model=multi|tiny|accurate (or a URL), else the last choice, else Multilingual
const modelParam = params.get("model");
let savedModel = null;
try { savedModel = localStorage.getItem("tstt-model"); } catch (_) {}
const VALID_LANGS = new Set(MULTILINGUAL_LANGS.map((l) => l.code));
function parseLangs(raw) {
  if (!raw) return null;
  if (raw === "all") return MULTILINGUAL_LANGS.map((l) => l.code);
  const arr = (Array.isArray(raw) ? raw : String(raw).split(","))
    .map((s) => s.trim().toLowerCase()).filter((c) => VALID_LANGS.has(c));
  return arr.length ? [...new Set(arr)] : null;
}
let savedLangs = null;
try { savedLangs = parseLangs(JSON.parse(localStorage.getItem("tstt-langs") || "null")); } catch (_) {}
const initialLangs = parseLangs(params.get("langs")) || savedLangs || [...DEFAULT_LANGS];

const engines = {
  browser: new BrowserEngine({ model: modelParam in MODELS ? modelParam : savedModel || DEFAULT_MODEL,
    modelUrl: modelParam && !(modelParam in MODELS) ? modelParam : undefined, variant: params.get("variant") || undefined,
    threads: defaultThreads(params.get("threads")), langs: initialLangs }),
  local: new LocalEngine({ port }),
};
const eng = () => engines[st.mode];
let mic = null;

// ------------------------------------------------------------------ text view (last ~2 lines, words rise in)
const view = {
  els: new Map(), // key -> span.seg
  // list: [{key, text, final}] in order; only the last 8 are kept in the DOM (two lines are visible)
  set(list) {
    const keep = list.slice(-8), keys = new Set(keep.map((x) => x.key));
    for (const [k, el] of this.els) if (!keys.has(k)) { el.remove(); this.els.delete(k); }
    for (const item of keep) {
      let el = this.els.get(item.key);
      if (!el) { el = document.createElement("span"); el.className = "ts"; ui.lines.appendChild(el); this.els.set(item.key, el); }
      el.classList.toggle("p", !item.final);
      const words = item.text.trim() ? item.text.trim().split(/\s+/) : [];
      const spans = el.getElementsByClassName("w");
      for (let j = 0; j < words.length; j++) {
        if (j < spans.length) { if (spans[j].textContent !== words[j]) spans[j].textContent = words[j]; }
        else {
          const w = document.createElement("span");
          w.className = "w in"; w.textContent = words[j];
          el.append(w, " ");
        }
      }
      while (spans.length > words.length) { el.lastChild.remove(); el.lastChild.remove(); }
    }
  },
  clear() { ui.lines.textContent = ""; this.els.clear(); },
};
function renderLive() {
  const list = st.finals.map((text, key) => ({ key, text, final: true }));
  if (st.partial) list.push({ key: st.finals.length, text: st.partial, final: false });
  view.set(list);
}

function hint(text, isErr = false) { ui.hint.textContent = text; ui.hint.classList.toggle("err", isErr); }
const mb = (b) => (b / 1e6).toFixed(0) + " MB";
const speed = () => (st.decodeSec > 0 ? `${Math.round(st.audioSec / st.decodeSec)}× real time` : "");

let cachedModel = false;
function status() {
  const parts = [];
  const spd = speed();
  if (st.mode === "browser") {
    const b = engines.browser;
    parts.push("on this device", "0 bytes of audio sent");
    if (spd) parts.push(`<span class="spd">${spd}</span>`);
    parts.push(b.isLoaded() || cachedModel || !b.spec.bytes ? b.label : `${b.label} (${mb(b.spec.bytes)})`);
    if (b.spec.multilingual) {
      const ls = b.langs || [];
      parts.push(ls.length >= MULTILINGUAL_LANGS.length ? "10 langs" : ls.map((c) => c.toUpperCase()).join("+"));
    }
    if (b.isLoaded() && b.info.threads > 1) parts.push(`${b.info.threads} threads`);
  } else {
    parts.push(`local app · 127.0.0.1:${port}`, "audio stays on this computer");
    if (spd) parts.push(`<span class="spd">${spd}</span>`);
    if (engines.local.label) parts.push(engines.local.label);
  }
  ui.status.innerHTML = parts.map((p, i) => (i === 0 ? `<b>${p}</b>` : p)).join(" · ");
  updateBenchMeta();
}

function setState(s) {
  st.state = s;
  document.body.classList.toggle("demo", s === "demo");
  document.body.classList.toggle("setup", s === "setup");
  ui.setup.hidden = s !== "setup";
  ui.cube.hidden = s === "setup";
  ui.cube.setAttribute("aria-label", s === "listening" ? "Stop listening" : "Start listening");
  ui.cube.disabled = s === "loading" || s === "stopping";
  ui.copy.hidden = !(s === "stopped" && st.finals.join(" ").trim());
  if (s !== "loading") ui.cancel.hidden = true;
  for (const b of ui.models) b.disabled = ["loading", "listening", "stopping"].includes(s);
  if (ui.benchRun && !benchState.running) ui.benchRun.disabled = ["loading", "listening", "stopping"].includes(s);
  document.body.classList.toggle("local", st.mode === "local");
  cube.dim = s === "setup" ? 1 : 0;
  if (s === "setup") cube.target = 0.35;
  else if (s !== "loading") { cube.snap = false; cube.target = 1; }
  if (s === "demo") hint("Tap the cube to talk");
  if (s === "idle") hint("Tap the cube to talk");
  if (s === "setup") { view.clear(); hint(""); }
  log({ type: "state", state: s });
  status();
}

// ------------------------------------------------------------------ demo (recorded engine output, replayed)
const demo = { data: null, audio: null, t0: performance.now(), offset: 0, lastT: -1, playing: false };
async function loadDemo() {
  try { demo.data = await (await fetch("demo/demo.json")).json(); } catch (_) { demo.data = null; }
}
function demoTime() {
  const D = demo.data.duration;
  if (demo.audio && demo.playing && !demo.audio.paused) return demo.audio.currentTime % D;
  return ((performance.now() - demo.t0) / 1000 + demo.offset) % D;
}
function demoFrame() {
  if (!demo.data || st.state !== "demo") return null;
  const t = demoTime();
  if (t < demo.lastT) view.clear();
  demo.lastT = t;
  const lines = demo.data.lines, list = [];
  for (let i = 0; i < lines.length; i++) {
    const shown = lines[i].filter(([, ta]) => ta <= t).map(([w]) => w);
    if (!shown.length) break;
    const next = lines[i + 1];
    const done = shown.length === lines[i].length && (t > lines[i][lines[i].length - 1][1] + 0.6 || (next && next[0][1] <= t));
    list.push({ key: i, text: shown.join(" "), final: done });
  }
  view.set(list);
  return t;
}
function demoBands(out) {
  if (!demo.data || st.state !== "demo") return false;
  const d = demo.data, k = Math.floor(demoTime() / d.hop) * d.nbands;
  if (k + d.nbands > d.bands.length) return false;
  for (let i = 0; i < d.nbands; i++) out[i] = out[i] * 0.6 + 0.22 * (d.bands.charCodeAt(k + i) - 48) / 9;
  return true;
}
function startDemo() {
  view.clear();
  demo.t0 = performance.now(); demo.offset = 0; demo.lastT = -1;
  setState("demo");
  if (demo.playing) { demo.audio.currentTime = 0; demo.audio.play().catch(() => {}); }
}
function stopDemo() {
  if (demo.audio) demo.audio.pause();
  view.clear();
}
ui.sound.onclick = () => {
  if (!demo.audio) { demo.audio = new Audio("demo/dictation.m4a"); demo.audio.loop = true; demo.audio.preload = "auto"; }
  demo.playing = !demo.playing;
  ui.sound.setAttribute("aria-pressed", String(demo.playing));
  ui.sound.setAttribute("aria-label", demo.playing ? "Mute the demo" : "Play the demo sound");
  if (demo.playing) {
    demo.audio.currentTime = demoTime();
    demo.audio.play().catch(() => { demo.playing = false; ui.sound.setAttribute("aria-pressed", "false"); });
  } else {
    demo.offset = demo.audio.currentTime; demo.t0 = performance.now();
    demo.audio.pause();
  }
};

// ------------------------------------------------------------------ engine events (same for both backends)
for (const e of Object.values(engines)) {
  e.on("progress", (m) => {
    if (e !== eng() || st.state !== "loading") return;
    const f = m.total ? m.loaded / m.total : 0;
    cube.target = Math.max(0.04, f);
    if (!m.cached) hint(`Downloading the ${e.label}… ${Math.round(f * 100)}% of ${mb(m.total || e.spec.bytes)}`);
  });
  e.on("ready", (m) => { log({ type: "ready", model: m.model, load_ms: m.load_ms }); st.model = m.model; });
  e.on("partial", (m) => {
    if (e !== eng() || benchState.running) return;
    log({ type: "partial", seg: m.seg, text: m.text, decode_ms: m.decode_ms, seg_sec: m.seg_sec });
    if (m.seg <= st.lastFinalSeg) return;
    st.partial = m.text; addSpeed(m); renderLive();
  });
  e.on("final", (m) => {
    if (e !== eng() || benchState.running) return;
    log({ type: "final", seg: m.seg, text: m.text, decode_ms: m.decode_ms, seg_sec: m.seg_sec, reason: m.reason,
      audio_start: m.audio_start, audio_end: m.audio_end });
    st.lastFinalSeg = Math.max(st.lastFinalSeg, m.seg);
    if (m.text.trim()) st.finals.push(m.text.trim());
    st.partial = ""; addSpeed(m); renderLive();
  });
  e.on("error", (m) => { log({ type: "error", message: m.message }); if (e === eng()) hint(m.message, true); });
}
function addSpeed(m) {
  if (m.seg_sec > 0 && m.decode_ms > 0) {
    st.audioSec += m.seg_sec; st.decodeSec += m.decode_ms / 1000;
    status();
    if (!benchState.running) showLiveBench(st.audioSec / st.decodeSec, m.decode_ms);
  }
}

engines.local.on("state", ({ state }) => {
  log({ type: "local", state });
  if (st.mode !== "local") return;
  if (state === "connected") ui.waiting.textContent = `Waiting for 127.0.0.1:${port}…`;
  if (state === "connected" && (st.state === "setup" || st.state === "connecting")) startDemo();
  if (state === "offline" && !["listening", "stopping", "setup", "connecting"].includes(st.state)) setState("setup");
  status();
});
engines.local.on("refused", ({ message }) => { log({ type: "refused", message }); ui.waiting.textContent = message; });
engines.local.on("lost", () => {
  if (st.mode === "local" && (st.state === "listening" || st.state === "stopping")) {
    teardownMic();
    setState("setup");
    hint("Lost the connection to the local app.", true);
  }
});

// ------------------------------------------------------------------ listen / stop
async function startListening() {
  const e = eng();
  stopDemo();
  st.finals = []; st.partial = ""; st.lastFinalSeg = -1; st.sent = 0;
  view.clear();
  mic = new Mic();
  try { mic.create(); } catch (_) { /* no Web Audio: reported by open() */ }
  setState("loading");
  let storageNote = "";
  try {
    if (e.kind === "browser" && !e.isLoaded()) {
      const cached = await e.isCached();
      if (!cached) {
        cube.snap = true; cube.target = 0.04;
        hint(`Downloading the ${e.label}… 0% of ${mb(e.spec.bytes)}`);
        ui.cancel.hidden = false;
        storageNote = await checkStorage(e.spec.bytes);
      } else hint(`Loading the ${e.label}…`);
      const t0 = performance.now();
      const info = await e.prepare();
      log({ type: "model_loaded", ms: performance.now() - t0, cached: info.cached, variant: info.variant, bytes: info.bytes,
        threads: info.threads, memory: info.memory, model: info.id });
      cachedModel = true;
      ui.cancel.hidden = true;
      cube.snap = false; cube.target = 1;
    } else await e.prepare();
  } catch (err) {
    teardownMic();
    setState(st.mode === "local" ? "setup" : "idle");
    if (err.cancelled) { hint("Download cancelled. The part already downloaded is kept for next time."); return; }
    hint(err.message.startsWith("model download failed") || err.message.includes("fetch")
      ? "The model could not be downloaded. Check the connection and tap the cube to retry." : err.message, true);
    return;
  }
  hint("Allow the microphone to start…");
  try {
    await mic.open((samples, rms) => {
      if (st.state !== "listening") return;
      st.sent += samples.length;
      e.pushAudio(samples);
    });
  } catch (err) {
    teardownMic();
    setState("idle");
    hint(micError(err), true);
    return;
  }
  for (const tr of mic.stream.getAudioTracks()) tr.onended = () => { if (st.state === "listening") { stopListening(); hint("The microphone was disconnected.", true); } };
  e.start();
  log({ type: "rec_start", sampleRate: mic.sampleRate });
  setState("listening");
  hint(storageNote || "Listening… tap to stop");
}

// Before a big download: is there room in the browser's storage to keep it? (else it works, but downloads again next
// visit). Asks for persistent storage for the big model, so the browser does not evict it under pressure.
async function checkStorage(bytes) {
  try {
    if (!navigator.storage || !navigator.storage.estimate) return "";
    const { quota = 0, usage = 0 } = await navigator.storage.estimate();
    log({ type: "storage", quota, usage });
    if (quota && quota - usage < bytes * 1.1) return "Listening… (not enough browser storage to keep the model: it will download again next time)";
    if (bytes > 50e6 && navigator.storage.persist && !(await navigator.storage.persisted())) navigator.storage.persist().catch(() => {});
  } catch (_) {}
  return "";
}

// ------------------------------------------------------------------ model choice (In browser tab)
const phone = matchMedia("(pointer: coarse) and (max-width: 820px)").matches;
function metered() {
  const c = navigator.connection;
  return !!(c && (c.saveData || c.type === "cellular" || /(^|-)2g|3g/.test(c.effectiveType || "")));
}
function renderLangs() {
  if (!ui.langsWrap) return;
  const b = engines.browser;
  ui.langsWrap.hidden = !b.spec.multilingual;
  const active = new Set(b.langs || []);
  const isAll = active.size >= MULTILINGUAL_LANGS.length;
  for (const btn of ui.langBtns) {
    const code = btn.dataset.lang;
    btn.setAttribute("aria-pressed", String(code === "all" ? isAll : (!isAll && active.has(code))));
  }
}
function setLangs(next) {
  const b = engines.browser;
  const clean = parseLangs(next) || [...DEFAULT_LANGS];
  b.setLangs(clean);
  try { localStorage.setItem("tstt-langs", JSON.stringify(clean)); } catch (_) {}
  renderLangs();
  status();
}
for (const btn of ui.langBtns) {
  btn.onclick = () => {
    const code = btn.dataset.lang;
    if (code === "all") { setLangs(MULTILINGUAL_LANGS.map((l) => l.code)); return; }
    const b = engines.browser;
    const isAll = b.langs.length >= MULTILINGUAL_LANGS.length;
    if (isAll) { setLangs([code]); return; }
    const cur = new Set(b.langs);
    if (cur.has(code)) { if (cur.size > 1) cur.delete(code); }
    else cur.add(code);
    setLangs([...cur]);
  };
}

async function setModel(id, user = false) {
  const b = engines.browser;
  b.setModel(id);
  for (const x of ui.models) x.setAttribute("aria-checked", String(x.dataset.model === b.modelId));
  renderLangs();
  if (user) { try { localStorage.setItem("tstt-model", b.modelId); } catch (_) {} }
  st.audioSec = st.decodeSec = 0;
  cachedModel = b.isLoaded() || await b.isCached();
  if (user && !cachedModel && b.spec.bytes > 50e6 && (phone || metered()))
    hint(`${b.spec.label} is a ${mb(b.spec.bytes)} download (once). On mobile data? Tap the cube to download, or pick Tiny.`);
  else if (user && ["demo", "idle", "stopped"].includes(st.state))
    hint(cachedModel ? `${b.label}: tap the cube to talk` : `Tap the cube to download the ${b.label} (${mb(b.spec.bytes)}) and talk`);
  status();
}
for (const x of ui.models) {
  x.onclick = () => { if (!x.disabled) setModel(x.dataset.model, true); };
  x.onkeydown = (e) => {
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      const idx = ui.models.indexOf(x);
      const next = ui.models[(idx + (e.key === "ArrowRight" ? 1 : ui.models.length - 1)) % ui.models.length];
      next.focus(); next.click();
    }
  };
}
ui.cancel.onclick = () => engines.browser.cancel();

function teardownMic() { if (mic) { mic.close(); mic = null; } }

async function stopListening() {
  if (st.state !== "listening") return;
  setState("stopping");
  hint("Finishing…");
  if (mic) { await mic.close(); mic = null; }
  const m = await eng().stop();
  log({ type: "stopped", segments: m.segments, audio_sec: m.audio_sec, peak_db: m.peak_db });
  st.partial = ""; renderLive();
  if (st.mode === "local" && engines.local.state !== "connected") { setState("setup"); return; }
  setState("stopped");
  if (m.audio_sec > 1 && m.peak_db !== undefined && m.peak_db < -50) hint("No speech heard: the microphone seems silent or muted.", true);
  else hint(st.finals.length ? "Tap the cube to talk again" : "No words recognized. Tap the cube to try again.");
}

ui.cube.onclick = () => {
  if (benchState.running) return;
  if (st.state === "listening") stopListening();
  else if (["demo", "idle", "stopped"].includes(st.state)) startListening();
};
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && st.state === "listening") { e.preventDefault(); stopListening(); }
  else if (e.key === "Escape" && st.state === "loading" && !ui.cancel.hidden) { e.preventDefault(); engines.browser.cancel(); }
  else if (e.key === "Escape" && benchModalMode() && !ui.bench.hidden) { e.preventDefault(); setBenchOpen(false); }
});
async function copyText(text, btn) {
  try { await navigator.clipboard.writeText(text); } catch (_) {
    const ta = document.createElement("textarea"); ta.value = text; document.body.appendChild(ta); ta.select();
    document.execCommand("copy"); ta.remove();
  }
  const old = btn.textContent; btn.textContent = "Copied"; setTimeout(() => (btn.textContent = old), 1200);
}
ui.copy.onclick = () => copyText(st.finals.join(" "), ui.copy);
ui.copyCmd.onclick = () => copyText($("cmd").textContent, ui.copyCmd);

// ------------------------------------------------------------------ tabs
async function setMode(mode, user = false) {
  if (mode === st.mode && !user) return;
  if (st.state === "listening") await stopListening();
  if (st.state === "loading" || st.state === "stopping") return;
  st.mode = mode;
  st.audioSec = st.decodeSec = 0;
  for (const b of ui.tabs) b.setAttribute("aria-checked", String(b.dataset.mode === mode));
  try { localStorage.setItem("tstt-mode", mode); } catch (_) {}
  if (mode === "local") {
    ui.waiting.textContent = `Waiting for 127.0.0.1:${port}…`;
    if ((await loopbackPermission()) === "denied")
      ui.waiting.textContent = "This browser is blocking access to apps on this device: allow it in the site settings (left of the address bar), then reload.";
    engines.local.connect();
    if (engines.local.state === "connected") startDemo();
    else { // give a running app a moment to answer before showing the setup instructions
      stopDemo(); setState("connecting"); hint("Connecting to the local app…");
      setTimeout(() => { if (st.mode === "local" && st.state === "connecting") setState("setup"); }, 800);
    }
  } else {
    engines.local.disconnect();
    startDemo();
  }
}
for (const b of ui.tabs) {
  b.onclick = () => setMode(b.dataset.mode, true);
  b.onkeydown = (e) => { // radio group: arrows move the selection
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") { const o = ui.tabs.find((x) => x !== b); o.focus(); setMode(o.dataset.mode, true); }
  };
}
if (port !== DEFAULT_PORT) { // ?port=N: the same commands with --port N
  $("cmd").textContent += ` -s -- --port ${port}`;
  $("cmd-again").textContent += ` --port ${port}`;
  $("cmd-clone").textContent += ` --port ${port}`;
}

// ------------------------------------------------------------------ benchmarks HUD & 1-click self-benchmark
const benchState = { open: null, running: false, samples: null, userSet: false };
const benchModalMode = () => window.innerWidth <= 1020 || window.innerHeight <= 600;

function setBenchOpen(open, user = false) {
  benchState.open = open;
  if (user) benchState.userSet = true;
  ui.bench.hidden = !open;
  ui.benchBackdrop.hidden = !(open && benchModalMode());
  ui.benchToggle.setAttribute("aria-expanded", String(open));
}
function syncBenchLayout() {
  if (!benchState.userSet) setBenchOpen(!benchModalMode());
  else ui.benchBackdrop.hidden = !(benchState.open && benchModalMode());
}
function updateBenchMeta() {
  if (!ui.benchModelTag) return;
  if (st.mode === "browser") {
    const b = engines.browser;
    ui.benchModelTag.textContent = b.spec.bytes ? `${b.spec.label} · ${mb(b.spec.bytes)}` : b.spec.label;
  } else {
    ui.benchModelTag.textContent = engines.local.label || "Local app";
  }
}
function showLiveBench(rt, lastMs) {
  const x = Math.round(rt);
  if (!Number.isFinite(x) || x <= 0) return;
  ui.benchMetrics.hidden = false;
  ui.benchX.textContent = `${x}×`;
  ui.benchXLbl.textContent = "real time";
  ui.benchMs.textContent = `${Math.round(lastMs)} ms`;
  ui.benchMsLbl.textContent = "last decode";
  ui.benchBadge.textContent = `${x}× RT`;
  ui.benchBadge.hidden = false;
  const b = engines.browser;
  const detail = st.mode === "browser" && b.isLoaded()
    ? `${b.spec.label} · ${b.info.threads} thread${b.info.threads > 1 ? "s" : ""} · live mic`
    : "Live session telemetry";
  ui.benchNote.textContent = detail;
  ui.benchNote.classList.remove("err");
}

async function decodeDemoSamples() {
  if (benchState.samples) return benchState.samples;
  const res = await fetch("demo/dictation.m4a");
  if (!res.ok) throw new Error(`Could not fetch sample audio (${res.status})`);
  const buf = await res.arrayBuffer();
  const AC = window.AudioContext || window.webkitAudioContext;
  const ac = new AC();
  let decoded;
  try { decoded = await ac.decodeAudioData(buf); } finally { ac.close().catch(() => {}); }
  const len = Math.ceil(decoded.duration * SR);
  const off = new OfflineAudioContext(1, len, SR);
  const src = off.createBufferSource();
  src.buffer = decoded;
  src.connect(off.destination);
  src.start(0);
  const rendered = await off.startRendering();
  benchState.samples = new Float32Array(rendered.getChannelData(0));
  return benchState.samples;
}

async function runDeviceBenchmark() {
  if (benchState.running || ["loading", "listening", "stopping"].includes(st.state)) return;
  const e = st.mode === "local" && engines.local.state === "connected" ? engines.local : engines.browser;
  benchState.running = true;
  ui.benchRun.disabled = true;
  ui.benchNote.classList.remove("err");
  const prevBtn = ui.benchRun.textContent;
  const onProg = (m) => {
    if (!benchState.running || m.cached) return;
    const pct = m.total ? Math.round((m.loaded / m.total) * 100) : 0;
    ui.benchRun.textContent = `Downloading… ${pct}%`;
    ui.benchNote.textContent = `Fetching ${e.label} (${mb(m.total || e.spec.bytes)}) once…`;
  };
  e.on("progress", onProg);
  try {
    ui.benchRun.textContent = e.kind === "browser" && !e.isLoaded() ? "Loading model…" : "Preparing audio…";
    ui.benchNote.textContent = "Decoding 21.5 s sample clip…";
    const [samples, info] = await Promise.all([decodeDemoSamples(), (async () => {
      const t0 = performance.now();
      const res = await e.prepare();
      return { res, loadMs: performance.now() - t0 };
    })()]);
    cachedModel = e.kind === "browser" ? true : cachedModel;
    ui.benchRun.textContent = "Running engine…";
    ui.benchNote.textContent = `Transcribing ${(samples.length / SR).toFixed(1)} s on this device…`;
    const finals = [];
    const onF = (m) => finals.push(m);
    e.on("final", onF);
    const tDec0 = performance.now();
    e.start({ adaptive_max_seg: false });
    for (let i = 0; i < samples.length; i += 800) e.pushAudio(Float32Array.from(samples.subarray(i, i + 800)));
    await e.stop();
    const wallMs = performance.now() - tDec0;
    e.handlers.final = (e.handlers.final || []).filter((f) => f !== onF);
    const decMs = finals.reduce((a, m) => a + (m.decode_ms || 0), 0) || wallMs;
    const audSec = finals.reduce((a, m) => a + (m.seg_sec || 0), 0) || (samples.length / SR);
    const rt = Math.round((audSec * 1000) / decMs);
    ui.benchMetrics.hidden = false;
    ui.benchX.textContent = `${rt}×`;
    ui.benchXLbl.textContent = "real time";
    ui.benchMs.textContent = `${Math.round(decMs)} ms`;
    ui.benchMsLbl.textContent = `for ${audSec.toFixed(1)} s`;
    ui.benchBadge.textContent = `${rt}× RT`;
    ui.benchBadge.hidden = false;
    const th = info.res && info.res.threads ? `${info.res.threads} thread${info.res.threads > 1 ? "s" : ""}` : "native";
    const modeTag = e.kind === "browser" ? `WASM · ${th}` : "Local app";
    const name = e.kind === "browser" ? e.spec.label : (engines.local.label || "Local");
    ui.benchNote.textContent = `${name} · ${modeTag} · load ${Math.round(info.loadMs)} ms`;
    ui.benchRun.textContent = "Re-run benchmark";
    status();
  } catch (err) {
    ui.benchNote.textContent = err && err.message ? err.message : "Benchmark failed.";
    ui.benchNote.classList.add("err");
    ui.benchRun.textContent = prevBtn;
  } finally {
    e.handlers.progress = (e.handlers.progress || []).filter((f) => f !== onProg);
    benchState.running = false;
    ui.benchRun.disabled = ["loading", "listening", "stopping"].includes(st.state);
  }
}

ui.benchToggle.onclick = () => setBenchOpen(ui.bench.hidden, true);
ui.benchClose.onclick = () => setBenchOpen(false, true);
ui.benchBackdrop.onclick = () => setBenchOpen(false, true);
ui.benchRun.onclick = () => runDeviceBenchmark();
addEventListener("resize", syncBenchLayout);

// ------------------------------------------------------------------ cube + frame loop
const cube = new Cube($("gl"), { reducedMotion: reduced });
cube.assembly = reduced ? 1 : 0; // assembles once on open
function placeButton() {
  cube.resize();
  const b = cube.screenBox() || { cx: $("stage").clientWidth / 2, cy: $("stage").clientHeight / 2, r: 110 };
  Object.assign(ui.cube.style, { left: `${b.cx - b.r}px`, top: `${b.cy - b.r}px`, width: `${2 * b.r}px`, height: `${2 * b.r}px` });
}
addEventListener("resize", placeButton);
let last = performance.now();
function loop(now) {
  const dt = Math.min(0.05, (now - last) / 1000); last = now;
  demoFrame();
  cube.frame(dt, (out) => (st.state === "listening" && mic ? mic.bands(out) : demoBands(out)));
  requestAnimationFrame(loop);
}

// ------------------------------------------------------------------ boot
(async () => {
  placeButton();
  syncBenchLayout();
  if (!engines.browser.supported()) hint("This browser cannot run the in-browser engine (no WebAssembly SIMD). Try the Local app tab.", true);
  if (engines.browser.modelId !== "custom") await setModel(engines.browser.modelId);
  else { ui.models.forEach((x) => (x.hidden = true)); cachedModel = await engines.browser.isCached(); }
  await loadDemo();
  let mode = params.get("mode");
  if (!mode) { try { mode = localStorage.getItem("tstt-mode"); } catch (_) {} }
  document.body.classList.remove("booting");
  requestAnimationFrame(loop);
  if (mode === "local") setMode("local", true); else startDemo();
  if ("serviceWorker" in navigator && (location.protocol === "https:" || location.hostname === "127.0.0.1" || location.hostname === "localhost") && !params.has("nosw"))
    registerSW();
})();

// The service worker also adds the cross-origin isolation headers (COOP/COEP; GitHub Pages cannot send them), which
// the threaded engine needs (SharedArrayBuffer). They apply from the next page load, so when the service worker
// first takes control and the page is not isolated yet, reload once, while the demo is still playing (as
// coi-serviceworker does). sessionStorage stops a reload loop in a browser that ignores the headers.
function registerSW() {
  navigator.serviceWorker.register("sw.js").catch(() => {});
  if (self.crossOriginIsolated || params.has("nocoi")) return;
  const reload = () => {
    let done = false;
    try { done = sessionStorage.getItem("tstt-coi-reload") === "1"; sessionStorage.setItem("tstt-coi-reload", "1"); } catch (_) { done = true; }
    if (!done && ["boot", "demo", "idle", "setup", "connecting"].includes(st.state)) location.reload();
  };
  navigator.serviceWorker.addEventListener("controllerchange", reload); // first visit, or a new sw.js took over
}

// Test hook: run 16 kHz samples through the current engine exactly as the microphone path does (50 ms chunks), then
// stop; resolves with the finals. Used by web/tests/test_web.py to compare with the native engine byte for byte.
st.transcribeSamples = async (samples, { chunk = 800 } = {}) => {
  const e = eng();
  stopDemo();
  st.finals = []; st.partial = ""; st.lastFinalSeg = -1; st.audioSec = st.decodeSec = 0;
  const t0 = performance.now();
  const info = await e.prepare();
  const loadMs = performance.now() - t0;
  const finals = [];
  const onFinal = (m) => finals.push(m);
  e.on("final", onFinal);
  setState("listening");
  e.start({ adaptive_max_seg: false }); // the same segments on every run and machine (compared byte for byte)
  for (let i = 0; i < samples.length; i += chunk) e.pushAudio(Float32Array.from(samples.subarray(i, i + chunk)));
  const stopped = await e.stop();
  e.handlers.final = (e.handlers.final || []).filter((f) => f !== onFinal);
  setState("stopped");
  const dec = finals.reduce((a, m) => a + m.decode_ms, 0) / 1000, aud = finals.reduce((a, m) => a + m.seg_sec, 0);
  return { finals: finals.map((m) => ({ start: m.audio_start, end: m.audio_end, reason: m.reason, text: m.text })),
    final_speed: aud / dec, load_ms: loadMs, info, stopped };
};

// Test hook: feed 16 kHz samples in real time (one 50 ms chunk every 50 ms, like the microphone), then stop. Returns
// the push time of every chunk and the arrival time of every partial/final, for latency measurements
// (web/tests/bench_web.py). Works in every browser (no fake microphone needed).
st.liveSamples = async (samples, { chunk = 800, config } = {}) => {
  const e = eng();
  stopDemo();
  st.finals = []; st.partial = ""; st.lastFinalSeg = -1; st.audioSec = st.decodeSec = 0;
  await e.prepare();
  const evs = [], pushes = [];
  const onP = (m) => evs.push({ kind: "partial", t: performance.now(), seg: m.seg, end: m.audio_end, decode_ms: m.decode_ms, seg_sec: m.seg_sec, text: m.text });
  const onF = (m) => evs.push({ kind: "final", t: performance.now(), seg: m.seg, start: m.audio_start, end: m.audio_end, decode_ms: m.decode_ms, seg_sec: m.seg_sec, reason: m.reason, text: m.text });
  e.on("partial", onP); e.on("final", onF);
  setState("listening");
  e.start(config);
  const t0 = performance.now();
  for (let i = 0, k = 0; i < samples.length; i += chunk, k++) {
    const due = t0 + k * (chunk / 16);
    const wait = due - performance.now();
    if (wait > 0) await new Promise((r) => setTimeout(r, wait));
    pushes.push(performance.now());
    e.pushAudio(Float32Array.from(samples.subarray(i, i + chunk)));
  }
  const tStop = performance.now();
  const stopped = await e.stop();
  e.handlers.partial = (e.handlers.partial || []).filter((f) => f !== onP);
  e.handlers.final = (e.handlers.final || []).filter((f) => f !== onF);
  setState("stopped");
  return { pushes, events: evs, chunk, t_stop: tStop, stopped, memory: e.memory ? await e.memory() : {} };
};
