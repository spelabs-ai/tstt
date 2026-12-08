// Service worker:
// 1. Lets the page open offline after one visit. Network first for the page's own files (so a deploy is picked up at
//    once), falling back to the last copy. Models are not handled here: the engine worker keeps them in Cache Storage
//    itself ("tstt-models-v1") and reads them from there before going to the network.
// 2. Cross-origin isolation: adds COOP/COEP to the page's own responses (GitHub Pages cannot set headers), so the
//    page gets SharedArrayBuffer and the threaded WASM engine can run. The page loads nothing from other origins,
//    so "require-corp" blocks nothing. app.js reloads once when this worker first takes control.
const SHELL = "tstt-shell-v4";
const COI = { "Cross-Origin-Opener-Policy": "same-origin", "Cross-Origin-Embedder-Policy": "require-corp",
  "Cross-Origin-Resource-Policy": "same-origin" };
self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (e) => e.waitUntil((async () => {
  for (const k of await caches.keys()) if (k.startsWith("tstt-shell-") && k !== SHELL) await caches.delete(k);
  await self.clients.claim();
})()));

function isolated(r) {
  if (!r || r.type === "opaque" || r.type === "opaqueredirect" || r.status === 0) return r;
  const h = new Headers(r.headers);
  for (const [k, v] of Object.entries(COI)) h.set(k, v);
  return new Response(r.body, { status: r.status, statusText: r.statusText, headers: h });
}

const isModel = (p) => /\.tstt(\.json|\.part\d+)?$/.test(p);

self.addEventListener("fetch", (e) => {
  const url = new URL(e.request.url);
  if (e.request.method !== "GET" || url.origin !== location.origin || isModel(url.pathname)) return;
  e.respondWith((async () => {
    const cache = await caches.open(SHELL);
    try {
      const r = await fetch(e.request);
      if (r.ok && r.status === 200) cache.put(e.request, r.clone()).catch(() => {});
      return isolated(r);
    } catch (err) {
      const hit = await cache.match(e.request, { ignoreSearch: true });
      if (hit) return isolated(hit);
      throw err;
    }
  })());
});
