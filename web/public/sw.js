// Vice service worker: the studio is browser-local by design — this makes
// offline a real property instead of an accident. Precache the shell + WASM
// core on install (covers first-visit-then-offline); runtime cache-first for
// same-origin GETs (JS chunks, WASM); network-first for navigations so an
// online load always boots fresh HTML and can never stick on a stale shell —
// cache fallback only serves reloads that truly fail (offline/dev restart).
// Version the cache name to roll forward; old caches are purged on activate,
// which also heals clients stuck on a previous version's entries. The name is
// rewritten by scripts/generate-sw-precache.mjs from a hash of the precached
// assets' CONTENT, so a rebuild that changes the wasm (same URL, same chunk
// names) still updates the worker instead of serving stale bytes forever.
const CACHE = "vice-47dfb5f809ed";
const PRECACHE = ["/","/wasm/core.js","/wasm/core.wasm","/favicon.ico","/icon.svg","/manifest.webmanifest","/_next/static/chunks/02m1jxrk0apc-.css","/_next/static/chunks/0cz1d0mv5g_q7.js","/_next/static/chunks/0r-_v7r40bqq6.js","/_next/static/chunks/0uyl-6artxdov.js","/_next/static/chunks/1ns6smzz0vpvs.js","/_next/static/chunks/1pjxzz0efzdkp.js","/_next/static/chunks/2k83-yxlcd3ep.js","/_next/static/chunks/3-lf9nf5di13m.js","/_next/static/chunks/3-tnfsmfboyis.js","/_next/static/chunks/40x24_svp_9bi.js","/_next/static/chunks/turbopack-073jn8_h2rrkb.js","/_next/static/chunks/turbopack-2lihmh2pdnr2x.js","/_next/static/media/3d3978563ae3a09d-s.0l8w208wxq0b6.woff2","/_next/static/media/449ca871b3feda0d-s.40cuxcnm0oaf2.woff2","/_next/static/media/5f7025a340c0f0da-s.p.27fa3ydrbgk29.woff2","/_next/static/media/7c52e903be9475d0-s.374pt361uf0i1.woff2","/_next/static/media/c40ab104e8736d09-s.40nt-n84502dc.woff2","/_next/static/media/cfe9c2fe62ba3ef4-s.32x6y39z_3rlw.woff2","/_next/static/media/ec33ee2db8337cf3-s.3fktc8x8zr9e8.woff2","/_next/static/chunks/turbopack-worker-1hrsqshz0gfey.js#params=%5B%5B%22%2F_next%2Fstatic%2Fchunks%2Fturbopack-2lihmh2pdnr2x.js%22%2C%22%2F_next%2Fstatic%2Fchunks%2Fturbopack-073jn8_h2rrkb.js%22%2C%22%2F_next%2Fstatic%2Fchunks%2F3-lf9nf5di13m.js%22%5D%2C%22%22%2C%22%2F_next%2F%22%2Cnull%2Cnull%5D"];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches
      .open(CACHE)
      // One missing URL must not discard the whole offline shell: addAll is
      // atomic, so a single stale entry used to leave nothing cached at all.
      .then((c) => Promise.allSettled(PRECACHE.map((u) => c.add(u))))
      .then(() => self.skipWaiting()),
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches
      .keys()
      // Only purge THIS app's caches: the origin may host other tools whose
      // cache-first navigation data must not be deleted by a Vice deploy.
      .then((keys) => Promise.all(keys.filter((k) => k.startsWith("vice-") && k !== CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim()),
  );
});

self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET") return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return; // fonts/CDN stay network
  if (req.mode === "navigate") {
    // Reloads must work offline: try network, fall back to cached shell.
    event.respondWith(
      fetch(req)
        .then((res) => {
          // A redirected response cannot be served back for this request later
          // (the response URL no longer matches), so it is never cached.
          if (res.ok && !res.redirected) {
            const copy = res.clone();
            caches.open(CACHE).then((c) => c.put(req, copy));
          }
          return res;
        })
        .catch(() => caches.match("/")),
    );
    return;
  }
  event.respondWith(
    caches.match(req).then(
      (hit) =>
        hit ||
        fetch(req).then((res) => {
          // Never cache failed/redirected responses — a poisoned cache-first
          // entry would serve the error forever.
          if (res.ok && !res.redirected) {
            const copy = res.clone();
            caches.open(CACHE).then((c) => c.put(req, copy));
          }
          return res;
        }),
    ),
  );
});
