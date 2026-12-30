/* VisionInspect AI Offline-Capable Service Worker (v5.0 r4) */
const CACHE_NAME = "vision-inspect-v5-pwa-r4";
const APP_SHELL = [
  "/",
  "/pico.jpg",
  "/inter.woff2",
  "/manifest.webmanifest",
  "/icons/icon-192.png",
  "/icons/icon-512.png",
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then(async (cache) => {
      await cache.addAll(APP_SHELL);
      // Include Vite's fingerprinted stylesheet and entry module on the first install.
      const html = await (await cache.match("/")).text();
      const assets = Array.from(
        html.matchAll(/(?:href|src)="(\/assets\/[^"]+\.(?:js|css))"/g),
        (match) => match[1],
      );
      await cache.addAll([...new Set(assets)]);
    }),
  );
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(
          keys
            .filter((k) => k.startsWith("vision-inspect-") && k !== CACHE_NAME)
            .map((k) => caches.delete(k)),
        ),
      ),
  );
  self.clients.claim();
});

self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET") return;

  const url = new URL(req.url);
  const isSameOrigin = url.origin === self.location.origin;
  const isOrtCdn = url.hostname === "cdn.jsdelivr.net" && url.pathname.includes("onnxruntime-web");

  // Cache-first for heavy static assets: quantized ONNX model, sample images, icons, and ORT WASM/WebGPU bundles
  const isImmutableAsset =
    (isSameOrigin &&
      (url.pathname.startsWith("/models/") ||
        url.pathname.startsWith("/samples/") ||
        url.pathname.startsWith("/icons/"))) ||
    isOrtCdn;

  if (isImmutableAsset) {
    event.respondWith(
      caches.match(req).then((cached) => {
        if (cached) return cached;
        return fetch(req).then((resp) => {
          if (resp && (resp.ok || resp.type === "opaque")) {
            const copy = resp.clone();
            caches
              .open(CACHE_NAME)
              .then((cache) => cache.put(req, copy))
              .catch(() => {});
          }
          return resp;
        });
      }),
    );
    return;
  }

  // Network-first with cache fallback for HTML shell and edge API endpoints
  if (isSameOrigin) {
    event.respondWith(
      fetch(req)
        .then((resp) => {
          if (resp && resp.ok) {
            const copy = resp.clone();
            caches
              .open(CACHE_NAME)
              .then((cache) => cache.put(req, copy))
              .catch(() => {});
          }
          return resp;
        })
        .catch(() => caches.match(req).then((cached) => cached || caches.match("/"))),
    );
  }
});
