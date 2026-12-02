// Stores the whole site on the device so it works in airplane mode.
// Change VERSION whenever the files in src/pyodide change.
const VERSION = 'v4';
const CACHE = `camera-pipeline-${VERSION}`;
const RUNTIME = [
  'pyodide.js',
  'pyodide.asm.js',
  'pyodide.asm.wasm',
  'python_stdlib.zip',
  'pyodide-lock.json',
  'numpy-2.2.5-cp313-cp313-pyemscripten_2025_0_wasm32.whl',
  'opencv_python-4.11.0.86-cp313-cp313-pyemscripten_2025_0_wasm32.whl',
].map((file) => `src/pyodide/${file}`);
const APP = ['./', 'src/worker.js', 'src/pipeline.py'];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE)
      .then((cache) => cache.addAll([...APP, ...RUNTIME].map((url) => new Request(url, { cache: 'reload' }))))
      .then(() => self.skipWaiting()),
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((key) => key !== CACHE).map((key) => caches.delete(key))))
      .then(() => self.clients.claim()),
  );
});

self.addEventListener('fetch', (event) => {
  const { request } = event;
  if (request.method !== 'GET' || new URL(request.url).origin !== location.origin) return;

  event.respondWith((async () => {
    const cache = await caches.open(CACHE);
    const key = request.mode === 'navigate' ? './' : request;
    const cached = await cache.match(key, { ignoreSearch: true });

    if (new URL(request.url).pathname.includes('/src/pyodide/')) {
      return cached || fetch(request);
    }
    // Page and pipeline: answer instantly, refresh in the background for next time.
    const refresh = fetch(request).then((response) => {
      if (response.ok) cache.put(key, response.clone());
      return response;
    });
    if (cached) {
      event.waitUntil(refresh.catch(() => {}));
      return cached;
    }
    return refresh;
  })());
});
