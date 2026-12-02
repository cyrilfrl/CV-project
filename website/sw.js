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
  event.waitUntil((async () => {
    const cache = await caches.open(CACHE);
    await cache.addAll(APP.map((url) => new Request(url, { cache: 'reload' })));
    // The Pyodide files only change with VERSION: download only the missing ones.
    for (const url of RUNTIME) {
      if (!(await cache.match(url))) await cache.add(new Request(url, { cache: 'reload' }));
    }
    await self.skipWaiting();
  })());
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

    if (new URL(request.url).pathname.includes('/src/pyodide/')) {
      return (await cache.match(key, { ignoreSearch: true })) || fetch(request);
    }
    // Page, worker and pipeline: network first so a new version shows at once,
    // the saved copy only when offline.
    try {
      const response = await fetch(request);
      if (response.ok) cache.put(key, response.clone());
      return response;
    } catch (error) {
      const cached = await cache.match(key, { ignoreSearch: true });
      if (cached) return cached;
      throw error;
    }
  })());
});
