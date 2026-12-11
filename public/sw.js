const CACHE_NAME = 'percy-web-chat-v17';
const APP_SHELL = [
  '/',
  '/app.js?v=18',
  '/js/message-format.js?v=6',
  '/js/attachment-utils.js?v=2',
  '/style.css?v=12',
  '/fonts/vt323.ttf',
  '/images/radiance-border.svg',
  '/images/percy-oracle.png',
  '/images/ren-warrior.png',
  '/manifest.webmanifest?v=3',
  '/icon-192.png',
  '/icon-512.png',
  '/apple-touch-icon.png',
  '/531.html',
  '/531.js',
  '/531.css',
  '/531.webmanifest',
  '/531-icon-192.png',
  '/531-icon-512.png',
  '/531-apple-touch-icon.png',
];

self.addEventListener('install', (event) => {
  event.waitUntil(caches.open(CACHE_NAME).then((cache) => cache.addAll(APP_SHELL)));
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys().then((keys) => Promise.all(
      keys.filter((key) => key !== CACHE_NAME).map((key) => caches.delete(key))
    )).then(() => self.clients.claim())
  );
});

async function networkFirst(request) {
  try {
    const response = await fetch(request);
    if (response && response.status === 200 && response.type === 'basic') {
      const copy = response.clone();
      caches.open(CACHE_NAME).then((cache) => cache.put(request, copy));
    }
    return response;
  } catch (error) {
    const cached = await caches.match(request);
    if (cached) return cached;
    throw error;
  }
}

self.addEventListener('fetch', (event) => {
  const { request } = event;
  if (request.method !== 'GET') return;

  const url = new URL(request.url);
  if (url.origin !== self.location.origin) return;
  if (url.pathname.startsWith('/api/')) return;

  event.respondWith(networkFirst(request));
});
