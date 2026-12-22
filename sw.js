// Cache the page on first visit so that later visits work without a connection.
const NAME = "sanchay-v2", FILES = ["./", "index.html", "edge_model.js", "scorer.js", "i18n.js"];
self.addEventListener("install", (e) => e.waitUntil(caches.open(NAME).then((c) => c.addAll(FILES))));
self.addEventListener("fetch", (e) => {
  if (e.request.method === "GET" && !e.request.url.includes("/api/"))
    e.respondWith(caches.match(e.request).then((r) => r || fetch(e.request)));
});
