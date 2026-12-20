/* Service worker HUUHUU CHEVAL : l'appli s'ouvre même sans réseau.
 *
 * - l'appli elle-même (HTML, CSS, JS, icônes) : en cache dès l'installation,
 *   puis rafraîchie en arrière-plan (la nouvelle version sert au lancement suivant) ;
 * - les données (donnees/*.json) : réseau d'abord, dernier cache sinon ;
 * - les polices Google : cache après le premier chargement.
 */
const VERSION = 'huuhuu-v1';
const APPLI = [
  './',
  'index.html',
  'app.css',
  'app.js',
  'cheval.svg',
  'manifest.webmanifest',
  'icones/icone-192.png',
  'icones/icone-512.png',
  'icones/favicon.png',
];

self.addEventListener('install', (evenement) => {
  evenement.waitUntil(
    caches.open(VERSION).then((cache) => cache.addAll(APPLI)).then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', (evenement) => {
  evenement.waitUntil(
    caches.keys()
      .then((cles) => Promise.all(cles.filter((cle) => cle !== VERSION).map((cle) => caches.delete(cle))))
      .then(() => self.clients.claim())
  );
});

async function reseauDAbord(requete) {
  const cache = await caches.open(VERSION);
  try {
    const reponse = await fetch(requete, { cache: 'no-store' });
    if (reponse.ok) cache.put(requete, reponse.clone());
    return reponse;
  } catch (erreur) {
    const enCache = await cache.match(requete);
    if (enCache) return enCache;
    throw erreur;
  }
}

async function cacheDAbord(requete) {
  const cache = await caches.open(VERSION);
  const enCache = await cache.match(requete);
  if (enCache) return enCache;
  const reponse = await fetch(requete);
  if (reponse.ok || reponse.type === 'opaque') cache.put(requete, reponse.clone());
  return reponse;
}

async function cachePuisMiseAJour(evenement) {
  const cache = await caches.open(VERSION);
  const enCache = await cache.match(evenement.request);
  const miseAJour = fetch(evenement.request)
    .then((reponse) => {
      if (reponse.ok) cache.put(evenement.request, reponse.clone());
      return reponse;
    });
  if (enCache) {
    evenement.waitUntil(miseAJour.catch(() => undefined));
    return enCache;
  }
  return miseAJour;
}

self.addEventListener('fetch', (evenement) => {
  const requete = evenement.request;
  if (requete.method !== 'GET') return;
  const url = new URL(requete.url);
  if (url.origin === self.location.origin && url.pathname.includes('/donnees/')) {
    evenement.respondWith(reseauDAbord(requete));
  } else if (url.origin === self.location.origin) {
    evenement.respondWith(cachePuisMiseAJour(evenement));
  } else if (url.hostname.endsWith('fonts.googleapis.com') || url.hostname.endsWith('fonts.gstatic.com')) {
    evenement.respondWith(cacheDAbord(requete));
  }
});
