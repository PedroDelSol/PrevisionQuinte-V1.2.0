/* Moteur embarqué HUUHUU CHEVAL (appli Android).
 *
 * Fait tourner le code Python du projet dans le téléphone avec Pyodide.
 * Il tourne normalement dans un Web Worker (worker.mjs) pour que
 * l'interface reste fluide ; si le téléphone refuse le worker, l'appli
 * le charge directement dans la page (même code, même messages).
 *
 * Fichiers lus à côté de ce script (ajoutés par `python -m mobile.preparer_android`) :
 * - ../pyodide/        : Python + numpy + pandas + joblib (WebAssembly)
 * - moteur.zip         : le code Python du projet (src/, config.py, ...)
 * - modeles.zip        : les modèles CatBoost exportés en Python pur
 * - base.db            : la base SQLite livrée avec l'appli
 * - version.json       : version de la base livrée
 *
 * La base du téléphone vit dans IndexedDB (/appli/data) : elle survit aux
 * redémarrages et aux mises à jour de l'appli.
 */
import { loadPyodide } from '../pyodide/pyodide.mjs';

const DOSSIER_DONNEES = '/appli/data';
const BASE = DOSSIER_DONNEES + '/prevision_quinte.db';
const MARQUEUR = DOSSIER_DONNEES + '/base_livree.json';

let py = null;
let api = null;
let file = Promise.resolve();
const telechargements = new Map();
let numero = 0;
const bilanReseau = { reussis: 0, echecs: 0 };

let envoyer = () => {};

function progression(texte) {
  envoyer({ type: 'progression', texte });
}

function lireFichier(nom) {
  return fetch(new URL(nom, import.meta.url)).then((reponse) => {
    if (!reponse.ok) throw new Error(nom + ' introuvable (' + reponse.status + ')');
    return reponse;
  });
}

function synchroniserDisque(depuisDisque) {
  return new Promise((resoudre, rejeter) => {
    py.FS.syncfs(depuisDisque, (erreur) => (erreur ? rejeter(erreur) : resoudre()));
  });
}

function existe(chemin) {
  try { py.FS.stat(chemin); return true; } catch (e) { return false; }
}

/* Python demande une adresse : l'appli la télécharge (HTTP natif). */
function telecharger(url) {
  return new Promise((resoudre) => {
    const id = ++numero;
    telechargements.set(id, resoudre);
    envoyer({ type: 'telecharger', id, url });
  });
}

async function installerBase() {
  const livree = await (await lireFichier('version.json')).json();
  let installee = null;
  if (existe(MARQUEUR)) {
    installee = JSON.parse(py.FS.readFile(MARQUEUR, { encoding: 'utf8' }));
  }
  let remplacer = !existe(BASE);
  if (!remplacer && (!installee || installee.version !== livree.version)) {
    // Nouvelle version de l'appli : on ne reprend la base livrée que si elle
    // est plus récente que celle du téléphone (synchronisée entre-temps).
    const derniere = py.runPython(`
import sqlite3
conn = sqlite3.connect(${JSON.stringify(BASE)})
try:
    ligne = conn.execute("SELECT MAX(date_course) FROM courses").fetchone()
finally:
    conn.close()
ligne[0] or ''`);
    remplacer = (livree.derniere_course || '') >= derniere;
  }
  if (remplacer) {
    progression('Installation de la base des courses…');
    const contenu = new Uint8Array(await (await lireFichier('base.db')).arrayBuffer());
    for (const suffixe of ['', '-wal', '-shm']) {
      if (existe(BASE + suffixe)) py.FS.unlink(BASE + suffixe);
    }
    py.FS.writeFile(BASE, contenu);
  }
  py.FS.writeFile(MARQUEUR, JSON.stringify(livree));
  await synchroniserDisque(false);
}

async function demarrer() {
  progression('Le cheval enfile ses fers (Python)…');
  py = await loadPyodide({ indexURL: new URL('../pyodide/', import.meta.url).href });
  progression('Chargement de pandas…');
  await py.loadPackage(['numpy', 'pandas', 'joblib', 'tzdata'], { messageCallback: () => {} });

  progression('Chargement du moteur…');
  py.unpackArchive(await (await lireFichier('moteur.zip')).arrayBuffer(), 'zip', { extractDir: '/appli' });
  py.unpackArchive(await (await lireFichier('modeles.zip')).arrayBuffer(), 'zip', { extractDir: '/appli/modeles_mobile' });

  py.FS.mkdirTree(DOSSIER_DONNEES);
  py.FS.mount(py.FS.filesystems.IDBFS, {}, DOSSIER_DONNEES);
  await synchroniserDisque(true);
  await installerBase();

  progression('Le cheval s\'échauffe…');
  py.runPython("import sys\nif '/appli' not in sys.path: sys.path.insert(0, '/appli')");
  api = py.pyimport('mobile.api_embarquee');
  return JSON.parse(api.demarrer('/appli/modeles_mobile'));
}

const APPELS = {
  demarrer,
  etat: async () => JSON.parse(api.etat()),
  courses: async () => JSON.parse(api.courses()),
  archives: async () => JSON.parse(api.archives()),
  bilan: async () => JSON.parse(api.bilan()),
  pronostic: async (code) => {
    const resultat = JSON.parse(api.pronostic(code));
    await synchroniserDisque(false); // le pronostic est archivé dans la base
    return resultat;
  },
  synchroniser: async () => {
    bilanReseau.reussis = 0;
    bilanReseau.echecs = 0;
    const resultat = JSON.parse(await api.synchroniser(telecharger));
    if (bilanReseau.echecs && !bilanReseau.reussis) {
      // Rien n'a répondu : ne pas faire croire que la synchro a eu lieu.
      throw new Error('PMU injoignable (' + bilanReseau.echecs + ' requêtes en échec)');
    }
    api.noter_synchro();
    await synchroniserDisque(false);
    return resultat;
  },
};

/* Branche le moteur sur un canal de messages et renvoie la fonction qui
 * reçoit les messages de l'appli. */
export function installer(envoyerMessage) {
  envoyer = envoyerMessage;
  return function recevoir(message) {
    if (message.type === 'telecharge') {
      const resoudre = telechargements.get(message.id);
      telechargements.delete(message.id);
      if (message.echec) bilanReseau.echecs += 1;
      else bilanReseau.reussis += 1;
      if (resoudre) resoudre(message.texte);
      return;
    }
    if (message.type !== 'appel') return;
    // Un appel à la fois : la base et le cache des variables sont partagés.
    file = file.then(async () => {
      try {
        const resultat = await APPELS[message.nom](...(message.args || []));
        envoyer({ id: message.id, ok: true, resultat });
      } catch (erreur) {
        console.error(erreur);
        envoyer({ id: message.id, ok: false, erreur: String((erreur && erreur.message) || erreur).slice(-600) });
      }
    });
  };
}
