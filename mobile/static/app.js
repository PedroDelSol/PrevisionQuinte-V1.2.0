/* HUUHUU CHEVAL : appli mobile.
 *
 * Deux sources de données, mêmes écrans (Accueil, Top 5, Mes paris) :
 * - appli Android : le moteur Python tourne dans le téléphone (moteur/,
 *   Pyodide dans un Web Worker), avec sa base SQLite et la synchro PMU ;
 * - version web : fichiers JSON produits par `python -m mobile.exporter`.
 * Tout le texte venu des données passe par textContent (jamais innerHTML).
 */
(function () {
  'use strict';

  const ecran = document.getElementById('ecran');
  const bandeau = document.getElementById('bandeau');
  const cache = new Map();
  const etatUi = { fou: false, filtre: 5, ouvert: null, pari: 'quinte' };

  const LIBELLES_PARIS = { tierce: 'Tiercé', quarte: 'Quarté+', quinte: 'Quinté+' };
  const TAILLES_PARIS = { tierce: 3, quarte: 4, quinte: 5 };
  const PHRASES = {
    'Ordre': 'DANS L\'ORDRE !! Le cheval est un génie',
    'Désordre': 'Tout est là, en vrac. HUUHUU !',
    'Bonus 4': 'Les 4 premiers sont dedans !',
    'Bonus 4 sur 5': '4 des 5 premiers, ça rapporte !',
    'Bonus 3': 'Les 3 premiers sont dedans !',
    'Perdu': 'Le cheval a mangé ses fers',
  };
  const BULLES = ['Salut toi, on parie ?', 'J\'ai bavé sur le programme', 'Fais-moi confiance (ou pas)', 'Mes ailes ? Pour aller plus vite.'];

  /* ---------- Outils ---------- */

  function h(balise, attributs, ...enfants) {
    const el = document.createElement(balise);
    for (const [cle, valeur] of Object.entries(attributs || {})) {
      if (valeur === null || valeur === undefined || valeur === false) continue;
      if (cle === 'class') el.className = valeur;
      else if (cle === 'style') el.setAttribute('style', valeur);
      else if (cle.startsWith('on')) el.addEventListener(cle.slice(2), valeur);
      else el.setAttribute(cle, valeur === true ? '' : String(valeur));
    }
    for (const enfant of enfants.flat()) {
      if (enfant === null || enfant === undefined || enfant === false) continue;
      el.append(enfant instanceof Node ? enfant : document.createTextNode(String(enfant)));
    }
    return el;
  }

  async function lire(chemin) {
    if (cache.has(chemin)) return cache.get(chemin);
    const reponse = await fetch('donnees/' + chemin);
    if (!reponse.ok) throw new Error(chemin + ' : ' + reponse.status);
    const donnees = await reponse.json();
    cache.set(chemin, donnees);
    return donnees;
  }

  /* Version web : fichiers JSON déjà calculés. */
  function sourceStatique() {
    return {
      embarque: false,
      etat: () => lire('etat.json'),
      courses: async () => (await lire('courses.json')).filter((c) => c.fichier),
      pronostic: async (code) => {
        const course = (await lire('courses.json')).find((c) => c.code_source === code);
        return lire(course.fichier);
      },
      archives: () => lire('archives.json'),
      bilan: () => lire('bilan.json'),
    };
  }

  /* Canal vers le moteur : un Web Worker si possible, sinon la page elle-même
   * (même code, l'interface se fige seulement pendant les calculs). */
  function transportMoteur(surMessage) {
    let envoyer = null;
    let mode = null;
    const enAttente = [];
    function vider(fonction) {
      envoyer = fonction;
      enAttente.splice(0).forEach((message) => fonction(message));
    }
    async function passerDansLaPage() {
      if (mode) return;
      mode = 'page';
      const { installer } = await import('./moteur/moteur.mjs');
      vider(installer((message) => surMessage(message)));
    }
    if (new URLSearchParams(location.search).has('sansworker')) {
      passerDansLaPage();
      return (message) => (envoyer ? envoyer(message) : enAttente.push(message));
    }
    try {
      const travailleur = new Worker('moteur/worker.mjs', { type: 'module' });
      const delai = setTimeout(() => { if (!mode) { travailleur.terminate(); passerDansLaPage(); } }, 20000);
      travailleur.addEventListener('message', (evenement) => {
        if (evenement.data.type === 'worker-pret') {
          if (mode) return;
          mode = 'worker';
          clearTimeout(delai);
          vider((message) => travailleur.postMessage(message));
          return;
        }
        surMessage(evenement.data);
      });
      travailleur.addEventListener('error', (evenement) => {
        if (mode) return;
        evenement.preventDefault();
        clearTimeout(delai);
        travailleur.terminate();
        passerDansLaPage();
      });
    } catch (e) {
      passerDansLaPage();
    }
    return (message) => (envoyer ? envoyer(message) : enAttente.push(message));
  }

  /* Appli Android : le moteur Python du projet, dans le téléphone. */
  function sourceEmbarquee() {
    const attentes = new Map();
    let numero = 0;
    async function surMessage(message) {
      if (message.type === 'telecharger') {
        // Le réseau passe par l'appli (HTTP natif d'Android), pas par Python.
        let texte = null;
        let echec = false;
        try {
          const reponse = await fetch(message.url, { headers: { Accept: 'application/json' } });
          if (reponse.ok) texte = await reponse.text();
          else echec = reponse.status !== 404;
        } catch (e) { echec = true; }
        envoyerMoteur({ type: 'telecharge', id: message.id, texte, echec });
        return;
      }
      if (message.type === 'progression') { afficherProgression(message.texte); return; }
      const attente = attentes.get(message.id);
      if (!attente) return;
      attentes.delete(message.id);
      if (message.ok) attente.resoudre(message.resultat);
      else attente.rejeter(new Error(message.erreur));
    }
    const envoyerMoteur = transportMoteur(surMessage);
    function appeler(nom, ...args) {
      return new Promise((resoudre, rejeter) => {
        const id = ++numero;
        attentes.set(id, { resoudre, rejeter });
        envoyerMoteur({ type: 'appel', id, nom, args });
      });
    }
    const prets = appeler('demarrer');
    const memo = new Map();
    async function memoriser(cle, fonction) {
      if (!memo.has(cle)) memo.set(cle, fonction().catch((e) => { memo.delete(cle); throw e; }));
      return memo.get(cle);
    }
    return {
      embarque: true,
      pret: prets,
      etat: async () => { await prets; return appeler('etat'); },
      courses: () => memoriser('courses', async () => { await prets; return appeler('courses'); }),
      pronostic: (code) => memoriser('prono:' + code, async () => { await prets; return appeler('pronostic', code); }),
      archives: () => memoriser('archives', async () => { await prets; return appeler('archives'); }),
      bilan: () => memoriser('bilan', async () => { await prets; return appeler('bilan'); }),
      synchroniser: async () => {
        await prets;
        const resultat = await appeler('synchroniser');
        memo.clear();
        return resultat;
      },
    };
  }

  const estAndroid = !!(window.Capacitor && window.Capacitor.isNativePlatform && window.Capacitor.isNativePlatform());
  const source = estAndroid || new URLSearchParams(location.search).has('embarque') ? sourceEmbarquee() : sourceStatique();

  function afficherProgression(texte) {
    const zone = document.getElementById('progression');
    if (zone) zone.textContent = texte;
  }

  const pct = (p) => (p === null || p === undefined ? '–' : Math.round(p * 100) + ' %');
  const cote = (c) => (c === null || c === undefined ? '–' : Number(c).toFixed(1).replace('.', ','));
  function heure(valeur) {
    const trouve = /(\d{2}:\d{2})/.exec(valeur || '');
    return trouve ? trouve[1].replace(':', 'h') : '';
  }
  function jour(valeur) {
    if (!valeur) return '';
    const d = new Date(String(valeur).slice(0, 10) + 'T12:00:00');
    return d.toLocaleDateString('fr-FR', { weekday: 'long', day: 'numeric', month: 'long' });
  }
  function jourCourt(valeur) {
    if (!valeur) return '';
    const d = new Date(String(valeur).slice(0, 10) + 'T12:00:00');
    return d.toLocaleDateString('fr-FR', { weekday: 'short', day: 'numeric', month: 'short' });
  }
  function ilYa(iso) {
    const minutes = Math.round((Date.now() - new Date(iso).getTime()) / 60000);
    if (!isFinite(minutes)) return '';
    if (minutes < 2) return 'à l\'instant';
    if (minutes < 60) return 'il y a ' + minutes + ' min';
    const heures = Math.round(minutes / 60);
    if (heures < 48) return 'il y a ' + heures + ' h';
    return 'il y a ' + Math.round(heures / 24) + ' jours';
  }
  const mouvementReduit = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  function imgCheval(classe, alt) {
    return h('img', { class: classe, src: 'cheval.svg', alt: alt || '', width: 445, height: 400 });
  }

  function vide(message) {
    return h('div', { class: 'vide' }, imgCheval('', 'Le cheval, perplexe'), h('p', {}, message));
  }

  function afficher(...noeuds) {
    ecran.replaceChildren(...noeuds);
  }

  function erreur(e) {
    afficher(vide('Le cheval n\'a pas trouvé ses données. Vérifie ta connexion puis réessaie.'));
    console.error(e);
  }

  /* ---------- Accueil ---------- */

  async function ecranAccueil() {
    const [courses, etat] = await Promise.all([source.courses(), source.etat()]);
    const prochaine = courses[0];
    const bulle = h('div', { class: 'bulle' }, etatUi.fou ? 'HUUUHUUUHUUU !!' : BULLES[Math.floor(Math.random() * BULLES.length)]);
    const cheval = imgCheval(etatUi.fou ? 'cheval fou' : 'cheval', 'Le cheval mascotte, avec ses ailes roses');

    const bouton = h('button', {
      class: 'gros-bouton',
      type: 'button',
      onclick: () => {
        etatUi.fou = true;
        cheval.className = 'cheval fou';
        bulle.textContent = 'HUUUHUUUHUUU !!';
        if (navigator.vibrate) navigator.vibrate([60, 40, 60]);
        const cible = prochaine ? '#/top/' + encodeURIComponent(prochaine.code_source) : '#/paris';
        setTimeout(() => { etatUi.fou = false; location.hash = cible; }, mouvementReduit() ? 0 : 900);
      },
    }, 'LANCE LE CHEVAL');

    const blocs = [
      h('div', { class: 'entete' },
        h('h1', {}, 'HUUHUU', h('br'), 'CHEVAL'),
        h('span', { class: 'sticker' }, 'PRONO DU JOUR')),
      h('div', { class: 'scene' }, cheval, bulle),
    ];

    if (prochaine) {
      blocs.push(carteCourse(prochaine), bouton);
    } else {
      blocs.push(h('div', { class: 'carte' },
        h('span', { class: 'surtitre' }, 'PAS DE QUINTÉ+ À VENIR'),
        h('p', { class: 'details' }, 'Le programme n\'est pas encore publié. Le cheval va voir tes derniers paris en attendant.')), bouton);
    }

    const autres = courses.filter((c) => c !== prochaine);
    if (autres.length) {
      blocs.push(h('h2', { class: 'section-titre' }, 'LES SUIVANTS'),
        h('div', { class: 'defile' }, autres.map((c) => h('a', {
          class: 'vignette', href: '#/top/' + encodeURIComponent(c.code_source),
        }, h('b', {}, c.hippodrome || 'Quinté+'), h('span', {}, jourCourt(c.date_course) + ' · ' + heure(c.heure_depart))))));
    }

    if (source.embarque) {
      blocs.push(blocSynchro(etat));
    } else {
      blocs.push(h('p', { class: 'pied' }, 'Pronos calculés ' + ilYa(etat.genere_le) + '. Pour le fun, pas un conseil de pari.'));
    }
    afficher(...blocs);
  }

  function blocSynchro(etat) {
    const statut = h('p', { class: 'pied', role: 'status' },
      etat.derniere_synchro ? 'Dernière synchro PMU ' + ilYa(etat.derniere_synchro) + '.' : 'Jamais synchronisé avec le PMU.',
      ' Dernière arrivée connue : ' + (etat.derniere_arrivee ? jourCourt(etat.derniere_arrivee) : '–'));
    const bouton = h('button', {
      class: 'petit-bouton', type: 'button',
      onclick: async () => {
        bouton.disabled = true;
        bouton.textContent = 'Le cheval galope au PMU…';
        try {
          const r = await source.synchroniser();
          statut.textContent = 'Synchro faite : ' + r.courses + ' course(s), ' + r.participations + ' partants mis à jour.';
          setTimeout(router, 1200);
        } catch (e) {
          statut.textContent = 'Le PMU ne répond pas. Vérifie ta connexion ; tes données restent là.';
          bouton.disabled = false;
          bouton.textContent = 'Réessayer la synchro PMU';
        }
      },
    }, 'Synchroniser avec le PMU');
    return h('div', { class: 'actions', style: 'flex-direction: column' }, bouton, statut,
      h('p', { class: 'pied', style: 'margin-top: 0' }, 'Calculs faits dans ton téléphone. Pour le fun, pas un conseil de pari.'));
  }

  function carteCourse(c) {
    const puces = [];
    if (c.etat_piste) puces.push('Piste : ' + String(c.etat_piste).toLowerCase());
    if (c.temperature_c !== null && c.temperature_c !== undefined) puces.push(Math.round(c.temperature_c) + ' °C');
    if (c.precipitation_24h_mm) puces.push(c.precipitation_24h_mm.toFixed(1).replace('.', ',') + ' mm de pluie');
    if (c.allocation) puces.push(Math.round(c.allocation / 1000) + ' k€');
    const details = [c.discipline, c.distance ? c.distance.toLocaleString('fr-FR') + ' m' : null,
      c.nombre_partants ? c.nombre_partants + ' partants' : null].filter(Boolean).join(' · ');
    return h('div', { class: 'carte' },
      h('div', { class: 'carte-tete' },
        h('span', { class: 'surtitre' }, 'QUINTÉ+ · ' + jour(c.date_course).toUpperCase()),
        heure(c.heure_depart) ? h('span', { class: 'heure' }, heure(c.heure_depart)) : null),
      h('h2', {}, c.hippodrome || c.libelle || 'Quinté+'),
      h('p', { class: 'details' }, details),
      puces.length ? h('div', { class: 'puces' }, puces.map((p) => h('span', { class: 'puce' }, p))) : null);
  }

  /* ---------- Top 5 ---------- */

  async function ecranTop(code) {
    const disponibles = await source.courses();
    if (!disponibles.length) {
      afficher(titre('TOP 5 DU CHEVAL', 'Aucun Quinté+ à venir'), vide('Pas de course à pronostiquer pour l\'instant. Reviens demain !'));
      return;
    }
    const course = disponibles.find((c) => c.code_source === code) || disponibles[0];
    if (source.embarque) {
      afficher(titre('TOP 5 DU CHEVAL', course.hippodrome || ''),
        h('div', { class: 'scene' }, imgCheval('cheval fou', 'Le cheval réfléchit très fort'),
          h('div', { class: 'bulle' }, 'Je calcule… HUUUHUUU !')),
        h('p', { class: 'note', role: 'status' }, 'Le moteur tourne dans ton téléphone, ça prend quelques secondes.'));
    }
    const prono = await source.pronostic(course.code_source);
    const liste = h('div', { class: 'liste' });

    function dessinerListe() {
      const partants = etatUi.filtre ? prono.partants.slice(0, etatUi.filtre) : prono.partants;
      liste.replaceChildren(...partants.map((p) => cartePartant(p, dessinerListe)));
    }

    const segments = h('div', { class: 'segments', role: 'group', 'aria-label': 'Nombre de chevaux affichés' },
      [[5, 'Top 5'], [7, 'Top 7'], [8, 'Top 8'], [0, 'Tous']].map(([n, libelle]) => {
        const b = h('button', { class: 'segment', type: 'button', 'aria-pressed': String(etatUi.filtre === n) }, libelle);
        b.addEventListener('click', () => {
          etatUi.filtre = n;
          segments.querySelectorAll('.segment').forEach((s) => s.setAttribute('aria-pressed', 'false'));
          b.setAttribute('aria-pressed', 'true');
          dessinerListe();
        });
        return b;
      }));

    const sousTitre = [course.hippodrome, jourCourt(course.date_course), heure(course.heure_depart)].filter(Boolean).join(' · ');
    const blocs = [titre('TOP 5 DU CHEVAL', sousTitre + ' · touche un cheval')];
    if (disponibles.length > 1) {
      blocs.push(h('div', { class: 'defile' }, disponibles.map((c) => h('a', {
        class: 'vignette' + (c === course ? ' choisie' : ''), href: '#/top/' + encodeURIComponent(c.code_source),
        'aria-current': c === course ? 'true' : null,
      }, h('b', {}, c.hippodrome || 'Quinté+'), h('span', {}, jourCourt(c.date_course))))));
    }
    blocs.push(segments, liste);

    const quinte = prono.quinte.join(' - ');
    const message = h('p', { class: 'note', role: 'status' });
    blocs.push(h('div', { class: 'actions' },
      h('button', {
        class: 'petit-bouton', type: 'button',
        onclick: async () => {
          const texte = 'HUUHUU CHEVAL · ' + (course.hippodrome || 'Quinté+') + ' · ' + quinte;
          try {
            if (navigator.share) await navigator.share({ text: texte });
            else { await navigator.clipboard.writeText(texte); message.textContent = 'Quinté copié : ' + quinte; }
          } catch (e) { /* partage annulé */ }
        },
      }, 'Partager mon Quinté : ' + quinte)));
    blocs.push(message);
    if (prono.modele_sans_cote) blocs.push(h('p', { class: 'note' }, 'Cotes pas encore connues : le cheval a utilisé son modèle « sans cote ».'));
    blocs.push(h('p', { class: 'note' }, '% = chance de finir dans les 5 premiers'));
    afficher(...blocs);
    dessinerListe();
  }

  function titre(texte, sousTitre) {
    return h('div', { class: 'titre-ecran' }, imgCheval('', ''),
      h('div', {}, h('h1', {}, texte), sousTitre ? h('p', {}, sousTitre) : null));
  }

  function cartePartant(p, redessiner) {
    const ouvert = etatUi.ouvert === p.numero;
    const classes = ['partant'];
    if (p.rang === 1) classes.push('premier');
    if (p.selection && p.selection !== 'Quinté') classes.push('complement');
    const carte = h('button', {
      class: classes.join(' '), type: 'button', 'aria-expanded': String(ouvert),
      onclick: () => { etatUi.ouvert = ouvert ? null : p.numero; redessiner(); },
    },
    h('span', { class: 'ligne-partant' },
      h('span', { class: 'rang' }, p.rang),
      h('span', { class: 'dossard', 'aria-label': 'numéro ' + p.numero }, p.numero),
      h('span', { class: 'nom-barre' },
        h('span', { class: 'nom' }, p.nom || 'Cheval ' + p.numero),
        h('span', { class: 'barre', 'aria-hidden': 'true' }, h('span', { style: 'width:' + Math.round((p.proba_top5 || 0) * 100) + '%' }))),
      h('span', { class: 'chiffres' }, h('b', {}, pct(p.proba_top5)), h('span', {}, 'cote ' + cote(p.cote)))));
    if (ouvert) {
      const evolution = p.evolution_cote === null || p.evolution_cote === undefined ? '–'
        : (p.evolution_cote > 0 ? '+' : '') + Number(p.evolution_cote).toFixed(1).replace('.', ',');
      carte.append(h('span', { class: 'fiche' },
        info('Victoire', pct(p.proba_victoire)),
        info('Confiance', p.confiance || '–'),
        info('Jockey', p.jockey || '–'),
        info('Top 5 récents', pct(p.taux_top5_recent)),
        info('Place moy.', p.classement_moyen_recent ? Number(p.classement_moyen_recent).toFixed(1).replace('.', ',') : '–'),
        info('Cote bouge', evolution)));
    }
    return carte;
  }

  function info(libelle, valeur) {
    return h('div', {}, h('small', {}, libelle), h('strong', {}, valeur));
  }

  /* ---------- Mes paris ---------- */

  async function ecranParis(code) {
    const [archives, bilan] = await Promise.all([source.archives(), source.bilan()]);
    const blocs = [titre('MES PARIS', 'Le cheval vérifie ses pronos tout seul')];
    if (!archives.length) {
      afficher(...blocs, vide('Aucune course terminée avec un prono du cheval pour l\'instant.'));
      return;
    }
    if (bilan.nombre_courses) {
      blocs.push(h('div', { class: 'bilan' }, Object.keys(TAILLES_PARIS).map((pari) =>
        h('div', {}, h('small', {}, LIBELLES_PARIS[pari] + ' gagnés'), h('strong', {}, pct(bilan.paris[pari].taux_gain))))));
      blocs.push(h('p', { class: 'note' }, 'sur ' + bilan.nombre_courses + ' Quinté+ terminés'));
    }
    const course = archives.find((c) => c.code_source === code) || archives[0];
    blocs.push(h('div', { class: 'defile' }, archives.map((c) => {
      const gagne = c.paris && Object.values(c.paris).some((r) => r !== 'Perdu');
      return h('a', {
        class: 'vignette' + (c === course ? ' choisie' : ''), href: '#/paris/' + encodeURIComponent(c.code_source),
        'aria-current': c === course ? 'true' : null,
      }, h('b', {}, c.hippodrome || 'Quinté+'), h('span', {}, jourCourt(c.date_course) + (gagne ? ' · gagné !' : '')));
    })));

    const zone = h('div', {});
    const onglets = h('div', { class: 'paris-onglets', role: 'group', 'aria-label': 'Type de pari' });
    function dessiner() {
      onglets.replaceChildren(...Object.keys(TAILLES_PARIS).map((pari) => h('button', {
        class: 'segment', type: 'button', 'aria-pressed': String(etatUi.pari === pari),
        onclick: () => { etatUi.pari = pari; dessiner(); },
      }, LIBELLES_PARIS[pari])));
      zone.replaceChildren(verdict(course, etatUi.pari));
    }
    blocs.push(onglets, zone);
    afficher(...blocs);
    dessiner();
  }

  function verdict(course, pari) {
    const n = TAILLES_PARIS[pari];
    const arrivee = (course.arrivee || []).slice(0, n);
    const joues = (course.pronostic || []).slice(0, n);
    const resultat = course.paris ? course.paris[pari] : null;
    const gagne = resultat && resultat !== 'Perdu';
    const nom = (num) => (course.noms && course.noms[String(num)]) || 'numéro ' + num;
    return h('div', {},
      h('div', { class: 'carte', style: 'box-shadow: 6px 6px 0 #000; gap: 14px' },
        h('span', { class: 'etiquette' }, 'NOTRE PRONOSTIC'),
        h('div', { class: 'rangee' }, joues.map((num) => h('span', {
          class: 'disque' + (arrivee.includes(num) ? ' trouve' : ''), title: nom(num),
          'aria-label': nom(num) + (arrivee.includes(num) ? ', dans l\'arrivée' : ', raté'),
        }, num))),
        h('span', { class: 'etiquette' }, 'ARRIVÉE OFFICIELLE'),
        h('div', { class: 'rangee' }, arrivee.map((num) => h('span', { class: 'case', title: nom(num), 'aria-label': nom(num) }, num))),
        h('div', { class: 'legende' },
          h('span', {}, h('i', { style: 'background:#c6ff3d' }), 'dans l\'arrivée'),
          h('span', {}, h('i', { style: 'background:#4a3470' }), 'raté')),
        h('p', { class: 'details' }, course.chevaux_trouves > 1
          ? course.chevaux_trouves + ' chevaux du Top 5 trouvés sur 5'
          : course.chevaux_trouves + ' cheval du Top 5 trouvé sur 5')),
      h('div', { class: 'verdict' },
        resultat ? h('div', { class: 'tampon', style: 'background:' + (gagne ? '#c6ff3d' : '#d9cdf0'), role: 'status' },
          h('strong', {}, resultat.toUpperCase()), h('span', {}, PHRASES[resultat] || '')) : h('p', { class: 'details' }, 'Arrivée incomplète'),
        imgCheval('', '')));
  }

  /* ---------- Navigation ---------- */

  let moteurPret = false;

  async function router() {
    const [, page, code] = (location.hash || '#/accueil').split('/');
    const nom = ['accueil', 'top', 'paris'].includes(page) ? page : 'accueil';
    document.querySelectorAll('.onglets a').forEach((a) => {
      if (a.dataset.onglet === nom) a.setAttribute('aria-current', 'page');
      else a.removeAttribute('aria-current');
    });
    try {
      if (source.embarque && !moteurPret) {
        afficher(h('div', { class: 'scene', style: 'margin-top: 12vh' }, imgCheval('cheval fou', 'Le cheval se réveille'),
          h('div', { class: 'bulle' }, 'Je me réveille…')),
        h('p', { class: 'note', id: 'progression', role: 'status' }, 'Démarrage du moteur…'));
        await source.pret;
        moteurPret = true;
      }
      if (nom === 'top') await ecranTop(code ? decodeURIComponent(code) : null);
      else if (nom === 'paris') await ecranParis(code ? decodeURIComponent(code) : null);
      else await ecranAccueil();
      window.scrollTo(0, 0);
    } catch (e) {
      erreur(e);
    }
  }

  function majBandeau() {
    bandeau.hidden = navigator.onLine;
    bandeau.textContent = source.embarque
      ? 'Hors connexion : le cheval calcule quand même, la synchro PMU attendra.'
      : 'Hors connexion : le cheval te montre ses derniers pronos.';
  }

  /* Appli Android : synchro PMU automatique au lancement si la dernière a
   * plus de 6 heures (comme le bouton, mais sans rien bloquer). */
  async function synchroAutomatique() {
    if (!source.embarque || !navigator.onLine) return;
    try {
      const etat = await source.etat();
      const age = etat.derniere_synchro ? Date.now() - new Date(etat.derniere_synchro).getTime() : Infinity;
      if (age < 6 * 3600 * 1000) return;
      bandeau.hidden = false;
      bandeau.textContent = 'Le cheval galope chercher les nouvelles courses au PMU…';
      await source.synchroniser();
      bandeau.textContent = 'Synchro PMU faite !';
      setTimeout(() => { bandeau.hidden = true; }, 2500);
      if (!location.hash.startsWith('#/top/')) router();
    } catch (e) {
      bandeau.textContent = 'Synchro PMU impossible pour l\'instant : tes données restent là.';
      setTimeout(() => { bandeau.hidden = navigator.onLine; }, 4000);
    }
  }

  window.addEventListener('hashchange', () => { etatUi.ouvert = null; router(); });
  window.addEventListener('online', majBandeau);
  window.addEventListener('offline', majBandeau);
  majBandeau();
  router().then(() => { if (source.embarque) source.pret.then(synchroAutomatique); });

  if (!source.embarque && 'serviceWorker' in navigator && (location.protocol === 'https:' || location.hostname === 'localhost')) {
    navigator.serviceWorker.register('sw.js').catch((e) => console.warn('Service worker :', e));
  }
})();
