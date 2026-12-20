"""Point d'entrée Python de l'appli Android (moteur embarqué dans Pyodide).

Le JavaScript de l'appli appelle ces fonctions ; chacune renvoie du JSON.
Elles réutilisent le code du projet : ``mobile.exporter`` pour mettre en
forme les pronostics et ``src.import_pmu`` pour la synchronisation PMU.

Deux adaptations au téléphone :

- Python n'y a ni réseau ni fils d'exécution. La synchronisation fait donc
  télécharger les adresses PMU par l'appli (``recuperer_json``, côté
  JavaScript), puis rejoue le code d'import habituel sur ces réponses ;
- les variables de toutes les courses sont recalculées une seule fois, puis
  gardées en mémoire jusqu'à la prochaine synchronisation.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Awaitable, Callable, Iterable
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import src.import_pmu as import_pmu
import src.prediction as prediction
from config import DB_PATH
from database import connexion, initialiser_base
from mobile import exporter
from mobile.moteur_embarque import brancher

# Sur le téléphone, seuls les Quinté+ sont importés : importer toutes les
# courses de France ferait grossir la base et ralentirait chaque calcul.
PERIMETRE_TELEPHONE = "quinte"
MAX_PASSAGES_SYNCHRO = 4

_cache_variables: dict[str, Any] = {}
_construire_features_original = prediction.construire_features
_modele_charge: dict[str, Any] = {}


def _construire_features_en_cache(db_path: Path | str = DB_PATH, *args: Any, **kwargs: Any):
    cle = str(db_path)
    if args or kwargs or cle not in _cache_variables:
        donnees = _construire_features_original(db_path, *args, **kwargs)
        if args or kwargs:
            return donnees
        _cache_variables[cle] = donnees
    return _cache_variables[cle].copy()


def oublier_variables() -> None:
    """À appeler quand la base change (synchronisation)."""
    _cache_variables.clear()


def _json(valeur: Any) -> str:
    return json.dumps(exporter._nettoyer(valeur), ensure_ascii=False)


def demarrer(dossier_modeles: str) -> str:
    """Prépare la base et branche le modèle exporté."""
    initialiser_base(DB_PATH)
    brancher(dossier_modeles)
    paquet = prediction.joblib.load(None)
    _modele_charge["version"] = paquet.get("date_entrainement_utc")
    prediction.construire_features = _construire_features_en_cache
    import_pmu.PERIMETRE_IMPORT = PERIMETRE_TELEPHONE
    return etat()


def etat() -> str:
    with connexion(DB_PATH) as conn:
        ligne = conn.execute(
            """
            SELECT COUNT(*) AS courses,
                   MAX(CASE WHEN EXISTS (
                       SELECT 1 FROM participations p
                       WHERE p.course_id = c.id AND p.classement_final IS NOT NULL
                   ) THEN c.date_course END) AS derniere_arrivee
            FROM courses c WHERE c.est_quinte = 1
            """
        ).fetchone()
        synchro = conn.execute(
            "SELECT valeur FROM parametres_mobile WHERE cle = 'derniere_synchro_mobile'"
        ).fetchone() if _table_existe(conn, "parametres_mobile") else None
    return _json(
        {
            "courses": ligne["courses"],
            "derniere_arrivee": ligne["derniere_arrivee"],
            "derniere_synchro": synchro["valeur"] if synchro else None,
            "version_modele": _modele_charge.get("version"),
            "genere_le": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
    )


def _table_existe(conn: sqlite3.Connection, nom: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (nom,)
    ).fetchone() is not None


def courses() -> str:
    return _json(exporter.courses_a_venir(DB_PATH, a_partir_du=date.today()))


def pronostic(code_course: str) -> str:
    return _json(exporter.pronostic(code_course, DB_PATH))


def archives() -> str:
    return _json(exporter.exporter_archives(DB_PATH))


def bilan() -> str:
    from src.archives import bilan_paris_archives
    from src.paris import LIBELLES_PARIS

    return _json({**bilan_paris_archives(DB_PATH), "libelles": LIBELLES_PARIS})


class _ExecuteurEnSerie:
    """Remplace ThreadPoolExecutor : Pyodide n'a pas de fils d'exécution."""

    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def __enter__(self) -> "_ExecuteurEnSerie":
        return self

    def __exit__(self, *_exc: Any) -> None:
        return None

    def map(self, fonction: Callable[[Any], Any], elements: Iterable[Any]):
        return [fonction(element) for element in elements]


async def telecharger_avec(
    recuperer_json: Callable[[str], Awaitable[str | None]],
    date_fin: date,
    jours: int,
    jours_futurs: int,
) -> list[dict[str, Any]]:
    """Rejoue ``telecharger_quintes`` avec des réponses téléchargées par l'appli.

    Premier passage : le code d'import demande des adresses, on les note.
    L'appli les télécharge toutes (en parallèle), puis on rejoue le même
    code, qui lit les réponses déjà reçues. Le programme d'un jour donnant
    les adresses des partants, il faut deux ou trois passages.
    """
    reponses: dict[str, Any] = {}
    manquantes: set[str] = set()

    def _json_depuis_reponses(url: str) -> dict[str, Any] | None:
        if url in reponses:
            return reponses[url]
        manquantes.add(url)
        return None

    json_original = import_pmu._json
    executeur_original = import_pmu.ThreadPoolExecutor
    import_pmu._json = _json_depuis_reponses
    import_pmu.ThreadPoolExecutor = _ExecuteurEnSerie
    # Les passages intermédiaires « échouent » exprès (réponse pas encore
    # téléchargée) : on ne journalise pas ces faux avertissements.
    journal_actif = import_pmu.JOURNAL.disabled
    import_pmu.JOURNAL.disabled = True
    try:
        for _ in range(MAX_PASSAGES_SYNCHRO):
            manquantes.clear()
            courses_telechargees = import_pmu.telecharger_quintes(
                date_fin=date_fin, jours=jours, jours_futurs=jours_futurs
            )
            if not manquantes:
                return courses_telechargees
            urls = sorted(manquantes)
            textes = await _tout_recuperer(recuperer_json, urls)
            for url, texte in zip(urls, textes):
                reponses[url] = _lire_json(texte)
        return courses_telechargees
    finally:
        import_pmu._json = json_original
        import_pmu.ThreadPoolExecutor = executeur_original
        import_pmu.JOURNAL.disabled = journal_actif


async def _tout_recuperer(
    recuperer_json: Callable[[str], Awaitable[str | None]],
    urls: list[str],
) -> list[str | None]:
    import asyncio

    return list(await asyncio.gather(*(recuperer_json(url) for url in urls)))


def _lire_json(texte: Any) -> Any:
    if texte is None:
        return None
    texte = str(texte)
    if not texte.strip():
        return None
    try:
        return json.loads(texte)
    except json.JSONDecodeError:
        return None


async def synchroniser(recuperer_json: Callable[[str], Awaitable[str | None]]) -> str:
    """Met la base du téléphone à jour depuis PMU (résultats et programme)."""
    synchronisation = import_pmu.SYNCHRONISATION_CONFIG
    jours = import_pmu.jours_a_rattraper(DB_PATH)
    courses_telechargees = await telecharger_avec(
        recuperer_json,
        date_fin=date.today(),
        jours=jours,
        jours_futurs=int(synchronisation["jours_futurs"]),
    )
    compteurs = import_pmu.importer_quintes(courses_telechargees, db_path=DB_PATH)
    oublier_variables()
    return _json({"jours": jours, **compteurs})


def noter_synchro() -> None:
    """Retient l'heure de la dernière synchro réussie (appelé par l'appli)."""
    with connexion(DB_PATH) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS parametres_mobile "
            "(cle TEXT PRIMARY KEY, valeur TEXT)"
        )
        conn.execute(
            "INSERT INTO parametres_mobile (cle, valeur) VALUES (?, ?) "
            "ON CONFLICT(cle) DO UPDATE SET valeur = excluded.valeur",
            (
                "derniere_synchro_mobile",
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
            ),
        )


__all__ = [
    "archives",
    "bilan",
    "courses",
    "demarrer",
    "etat",
    "noter_synchro",
    "oublier_variables",
    "pronostic",
    "synchroniser",
]
