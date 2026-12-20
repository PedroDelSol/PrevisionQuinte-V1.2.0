"""Enrichit les courses avec les prévisions météorologiques ECMWF IFS."""

from __future__ import annotations

import argparse
import json
import sqlite3
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any

from config import APP_CONFIG, DB_PATH
from database import connexion, initialiser_base


METEO_CONFIG = APP_CONFIG["sources"]["meteo"]
SYNCHRONISATION_CONFIG = APP_CONFIG["synchronisation"]
GEOCODING_URL = str(METEO_CONFIG["url_geocodage"])
NOMINATIM_URL = str(METEO_CONFIG["url_nominatim"])
PREVISIONS_URL = str(METEO_CONFIG["url_previsions"])
PREVISIONS_ARCHIVEES_URL = str(METEO_CONFIG["url_previsions_archivees"])
SOURCE = str(METEO_CONFIG["nom_source"])
VARIABLES = list(METEO_CONFIG["variables_horaires"])
DELAI_REQUETE = int(METEO_CONFIG["delai_requete_secondes"])
TELECHARGEMENTS_PARALLELES = int(
    METEO_CONFIG["telechargements_paralleles"]
)
HEURE_COURSE_PAR_DEFAUT = time.fromisoformat(
    str(METEO_CONFIG["heure_course_par_defaut"])
)


def _json(url: str) -> Any:
    requete = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": str(METEO_CONFIG["user_agent"]),
        },
    )
    with urllib.request.urlopen(requete, timeout=DELAI_REQUETE) as reponse:
        return json.load(reponse)


def _coordonnees(nom_hippodrome: str) -> tuple[float, float]:
    parametres_osm = urllib.parse.urlencode(
        {
            "q": f"Hippodrome {nom_hippodrome}, France",
            "format": "jsonv2",
            "limit": 1,
            "countrycodes": str(METEO_CONFIG["code_pays_alpha2"]).lower(),
        }
    )
    resultats_osm = _json(f"{NOMINATIM_URL}?{parametres_osm}")
    if isinstance(resultats_osm, list) and resultats_osm:
        return float(resultats_osm[0]["lat"]), float(resultats_osm[0]["lon"])

    parametres = urllib.parse.urlencode(
        {
            "name": nom_hippodrome,
            "count": 1,
            "language": "fr",
            "format": "json",
            "countryCode": str(METEO_CONFIG["code_pays_alpha2"]),
        }
    )
    donnees = _json(f"{GEOCODING_URL}?{parametres}")
    resultats = donnees.get("results") or []
    if not resultats:
        raise ValueError(f"Coordonnées introuvables pour {nom_hippodrome}.")
    return float(resultats[0]["latitude"]), float(resultats[0]["longitude"])


def _telecharger_serie(
    latitude: float,
    longitude: float,
    date_debut: date,
    date_fin: date,
    archivee: bool,
) -> dict[str, Any]:
    suffixe = (
        str(METEO_CONFIG["suffixe_prevision_archivee"])
        if archivee
        else ""
    )
    variables = [f"{variable}{suffixe}" for variable in VARIABLES]
    parametres = urllib.parse.urlencode(
        {
            "latitude": latitude,
            "longitude": longitude,
            "start_date": date_debut.isoformat(),
            "end_date": date_fin.isoformat(),
            "hourly": ",".join(variables),
            "models": str(METEO_CONFIG["modele"]),
            "timezone": str(METEO_CONFIG["fuseau_horaire"]),
        }
    )
    url = PREVISIONS_ARCHIVEES_URL if archivee else PREVISIONS_URL
    donnees = _json(f"{url}?{parametres}")
    horaire = donnees.get("hourly") or {}
    if not horaire.get("time"):
        raise RuntimeError("La série météorologique reçue est vide.")
    return {
        "time": [datetime.fromisoformat(valeur) for valeur in horaire["time"]],
        **{
            variable: horaire.get(f"{variable}{suffixe}", [])
            for variable in VARIABLES
        },
    }


def _valeur_proche(
    serie: dict[str, Any],
    variable: str,
    instant: datetime,
) -> float | None:
    valeurs = serie.get(variable) or []
    candidats = [
        (abs((horaire - instant).total_seconds()), index)
        for index, horaire in enumerate(serie["time"])
        if index < len(valeurs) and valeurs[index] is not None
    ]
    if not candidats:
        return None
    _, index = min(candidats)
    return float(valeurs[index])


def _cumul_precipitations(
    serie: dict[str, Any],
    instant: datetime,
    heures: int,
) -> float | None:
    valeurs = serie.get("precipitation") or []
    debut = instant - timedelta(hours=heures)
    retenues = [
        float(valeurs[index])
        for index, horaire in enumerate(serie["time"])
        if debut < horaire <= instant
        and index < len(valeurs)
        and valeurs[index] is not None
    ]
    return round(sum(retenues), 2) if retenues else None


def _instant_course(ligne: sqlite3.Row) -> datetime:
    if ligne["heure_depart"]:
        return datetime.fromisoformat(ligne["heure_depart"]).replace(tzinfo=None)
    return datetime.combine(
        date.fromisoformat(ligne["date_course"]),
        HEURE_COURSE_PAR_DEFAUT,
    )


def synchroniser_meteo(
    db_path: Path | str = DB_PATH,
    jours_historique: int = int(
        SYNCHRONISATION_CONFIG["jours_historique"]
    ),
    jours_futurs: int = int(SYNCHRONISATION_CONFIG["jours_futurs"]),
    force: bool = False,
) -> dict[str, Any]:
    """Synchronise J-1 pour l'historique et la prévision active pour l'avenir."""
    db_path = Path(db_path)
    initialiser_base(db_path)
    aujourd_hui = date.today()
    date_min = aujourd_hui - timedelta(days=jours_historique - 1)
    date_max = aujourd_hui + timedelta(days=jours_futurs)

    with connexion(db_path) as conn:
        lignes = conn.execute(
            """
            SELECT c.id, c.date_course, c.heure_depart, h.id AS hippodrome_id,
                   h.nom AS hippodrome,
                   CASE WHEN EXISTS (
                       SELECT 1 FROM participations p
                       WHERE p.course_id = c.id
                         AND p.classement_final IS NOT NULL
                   ) THEN 1 ELSE 0 END AS terminee,
                   m.latitude, m.longitude
            FROM courses c
            JOIN hippodromes h ON h.id = c.hippodrome_id
            LEFT JOIN meteo_courses m ON m.course_id = c.id
            WHERE c.date_course BETWEEN ? AND ?
              AND (
                  ? = 1
                  OR m.course_id IS NULL
                  OR c.date_course >= ?
              )
            ORDER BY c.date_course, c.id
            """,
            (
                date_min.isoformat(),
                date_max.isoformat(),
                int(force),
                aujourd_hui.isoformat(),
            ),
        ).fetchall()

        coordonnees_connues = {
            int(ligne["hippodrome_id"]): (
                float(ligne["latitude"]),
                float(ligne["longitude"]),
            )
            for ligne in conn.execute(
                """
                SELECT c.hippodrome_id, m.latitude, m.longitude
                FROM meteo_courses m
                JOIN courses c ON c.id = m.course_id
                GROUP BY c.hippodrome_id
                """
            )
        }

    erreurs: list[str] = []
    coordonnees = dict(coordonnees_connues)
    for ligne in lignes:
        hippodrome_id = int(ligne["hippodrome_id"])
        if hippodrome_id in coordonnees:
            continue
        try:
            coordonnees[hippodrome_id] = _coordonnees(ligne["hippodrome"])
        except Exception as erreur:
            erreurs.append(str(erreur))

    groupes: dict[tuple[int, bool], list[sqlite3.Row]] = {}
    for ligne in lignes:
        hippodrome_id = int(ligne["hippodrome_id"])
        if hippodrome_id not in coordonnees:
            continue
        jour = date.fromisoformat(ligne["date_course"])
        archivee = bool(ligne["terminee"]) or jour < aujourd_hui
        groupes.setdefault((hippodrome_id, archivee), []).append(ligne)

    series: dict[tuple[int, bool], dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=TELECHARGEMENTS_PARALLELES) as pool:
        travaux = {}
        for cle, courses in groupes.items():
            hippodrome_id, archivee = cle
            latitude, longitude = coordonnees[hippodrome_id]
            dates = [date.fromisoformat(course["date_course"]) for course in courses]
            futur = pool.submit(
                _telecharger_serie,
                latitude,
                longitude,
                min(dates),
                max(dates),
                archivee,
            )
            travaux[futur] = cle
        for futur in as_completed(travaux):
            cle = travaux[futur]
            try:
                series[cle] = futur.result()
            except Exception as erreur:
                erreurs.append(f"Météo {cle}: {erreur}")

    nombre_courses = 0
    with connexion(db_path) as conn:
        for cle, courses in groupes.items():
            serie = series.get(cle)
            if not serie:
                continue
            hippodrome_id, archivee = cle
            latitude, longitude = coordonnees[hippodrome_id]
            for course in courses:
                instant = _instant_course(course)
                conn.execute(
                    """
                    INSERT INTO meteo_courses(
                        course_id, latitude, longitude, source, type_prevision,
                        temperature_c, humidite_pct, precipitation_6h_mm,
                        precipitation_24h_mm, vent_kmh, date_collecte
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                    ON CONFLICT(course_id) DO UPDATE SET
                        latitude = excluded.latitude,
                        longitude = excluded.longitude,
                        source = excluded.source,
                        type_prevision = excluded.type_prevision,
                        temperature_c = excluded.temperature_c,
                        humidite_pct = excluded.humidite_pct,
                        precipitation_6h_mm = excluded.precipitation_6h_mm,
                        precipitation_24h_mm = excluded.precipitation_24h_mm,
                        vent_kmh = excluded.vent_kmh,
                        date_collecte = CURRENT_TIMESTAMP
                    """,
                    (
                        int(course["id"]),
                        latitude,
                        longitude,
                        SOURCE,
                        (
                            str(METEO_CONFIG["libelle_prevision_historique"])
                            if archivee
                            else str(METEO_CONFIG["libelle_prevision_active"])
                        ),
                        _valeur_proche(serie, "temperature_2m", instant),
                        _valeur_proche(serie, "relative_humidity_2m", instant),
                        _cumul_precipitations(serie, instant, 6),
                        _cumul_precipitations(serie, instant, 24),
                        _valeur_proche(serie, "wind_speed_10m", instant),
                    ),
                )
                nombre_courses += 1

    return {
        "courses": nombre_courses,
        "erreurs": erreurs,
        "jours_historique": jours_historique,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Synchronise les données météorologiques ECMWF des courses."
    )
    parser.add_argument("--base", type=Path, default=DB_PATH)
    parser.add_argument(
        "--jours",
        type=int,
        default=int(SYNCHRONISATION_CONFIG["jours_historique"]),
    )
    parser.add_argument(
        "--jours-futurs",
        type=int,
        default=int(SYNCHRONISATION_CONFIG["jours_futurs"]),
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    resultat = synchroniser_meteo(
        args.base,
        jours_historique=args.jours,
        jours_futurs=args.jours_futurs,
        force=args.force,
    )
    print(
        f"Météo ECMWF synchronisée : {resultat['courses']} courses, "
        f"{len(resultat['erreurs'])} avertissements."
    )
    for erreur in resultat["erreurs"]:
        print(f"- {erreur}")


if __name__ == "__main__":
    main()
