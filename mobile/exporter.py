"""Construit l'appli mobile HUUHUU CHEVAL : fichiers statiques + données JSON.

L'appli mobile est une appli web installable (PWA). Elle ne calcule rien
elle-même : elle lit des fichiers JSON produits ici à partir de la base
SQLite et du modèle, avec les mêmes fonctions que l'interface Streamlit.

Le dossier produit peut être servi par n'importe quel hébergeur statique
(ou par ``lancer_mobile.py`` sur le réseau local).

Usage :

    python -m mobile.exporter --sortie site
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from config import DB_PATH, MODEL_PATH
from src.archives import (
    bilan_paris_archives,
    charger_archive,
    lister_courses_archivees,
)
from src.paris import LIBELLES_PARIS
from src.prediction import lister_courses_a_predire, predire_course

DOSSIER_STATIQUE = Path(__file__).resolve().parent / "static"
NOMBRE_ARCHIVES = 30

COLONNES_PARTANTS = {
    "rang_predit": "rang",
    "numero": "numero",
    "nom_cheval": "nom",
    "nom_jockey": "jockey",
    "cote_avant_course": "cote",
    "probabilite_top5": "proba_top5",
    "probabilite_victoire": "proba_victoire",
    "niveau_confiance": "confiance",
    "selection": "selection",
    "classement_moyen_recent": "classement_moyen_recent",
    "taux_top5_recent": "taux_top5_recent",
    "evolution_cote": "evolution_cote",
}

COLONNES_COURSE = (
    "code_source",
    "date_course",
    "heure_depart",
    "libelle",
    "hippodrome",
    "discipline",
    "distance",
    "type_depart",
    "allocation",
    "etat_piste",
    "nombre_partants",
    "temperature_c",
    "precipitation_24h_mm",
    "vent_kmh",
)


def nom_fichier(code_course: str) -> str:
    """Nom de fichier sûr pour une course (le code PMU contient des tirets)."""
    return re.sub(r"[^A-Za-z0-9_-]", "_", str(code_course)) + ".json"


def _valeur_json(valeur: Any) -> Any:
    """Convertit les types pandas/numpy en valeurs JSON simples."""
    if valeur is None or valeur is pd.NA or valeur is pd.NaT:
        return None
    if isinstance(valeur, (pd.Timestamp, datetime, date)):
        return valeur.isoformat()
    if hasattr(valeur, "item"):
        valeur = valeur.item()
    if isinstance(valeur, float) and (math.isnan(valeur) or math.isinf(valeur)):
        return None
    return valeur


def _nettoyer(objet: Any) -> Any:
    if isinstance(objet, dict):
        return {str(cle): _nettoyer(val) for cle, val in objet.items()}
    if isinstance(objet, (list, tuple)):
        return [_nettoyer(val) for val in objet]
    return _valeur_json(objet)


def _ecrire(chemin: Path, contenu: Any) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_text(
        json.dumps(_nettoyer(contenu), ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )


def _partants(classement: pd.DataFrame) -> list[dict[str, Any]]:
    colonnes = [col for col in COLONNES_PARTANTS if col in classement.columns]
    return [
        {COLONNES_PARTANTS[col]: ligne[col] for col in colonnes}
        for ligne in classement[colonnes].to_dict("records")
    ]


def courses_a_venir(
    db_path: Path | str = DB_PATH,
    a_partir_du: date | str | None = None,
) -> list[dict[str, Any]]:
    """Quinté+ à venir (sans résultat), sans calculer leur pronostic."""
    courses = lister_courses_a_predire(db_path, a_partir_du=a_partir_du)
    return [
        {col: course.get(col) for col in COLONNES_COURSE}
        for course in courses.to_dict("records")
    ]


def pronostic(
    code_course: str,
    db_path: Path | str = DB_PATH,
    model_path: Path | str = MODEL_PATH,
    infos: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Calcule (et archive) le pronostic d'une course, prêt pour l'appli."""
    classement, resume = predire_course(
        code_course=code_course,
        db_path=db_path,
        model_path=model_path,
        enregistrer=True,
    )
    if infos is None:
        infos = next(
            (c for c in courses_a_venir(db_path, a_partir_du="1900-01-01")
             if c["code_source"] == code_course),
            {"code_source": code_course},
        )
    return {
        "course": infos,
        "quinte": resume["quinte"],
        "complements": resume["complements"],
        "modele_sans_cote": resume.get("modele_sans_cote", False),
        "partants": _partants(classement),
    }


def exporter_predictions(
    dossier_donnees: Path,
    db_path: Path | str = DB_PATH,
    model_path: Path | str = MODEL_PATH,
    a_partir_du: date | str | None = None,
) -> list[dict[str, Any]]:
    """Écrit un fichier par course à venir et renvoie la liste des courses."""
    resultat = []
    for infos in courses_a_venir(db_path, a_partir_du):
        code = str(infos["code_source"])
        try:
            contenu = pronostic(code, db_path, model_path, infos=dict(infos))
        except (ValueError, KeyError) as erreur:
            infos["erreur"] = str(erreur)
            resultat.append(infos)
            continue
        fichier = nom_fichier(code)
        _ecrire(dossier_donnees / "pronostics" / fichier, contenu)
        infos["fichier"] = f"pronostics/{fichier}"
        infos["quinte"] = contenu["quinte"]
        resultat.append(infos)
    return resultat


def exporter_archives(
    db_path: Path | str = DB_PATH,
    nombre: int = NOMBRE_ARCHIVES,
) -> list[dict[str, Any]]:
    """Renvoie les dernières courses terminées avec le contrôle des paris."""
    archives = lister_courses_archivees(db_path)
    if archives.empty:
        return []
    terminees = archives.loc[archives["course_terminee"].eq(1)].head(nombre)
    resultat = []
    for code in terminees["code_source"]:
        classement, resume = charger_archive(str(code), db_path)
        noms = dict(
            zip(classement["numero"].astype(int), classement["nom_cheval"])
        )
        resultat.append(
            {
                "code_source": resume["code_course"],
                "date_course": resume["date_course"],
                "heure_depart": resume["heure_depart"],
                "libelle": resume["libelle"],
                "hippodrome": resume["hippodrome"],
                "discipline": resume["discipline"],
                "distance": resume["distance"],
                "pronostic": classement["numero"].astype(int).head(8).tolist(),
                "arrivee": resume["arrivee"],
                "noms": {str(num): nom for num, nom in noms.items()},
                "chevaux_trouves": resume["chevaux_trouves"],
                "paris": resume["paris"],
                "est_reconstituee": resume["est_reconstituee"],
            }
        )
    return resultat


def exporter(
    sortie: Path | str,
    db_path: Path | str = DB_PATH,
    model_path: Path | str = MODEL_PATH,
    a_partir_du: date | str | None = None,
) -> dict[str, Any]:
    """Copie l'appli et écrit toutes ses données dans ``sortie``."""
    sortie = Path(sortie)
    if sortie.exists():
        shutil.rmtree(sortie)
    shutil.copytree(DOSSIER_STATIQUE, sortie)
    donnees = sortie / "donnees"

    courses = exporter_predictions(donnees, db_path, model_path, a_partir_du)
    archives = exporter_archives(db_path)
    bilan = bilan_paris_archives(db_path)

    _ecrire(donnees / "courses.json", courses)
    _ecrire(donnees / "archives.json", archives)
    _ecrire(
        donnees / "bilan.json",
        {**bilan, "libelles": LIBELLES_PARIS},
    )
    etat = {
        "genere_le": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "courses_a_venir": len(courses),
        "archives": len(archives),
        "modele_present": Path(model_path).exists(),
    }
    _ecrire(donnees / "etat.json", etat)
    return etat


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sortie", default="site", help="dossier à produire")
    parser.add_argument(
        "--a-partir-du",
        default=None,
        help="première date des courses à venir (AAAA-MM-JJ, défaut : aujourd'hui)",
    )
    arguments = parser.parse_args()
    etat = exporter(arguments.sortie, a_partir_du=arguments.a_partir_du)
    print(
        f"Appli mobile prête dans {arguments.sortie}/ : "
        f"{etat['courses_a_venir']} course(s) à venir, "
        f"{etat['archives']} course(s) terminée(s)."
    )


if __name__ == "__main__":
    main()
