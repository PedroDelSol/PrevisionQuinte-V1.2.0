"""Mesure l'apport de chaque groupe de variables face aux cotes.

Pour chaque groupe de ``NOUVELLES_FEATURES``, le ranker est évalué en
validation glissante (voir ``validation_glissante``) avec les variables de
base, puis avec les variables de base + ce groupe, et enfin avec toutes les
variables. On compare le nombre moyen de vrais Top 5 retrouvés dans la
sélection de 5, sur exactement les mêmes courses, et au classement par la
cote seule.

L'écart type de la différence par course est donné pour juger si un écart
est réel ou dû au hasard : en dessous de deux écarts types, il ne faut pas
en tirer de conclusion.

Usage :
    python -m src.evaluation_variables
"""

from __future__ import annotations

import argparse
import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np

from config import DB_PATH, JOURS_HISTORIQUE_MODELE, MODEL_CONFIG
from database import initialiser_base
import src.entrainement as entrainement
from src.entrainement import COLONNES_MARCHE, validation_glissante
from src.features import (
    CATEGORICAL_COLUMNS,
    FEATURE_COLUMNS,
    NOUVELLES_FEATURES,
    construire_features,
)


def _colonnes_utilisables(donnees: Any, candidates: list[str]) -> list[str]:
    couverture_minimale = float(
        MODEL_CONFIG["selection_features"]["couverture_minimale"]
    )
    retenues = []
    for colonne in candidates:
        serie = donnees[colonne]
        couverture = (
            1.0 if colonne in CATEGORICAL_COLUMNS else float(serie.notna().mean())
        )
        if couverture >= couverture_minimale and serie.nunique(dropna=True) > 1:
            retenues.append(colonne)
    return retenues


def _ecart(
    details: dict[str, float],
    reference: dict[str, float],
) -> tuple[float, float]:
    communes = sorted(set(details) & set(reference))
    differences = np.array(
        [details[course] - reference[course] for course in communes], dtype=float
    )
    if len(differences) < 2:
        return 0.0, float("nan")
    return (
        float(differences.mean()),
        float(differences.std(ddof=1) / np.sqrt(len(differences))),
    )


def _validation_moyenne(
    donnees: Any,
    colonnes: list[str],
    nombre_plis: int,
    graines: tuple[int, ...],
) -> dict[str, Any]:
    """Validation glissante répétée avec plusieurs graines, puis moyennée.

    CatBoost varie d'une graine à l'autre de ±0,05 cheval environ sur 80
    courses : sans cette moyenne, on prendrait du bruit pour un progrès.
    """
    graine_initiale = entrainement.RANDOM_STATE
    par_graine = []
    try:
        for graine in graines:
            entrainement.RANDOM_STATE = graine
            par_graine.append(validation_glissante(donnees, colonnes, nombre_plis))
    finally:
        entrainement.RANDOM_STATE = graine_initiale
    details = {}
    for methode in ("Modèle", "Marché seul"):
        courses = par_graine[0]["details_top5"][methode]
        details[methode] = {
            course: float(
                np.mean([v["details_top5"][methode][course] for v in par_graine])
            )
            for course in courses
        }
    synthese = {
        methode: {
            "nombre_courses": par_graine[0]["synthese"][methode]["nombre_courses"],
            "horizons": {
                horizon: float(
                    np.mean(
                        [v["synthese"][methode]["horizons"][horizon] for v in par_graine]
                    )
                )
                for horizon in ("5", "7", "8")
            },
        }
        for methode in ("Modèle", "Marché seul")
    }
    return {"details_top5": details, "synthese": synthese}


def evaluer_variables(
    db_path: Path | str = DB_PATH,
    nombre_plis: int = 4,
    graines: tuple[int, ...] = (1, 7, 123),
) -> dict[str, Any]:
    """Compare les jeux de variables en validation glissante."""
    initialiser_base(db_path)
    donnees = construire_features(db_path)
    donnees = donnees.loc[donnees["course_terminee"].eq(1)].copy()
    debut = donnees["date_course"].max() - timedelta(days=JOURS_HISTORIQUE_MODELE - 1)
    donnees = donnees.loc[donnees["date_course"].ge(debut)].sort_values(
        ["date_course", "course_id", "numero"], kind="stable"
    )
    desactivees = set(MODEL_CONFIG.get("features_desactivees", []))
    nouvelles = {c for groupe in NOUVELLES_FEATURES.values() for c in groupe}
    toutes = [c for c in FEATURE_COLUMNS if c not in desactivees]
    base = [c for c in toutes if c not in nouvelles]

    jeux: dict[str, list[str]] = {"Base (V1.2)": base}
    for nom, groupe in NOUVELLES_FEATURES.items():
        jeux[f"Base + {nom}"] = base + groupe
    jeux["Toutes les variables"] = toutes

    resultats: dict[str, Any] = {}
    for avec_cote in (True, False):
        cle = "avec_cote" if avec_cote else "sans_cote"
        resultats[cle] = {}
        reference_base: dict[str, float] | None = None
        for nom, colonnes in jeux.items():
            if not avec_cote:
                colonnes = [c for c in colonnes if c not in COLONNES_MARCHE]
            colonnes = _colonnes_utilisables(donnees, colonnes)
            validation = _validation_moyenne(donnees, colonnes, nombre_plis, graines)
            details = validation["details_top5"]["Modèle"]
            marche = validation["details_top5"]["Marché seul"]
            if reference_base is None:
                reference_base = details
            ecart_base, erreur_base = _ecart(details, reference_base)
            ecart_marche, erreur_marche = _ecart(details, marche)
            synthese = validation["synthese"]
            resultats[cle][nom] = {
                "nombre_variables": len(colonnes),
                "nombre_courses": synthese["Modèle"]["nombre_courses"],
                "top5": synthese["Modèle"]["horizons"]["5"],
                "top8": synthese["Modèle"]["horizons"]["8"],
                "marche_top5": synthese["Marché seul"]["horizons"]["5"],
                "ecart_vs_base": ecart_base,
                "erreur_vs_base": erreur_base,
                "ecart_vs_marche": ecart_marche,
                "erreur_vs_marche": erreur_marche,
            }
    return resultats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", type=Path, default=DB_PATH)
    parser.add_argument("--plis", type=int, default=4)
    parser.add_argument(
        "--graines",
        type=int,
        nargs="+",
        default=[1, 7, 123],
        help="Graines CatBoost dont on moyenne les résultats.",
    )
    parser.add_argument("--json", type=Path, help="Enregistre le détail en JSON.")
    args = parser.parse_args()
    resultats = evaluer_variables(args.base, args.plis, tuple(args.graines))
    for cle, titre in (("avec_cote", "Avec cotes"), ("sans_cote", "Sans cotes")):
        print(f"\n== {titre} ==")
        print(
            f"{'Jeu de variables':42} {'var.':>4} {'Top5':>5} {'Top8':>5} "
            f"{'vs base':>14} {'vs marché':>14}"
        )
        for nom, r in resultats[cle].items():
            print(
                f"{nom:42} {r['nombre_variables']:>4} {r['top5']:>5.2f} "
                f"{r['top8']:>5.2f} "
                f"{r['ecart_vs_base']:>+6.2f} ±{r['erreur_vs_base']:<5.2f} "
                f"{r['ecart_vs_marche']:>+6.2f} ±{r['erreur_vs_marche']:<5.2f}"
            )
        premier = next(iter(resultats[cle].values()))
        print(
            f"Marché seul : {premier['marche_top5']:.2f} / 5 sur "
            f"{premier['nombre_courses']} courses."
        )
    if args.json:
        args.json.write_text(
            json.dumps(resultats, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
