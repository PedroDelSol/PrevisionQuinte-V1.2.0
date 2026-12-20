"""Calcule et enregistre un pronostic Quinté pour une course."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from config import DB_PATH, MODEL_CONFIG, MODEL_PATH
from database import connexion
from src.features import construire_features
from src.scoring import appliquer_score_secondaire


def lister_courses_a_predire(
    db_path: Path | str = DB_PATH,
    a_partir_du: date | str | None = None,
) -> pd.DataFrame:
    """Liste uniquement les courses sans résultat qui ne sont pas passées."""
    date_minimale = (
        a_partir_du.isoformat()
        if isinstance(a_partir_du, date)
        else str(a_partir_du or date.today().isoformat())
    )
    requete = """
        SELECT c.code_source, c.date_course, c.heure_depart, c.libelle,
               h.nom AS hippodrome, c.discipline, c.distance,
               c.type_depart, c.allocation, c.etat_piste, c.corde,
               c.type_piste, c.categorie, c.nombre_partants,
               m.temperature_c,
               m.humidite_pct, m.precipitation_6h_mm,
               m.precipitation_24h_mm, m.vent_kmh, m.type_prevision
        FROM courses c
        JOIN hippodromes h ON h.id = c.hippodrome_id
        LEFT JOIN meteo_courses m ON m.course_id = c.id
        WHERE c.date_course >= ?
          AND NOT EXISTS (
            SELECT 1 FROM participations p
            WHERE p.course_id = c.id AND p.classement_final IS NOT NULL
        )
        ORDER BY c.date_course, c.code_source
    """
    with connexion(db_path) as conn:
        return pd.read_sql_query(requete, conn, params=(date_minimale,))


def predire_course(
    code_course: str | None = None,
    db_path: Path | str = DB_PATH,
    model_path: Path | str = MODEL_PATH,
    enregistrer: bool = True,
    reconstituee: bool = False,
    coefficients_score: Mapping[str, float] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Retourne le classement probabiliste, le Quinté et trois compléments."""
    paquet = joblib.load(Path(model_path))
    donnees = construire_features(db_path)
    if code_course is None:
        courses = lister_courses_a_predire(db_path)
        if courses.empty:
            raise ValueError("Aucune course sans résultat n'est disponible.")
        code_course = str(courses.iloc[0]["code_source"])

    partants = donnees.loc[donnees["code_source"].eq(code_course)].copy()
    if partants.empty:
        raise ValueError(f"Course inconnue : {code_course}")
    colonnes = paquet["feature_columns"]
    modele_top5 = paquet.get("modele_top5", paquet["modele"])
    modele_victoire = paquet.get("modele_victoire")
    partants["probabilite_top5"] = modele_top5.predict_proba(
        partants[colonnes]
    )[:, 1]
    partants["probabilite_victoire"] = (
        modele_victoire.predict_proba(partants[colonnes])[:, 1]
        if modele_victoire is not None
        else pd.NA
    )
    modele_classement = paquet.get("modele_classement")
    score_ranker_brut = (
        modele_classement.predict(partants[colonnes])
        if modele_classement is not None
        else partants["probabilite_top5"].to_numpy()
    )
    coefficients_demandes = (
        coefficients_score
        if coefficients_score is not None
        else paquet.get("coefficients_optimises")
    )
    composantes, coefficients_utilises = appliquer_score_secondaire(
        partants,
        score_ranker_brut,
        coefficients_demandes,
    )
    for colonne in composantes:
        partants[colonne] = composantes[colonne]
    partants = partants.sort_values(
        ["score_final", "score_catboost", "probabilite_top5", "cote_avant_course"],
        ascending=[False, False, False, True],
        kind="stable",
    ).reset_index(drop=True)
    partants["rang_predit"] = partants.index + 1
    score_confiance = (
        partants["probabilite_top5"]
        * partants["taux_donnees_disponibles"].fillna(0)
    )
    libelles_confiance = list(
        MODEL_CONFIG["selection"]["libelles_confiance"]
    )
    nombre_niveaux = min(len(libelles_confiance), len(partants))
    if nombre_niveaux > 1:
        partants["niveau_confiance"] = pd.qcut(
            score_confiance.rank(method="first", ascending=False),
            q=nombre_niveaux,
            labels=libelles_confiance[:nombre_niveaux],
        ).astype(str)
    else:
        partants["niveau_confiance"] = libelles_confiance[0]

    nombre_quinte = int(MODEL_CONFIG["selection"]["nombre_quinte"])
    nombre_complements = int(
        MODEL_CONFIG["selection"]["nombre_complements"]
    )
    partants["selection"] = "Complément"
    partants.loc[partants.index < nombre_quinte, "selection"] = "Quinté"
    partants.loc[
        partants.index >= nombre_quinte + nombre_complements,
        "selection",
    ] = "Non retenu"

    if enregistrer:
        with connexion(db_path) as conn:
            course_id = int(partants.iloc[0]["course_id"])
            version = paquet.get("date_entrainement_utc")
            nouvelles_predictions = [
                (
                    course_id,
                    int(ligne.cheval_id),
                    float(ligne.probabilite_top5),
                    (
                        float(ligne.probabilite_victoire)
                        if pd.notna(ligne.probabilite_victoire)
                        else None
                    ),
                    float(ligne.score_catboost),
                    float(ligne.score_final),
                    int(ligne.rang_predit),
                    str(ligne.niveau_confiance),
                    version,
                    int(reconstituee),
                    json.dumps(
                        coefficients_utilises,
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                )
                for ligne in partants.itertuples()
            ]
            existantes = conn.execute(
                """
                SELECT course_id, cheval_id, probabilite_top5,
                       probabilite_victoire, score_classement, score_final,
                       rang_predit, niveau_confiance, version_modele,
                       est_reconstituee, coefficients_json
                FROM predictions
                WHERE course_id = ?
                ORDER BY rang_predit
                """,
                (course_id,),
            ).fetchall()

            def _identiques() -> bool:
                if len(existantes) != len(nouvelles_predictions):
                    return False
                for ancienne, nouvelle in zip(existantes, nouvelles_predictions):
                    if (
                        int(ancienne[0]) != nouvelle[0]
                        or int(ancienne[1]) != nouvelle[1]
                        or abs(float(ancienne[2]) - nouvelle[2]) > 1e-12
                        or abs(float(ancienne[4] or 0) - nouvelle[4]) > 1e-12
                        or abs(float(ancienne[5] or 0) - nouvelle[5]) > 1e-12
                        or ancienne[6] != nouvelle[6]
                        or ancienne[7] != nouvelle[7]
                        or ancienne[8] != nouvelle[8]
                        or int(ancienne[9] or 0) != nouvelle[9]
                        or ancienne[10] != nouvelle[10]
                    ):
                        return False
                    ancienne_victoire = ancienne[3]
                    nouvelle_victoire = nouvelle[3]
                    if (ancienne_victoire is None) != (nouvelle_victoire is None):
                        return False
                    if (
                        ancienne_victoire is not None
                        and abs(float(ancienne_victoire) - float(nouvelle_victoire))
                        > 1e-12
                    ):
                        return False
                return True

            if not _identiques():
                conn.execute(
                    "DELETE FROM predictions WHERE course_id = ?",
                    (course_id,),
                )
                conn.executemany(
                    """
                    INSERT INTO predictions(
                        course_id, cheval_id, probabilite_top5,
                        probabilite_victoire, score_classement, score_final,
                        rang_predit, niveau_confiance, version_modele,
                        est_reconstituee, coefficients_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    nouvelles_predictions,
                )

    resume = {
        "code_course": code_course,
        "quinte": partants.head(nombre_quinte)["numero"].astype(int).tolist(),
        "complements": partants.iloc[
            nombre_quinte : nombre_quinte + nombre_complements
        ]["numero"].astype(int).tolist(),
        "moteur": paquet.get("moteur", "Inconnu"),
        "moteur_classement": paquet.get("moteur_classement", "Classement Top 5"),
        "version_modele": paquet.get("date_entrainement_utc"),
        "est_reconstituee": reconstituee,
        "coefficients": coefficients_utilises,
    }
    colonnes_sortie = [
        "rang_predit",
        "numero",
        "nom_cheval",
        "nom_jockey",
        "cote_avant_course",
        "probabilite_top5",
        "probabilite_victoire",
        "score_catboost",
        "score_final",
        "score_forme",
        "score_jockey",
        "score_entraineur",
        "score_distance",
        "score_hippodrome",
        "score_terrain",
        "score_poids",
        "score_regularite",
        "score_marche",
        "niveau_confiance",
        "forme_musique_moyenne",
        "forme_musique_top5",
        "taux_place_carriere",
        "taux_top5_cheval_hippodrome_avant",
        "taux_top5_cheval_distance_avant",
        "forme_musique_disqualification",
        "evolution_cote",
        "classement_moyen_recent",
        "taux_top5_recent",
        "selection",
    ]
    return partants[colonnes_sortie], resume


def main() -> None:
    parser = argparse.ArgumentParser(description="Produit un pronostic Quinté.")
    parser.add_argument("--course", help="Code source de la course ; la prochaine sinon.")
    parser.add_argument("--base", type=Path, default=DB_PATH)
    parser.add_argument("--modele", type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    classement, resume = predire_course(args.course, args.base, args.modele)
    print(f"Quinté : {' - '.join(map(str, resume['quinte']))}")
    print(f"Compléments : {' - '.join(map(str, resume['complements']))}")
    print(classement.to_string(index=False))


if __name__ == "__main__":
    main()
