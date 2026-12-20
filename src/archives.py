"""Lecture et reconstitution des archives de pronostics."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from config import DB_PATH, MODEL_CONFIG
from database import connexion
from src.paris import evaluer_paris, resumer_paris


def lister_courses_archivees(
    db_path: Path | str = DB_PATH,
) -> pd.DataFrame:
    """Retourne une ligne par course pour laquelle un pronostic est conservé."""
    requete = """
        SELECT c.id AS course_id, c.code_source, c.date_course,
               c.heure_depart, c.libelle, h.nom AS hippodrome,
               c.discipline, c.distance, c.nombre_partants,
               COUNT(DISTINCT pr.id) AS nombre_predictions,
               MAX(pr.date_prediction) AS date_prediction,
               MAX(pr.version_modele) AS version_modele,
               MAX(COALESCE(pr.est_reconstituee, 0)) AS est_reconstituee,
               MAX(CASE WHEN p.classement_final IS NOT NULL THEN 1 ELSE 0 END)
                   AS course_terminee
        FROM predictions pr
        JOIN courses c ON c.id = pr.course_id
        JOIN hippodromes h ON h.id = c.hippodrome_id
        LEFT JOIN participations p ON p.course_id = c.id
        WHERE c.est_quinte = 1
        GROUP BY c.id
        ORDER BY c.date_course DESC, c.heure_depart DESC, c.code_source DESC
    """
    with connexion(db_path) as conn:
        archives = pd.read_sql_query(requete, conn)
    if not archives.empty:
        archives["date_course"] = pd.to_datetime(archives["date_course"])
        archives["date_prediction"] = pd.to_datetime(
            archives["date_prediction"], errors="coerce"
        )
    return archives


def lister_courses_sans_archive(
    db_path: Path | str = DB_PATH,
    jusqu_au: date | str | None = None,
) -> pd.DataFrame:
    """Liste les courses passées qui peuvent être recalculées et archivées."""
    date_maximale = (
        jusqu_au.isoformat()
        if isinstance(jusqu_au, date)
        else str(jusqu_au or date.today().isoformat())
    )
    requete = """
        SELECT c.code_source, c.date_course, c.heure_depart, c.libelle,
               h.nom AS hippodrome, c.discipline, c.distance,
               COUNT(p.id) AS nombre_partants,
               MAX(CASE WHEN p.classement_final IS NOT NULL THEN 1 ELSE 0 END)
                   AS course_terminee
        FROM courses c
        JOIN hippodromes h ON h.id = c.hippodrome_id
        JOIN participations p ON p.course_id = c.id
        WHERE c.date_course <= ?
          AND c.est_quinte = 1
          AND NOT EXISTS (
              SELECT 1 FROM predictions pr WHERE pr.course_id = c.id
          )
        GROUP BY c.id
        ORDER BY c.date_course DESC, c.heure_depart DESC, c.code_source DESC
    """
    with connexion(db_path) as conn:
        courses = pd.read_sql_query(requete, conn, params=(date_maximale,))
    if not courses.empty:
        courses["date_course"] = pd.to_datetime(courses["date_course"])
    return courses


def charger_archive(
    code_course: str,
    db_path: Path | str = DB_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Charge le classement sauvegardé et son résultat réel éventuel."""
    requete = """
        SELECT pr.rang_predit, p.numero, ch.nom AS nom_cheval,
               j.nom AS nom_jockey, p.cote_avant_course,
               pr.probabilite_top5, pr.probabilite_victoire,
               pr.score_classement, pr.score_final, pr.coefficients_json,
               pr.niveau_confiance, pr.date_prediction,
               pr.version_modele, COALESCE(pr.est_reconstituee, 0)
                   AS est_reconstituee,
               p.classement_final, p.disqualifie,
               c.date_course, c.heure_depart, c.libelle,
               h.nom AS hippodrome, c.discipline, c.distance,
               c.nombre_partants
        FROM predictions pr
        JOIN courses c ON c.id = pr.course_id
        JOIN hippodromes h ON h.id = c.hippodrome_id
        JOIN participations p
          ON p.course_id = pr.course_id AND p.cheval_id = pr.cheval_id
        JOIN chevaux ch ON ch.id = pr.cheval_id
        LEFT JOIN jockeys j ON j.id = p.jockey_id
        WHERE c.code_source = ?
        ORDER BY pr.rang_predit
    """
    with connexion(db_path) as conn:
        classement = pd.read_sql_query(requete, conn, params=(code_course,))
    if classement.empty:
        raise ValueError(f"Aucune archive disponible pour {code_course}.")

    nombre_quinte = int(MODEL_CONFIG["selection"]["nombre_quinte"])
    nombre_complements = int(
        MODEL_CONFIG["selection"]["nombre_complements"]
    )
    rang_complement = nombre_quinte + nombre_complements
    classement["selection"] = "Non retenu"
    classement.loc[
        classement["rang_predit"] <= rang_complement, "selection"
    ] = "Complément"
    classement.loc[
        classement["rang_predit"] <= nombre_quinte, "selection"
    ] = "Quinté"
    rang_max_top5 = int(MODEL_CONFIG["cibles"]["rang_max_top5"])
    classement["arrivee_top5"] = (
        classement["classement_final"].between(1, rang_max_top5)
        & classement["disqualifie"].fillna(0).eq(0)
    )

    arrivee = (
        classement.loc[
            classement["classement_final"].notna()
            & classement["disqualifie"].fillna(0).eq(0)
        ]
        .sort_values("classement_final")
        .head(rang_max_top5)
    )
    selection_quinte = classement.head(nombre_quinte)
    coefficients_json = classement.iloc[0].get("coefficients_json")
    try:
        coefficients = json.loads(coefficients_json) if coefficients_json else {}
    except (TypeError, json.JSONDecodeError):
        coefficients = {}
    resume = {
        "code_course": code_course,
        "date_course": pd.to_datetime(classement.iloc[0]["date_course"]),
        "heure_depart": classement.iloc[0]["heure_depart"],
        "libelle": classement.iloc[0]["libelle"],
        "hippodrome": classement.iloc[0]["hippodrome"],
        "discipline": classement.iloc[0]["discipline"],
        "distance": int(classement.iloc[0]["distance"]),
        "nombre_partants": int(classement.iloc[0]["nombre_partants"]),
        "date_prediction": pd.to_datetime(
            classement.iloc[0]["date_prediction"], errors="coerce"
        ),
        "version_modele": classement.iloc[0]["version_modele"],
        "est_reconstituee": bool(classement["est_reconstituee"].max()),
        "coefficients": coefficients,
        "quinte": selection_quinte["numero"].astype(int).tolist(),
        "complements": classement.iloc[
            nombre_quinte:rang_complement
        ]["numero"].astype(int).tolist(),
        "arrivee": arrivee["numero"].astype(int).tolist(),
        "chevaux_trouves": int(selection_quinte["arrivee_top5"].sum()),
        "paris": evaluer_paris(
            classement["numero"].astype(int).tolist(),
            arrivee["numero"].astype(int).tolist(),
        ),
        "course_terminee": not arrivee.empty,
    }
    return classement, resume


def bilan_paris_archives(
    db_path: Path | str = DB_PATH,
    inclure_reconstituees: bool = True,
) -> dict[str, Any]:
    """Résume les paris gagnés par les pronostics archivés des courses terminées."""
    archives = lister_courses_archivees(db_path)
    if archives.empty:
        return resumer_paris([])
    terminees = archives.loc[archives["course_terminee"].eq(1)]
    if not inclure_reconstituees:
        terminees = terminees.loc[terminees["est_reconstituee"].eq(0)]
    resultats = []
    for code_course in terminees["code_source"]:
        _, resume = charger_archive(str(code_course), db_path)
        resultats.append(resume["paris"])
    return resumer_paris(resultats)
