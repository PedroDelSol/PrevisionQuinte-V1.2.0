"""Accès SQLite et création du schéma relationnel."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from config import BASE_DIR, DB_PATH, creer_dossiers


SCHEMA_PATH = BASE_DIR / "schema.sql"

COLONNES_MIGRATION = {
    "courses": {
        "heure_depart": "TEXT",
        "libelle": "TEXT",
        "corde": "TEXT",
        "type_piste": "TEXT",
        "categorie": "TEXT",
        "conditions": "TEXT",
    },
    "participations": {
        "musique": "TEXT",
        "valeur_handicap": "REAL",
        "handicap_distance": "INTEGER",
        "nombre_courses_carriere": "INTEGER",
        "nombre_victoires_carriere": "INTEGER",
        "nombre_places_carriere": "INTEGER",
        "gains_carriere": "REAL",
        "gains_annee": "REAL",
        "oeilleres": "TEXT",
        "deferre": "TEXT",
        "avis_entraineur": "TEXT",
        "changement_jockey": "INTEGER",
        "cote_reference": "REAL",
        "evolution_cote": "REAL",
        "engagement": "INTEGER",
        "supplement": "REAL",
    },
    "predictions": {
        "probabilite_victoire": "REAL",
        "score_classement": "REAL",
        "score_final": "REAL",
        "coefficients_json": "TEXT",
        "niveau_confiance": "TEXT",
        "est_reconstituee": "INTEGER NOT NULL DEFAULT 0",
    },
}


def connexion(db_path: Path | str = DB_PATH) -> sqlite3.Connection:
    """Ouvre une connexion SQLite avec clés étrangères activées."""
    conn = sqlite3.connect(Path(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def initialiser_base(db_path: Path | str = DB_PATH) -> None:
    """Crée la base et toutes les tables si nécessaire."""
    creer_dossiers()
    schema = SCHEMA_PATH.read_text(encoding="utf-8")
    with connexion(db_path) as conn:
        conn.executescript(schema)
        for table, definitions in COLONNES_MIGRATION.items():
            colonnes = {
                ligne["name"]
                for ligne in conn.execute(f"PRAGMA table_info({table})")
            }
            for nom, type_sql in definitions.items():
                if nom not in colonnes:
                    conn.execute(
                        f"ALTER TABLE {table} ADD COLUMN {nom} {type_sql}"
                    )
        conn.execute(
            """
            UPDATE predictions
            SET est_reconstituee = 1
            WHERE est_reconstituee = 0
              AND date(date_prediction) > (
                  SELECT date_course
                  FROM courses
                  WHERE courses.id = predictions.course_id
              )
            """
        )


def base_contient_des_courses(db_path: Path | str = DB_PATH) -> bool:
    """Indique si une base initialisée contient au moins une course."""
    chemin = Path(db_path)
    if not chemin.exists():
        return False
    try:
        with connexion(chemin) as conn:
            ligne = conn.execute("SELECT COUNT(*) AS n FROM courses").fetchone()
            return bool(ligne and ligne["n"] > 0)
    except sqlite3.DatabaseError:
        return False
