"""Importe les fichiers CSV normalisés dans SQLite."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from config import COURSES_CSV, DB_PATH, PARTICIPATIONS_CSV
from database import connexion, initialiser_base


def _valeur_optionnelle(valeur: str | None, type_cible: type = float) -> Any:
    if valeur is None or str(valeur).strip() == "":
        return None
    texte = str(valeur).strip().replace(",", ".")
    return type_cible(texte)


def _lire_csv(chemin: Path) -> list[dict[str, str]]:
    with chemin.open("r", encoding="utf-8-sig", newline="") as fichier:
        dialecte = csv.Sniffer().sniff(fichier.read(4096), delimiters=";,")
        fichier.seek(0)
        return list(csv.DictReader(fichier, dialect=dialecte))


def _id_dimension(conn, table: str, nom: str) -> int:
    # Le nom de table vient uniquement des constantes internes ci-dessous.
    conn.execute(f"INSERT OR IGNORE INTO {table}(nom) VALUES (?)", (nom,))
    ligne = conn.execute(f"SELECT id FROM {table} WHERE nom = ?", (nom,)).fetchone()
    if ligne is None:
        raise RuntimeError(f"Impossible de créer {nom!r} dans {table}.")
    return int(ligne["id"])


def importer_csv(
    courses_path: Path | str = COURSES_CSV,
    participations_path: Path | str = PARTICIPATIONS_CSV,
    db_path: Path | str = DB_PATH,
    reinitialiser: bool = False,
) -> dict[str, int]:
    """Importe ou met à jour les courses et les participations."""
    courses_path = Path(courses_path)
    participations_path = Path(participations_path)
    db_path = Path(db_path)
    initialiser_base(db_path)
    courses = _lire_csv(courses_path)
    participations = _lire_csv(participations_path)

    with connexion(db_path) as conn:
        if reinitialiser:
            conn.execute("DELETE FROM predictions")
            conn.execute("DELETE FROM participations")
            conn.execute("DELETE FROM courses")
            conn.execute("DELETE FROM chevaux")
            conn.execute("DELETE FROM jockeys")
            conn.execute("DELETE FROM entraineurs")
            conn.execute("DELETE FROM hippodromes")

        for course in courses:
            hippodrome_id = _id_dimension(conn, "hippodromes", course["hippodrome"].strip())
            conn.execute(
                """
                INSERT INTO courses(
                    code_source, date_course, hippodrome_id, discipline, distance,
                    type_depart, allocation, etat_piste, nombre_partants
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(code_source) DO UPDATE SET
                    date_course = excluded.date_course,
                    hippodrome_id = excluded.hippodrome_id,
                    discipline = excluded.discipline,
                    distance = excluded.distance,
                    type_depart = excluded.type_depart,
                    allocation = excluded.allocation,
                    etat_piste = excluded.etat_piste,
                    nombre_partants = excluded.nombre_partants
                """,
                (
                    course["code_source"].strip(),
                    course["date_course"].strip(),
                    hippodrome_id,
                    course["discipline"].strip(),
                    int(course["distance"]),
                    course.get("type_depart", "").strip() or None,
                    _valeur_optionnelle(course.get("allocation")),
                    course.get("etat_piste", "").strip() or None,
                    _valeur_optionnelle(course.get("nombre_partants"), int),
                ),
            )

        for participation in participations:
            course = conn.execute(
                "SELECT id, date_course FROM courses WHERE code_source = ?",
                (participation["code_source"].strip(),),
            ).fetchone()
            if course is None:
                raise ValueError(
                    f"Course inconnue : {participation['code_source']}. "
                    "Elle doit être présente dans le CSV des courses."
                )

            nom_cheval = participation["nom_cheval"].strip()
            conn.execute(
                """
                INSERT INTO chevaux(nom, sexe, annee_naissance)
                VALUES (?, ?, ?)
                ON CONFLICT(nom) DO UPDATE SET
                    sexe = COALESCE(excluded.sexe, chevaux.sexe),
                    annee_naissance = COALESCE(excluded.annee_naissance, chevaux.annee_naissance)
                """,
                (
                    nom_cheval,
                    participation.get("sexe", "").strip() or None,
                    _valeur_optionnelle(participation.get("annee_naissance"), int),
                ),
            )
            cheval_id = int(
                conn.execute("SELECT id FROM chevaux WHERE nom = ?", (nom_cheval,)).fetchone()["id"]
            )
            jockey_id = _id_dimension(conn, "jockeys", participation["jockey"].strip())
            entraineur_id = _id_dimension(
                conn, "entraineurs", participation["entraineur"].strip()
            )
            conn.execute(
                """
                INSERT INTO participations(
                    course_id, cheval_id, jockey_id, entraineur_id, numero,
                    position_depart, age, poids, cote_avant_course, classement_final,
                    temps_course, reduction_km, disqualifie, gain
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(course_id, cheval_id) DO UPDATE SET
                    jockey_id = excluded.jockey_id,
                    entraineur_id = excluded.entraineur_id,
                    numero = excluded.numero,
                    position_depart = excluded.position_depart,
                    age = excluded.age,
                    poids = excluded.poids,
                    cote_avant_course = excluded.cote_avant_course,
                    classement_final = excluded.classement_final,
                    temps_course = excluded.temps_course,
                    reduction_km = excluded.reduction_km,
                    disqualifie = excluded.disqualifie,
                    gain = excluded.gain
                """,
                (
                    int(course["id"]),
                    cheval_id,
                    jockey_id,
                    entraineur_id,
                    int(participation["numero"]),
                    _valeur_optionnelle(participation.get("position_depart"), int),
                    _valeur_optionnelle(participation.get("age"), int),
                    _valeur_optionnelle(participation.get("poids")),
                    _valeur_optionnelle(participation.get("cote_avant_course")),
                    _valeur_optionnelle(participation.get("classement_final"), int),
                    _valeur_optionnelle(participation.get("temps_course")),
                    _valeur_optionnelle(participation.get("reduction_km")),
                    int(_valeur_optionnelle(participation.get("disqualifie"), int) or 0),
                    _valeur_optionnelle(participation.get("gain")),
                ),
            )

    return {"courses": len(courses), "participations": len(participations)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Importe des courses hippiques dans SQLite.")
    parser.add_argument("--courses", type=Path, default=COURSES_CSV)
    parser.add_argument("--participations", type=Path, default=PARTICIPATIONS_CSV)
    parser.add_argument("--base", type=Path, default=DB_PATH)
    parser.add_argument(
        "--reinitialiser",
        action="store_true",
        help="Efface uniquement les données de cette base avant l'import.",
    )
    args = parser.parse_args()
    compteurs = importer_csv(
        args.courses,
        args.participations,
        args.base,
        reinitialiser=args.reinitialiser,
    )
    print(
        f"Import terminé : {compteurs['courses']} courses, "
        f"{compteurs['participations']} participations."
    )


if __name__ == "__main__":
    main()
