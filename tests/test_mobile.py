"""Tests de l'export de l'appli mobile (fichiers statiques + données JSON)."""

from __future__ import annotations

import json
from pathlib import Path

from database import connexion
from mobile.exporter import exporter, nom_fichier
from src.entrainement import entrainer_modele
from src.generer_donnees_exemple import generer_donnees
from src.import_csv import importer_csv
from src.prediction import predire_course


def _lire(chemin: Path):
    return json.loads(chemin.read_text(encoding="utf-8"))


def test_nom_fichier_sur() -> None:
    assert nom_fichier("PMU-20261220-R1C3") == "PMU-20261220-R1C3.json"
    assert nom_fichier("a/b c") == "a_b_c.json"


def test_export_mobile(tmp_path: Path) -> None:
    courses = tmp_path / "courses.csv"
    participations = tmp_path / "participations.csv"
    base = tmp_path / "test.db"
    modele = tmp_path / "modele.joblib"
    generer_donnees(courses, participations)
    importer_csv(courses, participations, base)
    entrainer_modele(base, modele, tmp_path / "metriques.json")

    # Archive une course terminée pour alimenter l'écran « Mes paris ».
    with connexion(base) as conn:
        code_termine = conn.execute(
            """
            SELECT c.code_source FROM courses c
            JOIN participations p ON p.course_id = c.id
            WHERE p.classement_final IS NOT NULL
            ORDER BY c.date_course DESC LIMIT 1
            """
        ).fetchone()[0]
    predire_course(
        code_termine, db_path=base, model_path=modele,
        enregistrer=True, reconstituee=True,
    )

    sortie = tmp_path / "site"
    etat = exporter(sortie, db_path=base, model_path=modele, a_partir_du="2025-06-22")

    # L'appli elle-même est copiée.
    for fichier in ("index.html", "app.js", "app.css", "sw.js",
                    "manifest.webmanifest", "cheval.svg",
                    "icones/icone-192.png", "icones/icone-512.png"):
        assert (sortie / fichier).exists(), fichier
    manifeste = _lire(sortie / "manifest.webmanifest")
    assert manifeste["display"] == "standalone"
    assert {icone["sizes"] for icone in manifeste["icons"]} >= {"192x192", "512x512"}

    donnees = sortie / "donnees"
    assert etat["courses_a_venir"] == 1
    assert etat["archives"] == 1
    assert _lire(donnees / "etat.json")["modele_present"]

    a_venir = _lire(donnees / "courses.json")
    assert len(a_venir) == 1
    prono = _lire(donnees / a_venir[0]["fichier"])
    partants = prono["partants"]
    assert len(partants) == 10
    assert [p["rang"] for p in partants] == list(range(1, 11))
    assert prono["quinte"] == [p["numero"] for p in partants[:5]]
    assert all(0 <= p["proba_top5"] <= 1 for p in partants)
    assert {"nom", "cote", "jockey", "confiance"} <= set(partants[0])

    archives = _lire(donnees / "archives.json")
    assert archives[0]["code_source"] == code_termine
    assert len(archives[0]["arrivee"]) == 5
    assert set(archives[0]["paris"]) == {"tierce", "quarte", "quinte"}
    assert str(archives[0]["arrivee"][0]) in archives[0]["noms"]

    bilan = _lire(donnees / "bilan.json")
    assert bilan["nombre_courses"] == 1
    assert set(bilan["paris"]) == {"tierce", "quarte", "quinte"}

    # Un second export remplace proprement le premier.
    exporter(sortie, db_path=base, model_path=modele, a_partir_du="2025-06-22")
    assert (sortie / "index.html").exists()
