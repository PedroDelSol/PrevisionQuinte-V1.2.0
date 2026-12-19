"""Tests rapides de la chaîne complète avec une base temporaire."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import joblib

from database import connexion, initialiser_base
from src.archives import charger_archive, lister_courses_archivees
from src.entrainement import entrainer_modele
from src.explications import (
    catalogue_formules,
    contributions_locales,
    tableau_calculs,
)
from src.features import (
    FEATURE_COLUMNS,
    _analyser_musique,
    construire_features,
)
from src.generer_donnees_exemple import generer_donnees
from src.import_csv import importer_csv
from src.import_pmu import importer_quintes
from src.prediction import lister_courses_a_predire, predire_course


def test_pipeline_complet(tmp_path: Path) -> None:
    courses = tmp_path / "courses.csv"
    participations = tmp_path / "participations.csv"
    base = tmp_path / "test.db"
    modele = tmp_path / "modele.joblib"
    metriques = tmp_path / "metriques.json"

    generer_donnees(courses, participations)
    resultat = importer_csv(courses, participations, base)
    assert resultat["courses"] == 25
    assert resultat["participations"] == 250

    features = construire_features(base)
    assert len(features) == 250
    assert features["course_terminee"].eq(0).sum() == 10
    assert features.loc[
        features["course_terminee"].eq(0),
        "nb_courses_recentes",
    ].ge(1).all()
    assert features["performance_normalisee_ponderee"].notna().any()
    assert features.loc[
        features["course_terminee"].eq(0),
        "rang_forme_course",
    ].notna().all()
    assert "taux_top5_cheval_type_piste_avant" in FEATURE_COLUMNS
    assert "taux_top5_cheval_etat_piste_avant" in FEATURE_COLUMNS

    scores = entrainer_modele(base, modele, metriques)
    assert modele.exists()
    assert scores["lignes_test"] > 0
    assert scores["lignes_optimisation"] > 0
    assert scores["moteur_classement"] == "CatBoostRanker"
    assert scores["backtest_test"]["nombre_courses"] > 0
    assert set(scores["backtest_test"]["horizons"]) == {"5", "7", "8"}
    assert abs(sum(scores["coefficients_optimises"].values()) - 1) < 1e-9
    with connexion(base) as conn:
        assert conn.execute(
            "SELECT COUNT(*) FROM entrainements_modeles"
        ).fetchone()[0] == 1

    courses_a_predire = lister_courses_a_predire(base, a_partir_du="2025-06-22")
    assert len(courses_a_predire) == 1
    code_course = str(courses_a_predire.iloc[0]["code_source"])
    classement, resume = predire_course(
        code_course=code_course,
        db_path=base,
        model_path=modele,
        enregistrer=True,
    )
    assert len(classement) == 10
    assert len(resume["quinte"]) == 5
    assert len(resume["complements"]) == 3
    assert classement["probabilite_top5"].between(0, 1).all()
    assert classement["probabilite_victoire"].between(0, 1).all()
    assert abs(classement["probabilite_victoire"].sum() - 1) < 1e-6
    assert abs(classement["probabilite_top5"].sum() - 5) < 1e-6
    assert classement["score_catboost"].between(0, 1).all()
    assert classement["score_final"].between(0, 1).all()
    assert classement["score_final"].is_monotonic_decreasing
    assert classement["niveau_confiance"].notna().all()
    assert abs(sum(resume["coefficients"].values()) - 1) < 1e-9

    coefficients_ranker = {
        nom: 0.0 for nom in resume["coefficients"]
    }
    coefficients_ranker["catboost"] = 1.0
    classement_ranker, resume_ranker = predire_course(
        code_course=code_course,
        db_path=base,
        model_path=modele,
        enregistrer=False,
        coefficients_score=coefficients_ranker,
    )
    assert classement_ranker["score_final"].is_monotonic_decreasing
    assert resume_ranker["coefficients"]["catboost"] == 1.0
    archives = lister_courses_archivees(base)
    assert archives["code_source"].tolist() == [code_course]
    archive, resume_archive = charger_archive(code_course, base)
    assert len(archive) == 10
    assert resume_archive["quinte"] == resume["quinte"]
    assert not resume_archive["est_reconstituee"]

    # Un second affichage identique ne doit jamais dupliquer les lignes.
    predire_course(
        code_course=code_course,
        db_path=base,
        model_path=modele,
        enregistrer=True,
    )
    with connexion(base) as conn:
        assert conn.execute(
            "SELECT COUNT(*) FROM predictions"
        ).fetchone()[0] == 10

    # Une archive recalculée est explicitement identifiable.
    predire_course(
        code_course=code_course,
        db_path=base,
        model_path=modele,
        enregistrer=True,
        reconstituee=True,
    )
    _, resume_reconstitue = charger_archive(code_course, base)
    assert resume_reconstitue["est_reconstituee"]

    cheval = str(classement.iloc[0]["nom_cheval"])
    ligne = features.loc[
        features["code_source"].eq(code_course)
        & features["nom_cheval"].eq(cheval)
    ].iloc[0]
    paquet = joblib.load(modele)
    assert paquet["modele_classement"] is not None
    assert paquet["coefficients_optimises"] == scores["coefficients_optimises"]
    calculs = tableau_calculs(ligne, paquet["feature_columns"])
    assert len(calculs) == len(FEATURE_COLUMNS)
    assert calculs["formule"].str.len().gt(0).all()
    contributions, explication = contributions_locales(
        ligne,
        paquet,
        cible="top5",
    )
    assert len(contributions) == len(paquet["feature_columns"])
    assert explication["ecart"] < 1e-9
    assert abs(
        explication["probabilite_modele"]
        - float(classement.iloc[0]["probabilite_top5_brute"])
    ) < 1e-9


def test_import_pmu_conserve_sources_et_cotes(tmp_path: Path) -> None:
    base = tmp_path / "pmu.db"
    course = {
        "jour": date(2026, 7, 30),
        "reunion": 1,
        "course": 7,
        "hippodrome": "Hippodrome Test",
        "programme_endpoint": "https://source.test/programme",
        "participants_endpoint": "https://source.test/participants",
        "donnees": {
            "distance": 2400,
            "discipline": "PLAT",
            "montantPrix": 50000,
            "libelle": "Prix dynamique",
        },
        "participants": [
            {
                "nom": "CHEVAL DYNAMIQUE",
                "statut": "PARTANT",
                "numPmu": 1,
                "age": 5,
                "sexe": "MALE",
                "driver": "JOCKEY DYNAMIQUE",
                "entraineur": "ENTRAINEUR DYNAMIQUE",
                "dernierRapportDirect": {
                    "rapport": 4.2,
                    "dateRapport": 1785412800000,
                },
                "dernierRapportReference": {
                    "rapport": 5.0,
                    "dateRapport": 1785411000000,
                },
            }
        ],
    }
    course["participants_payload"] = {
        "participants": course["participants"]
    }

    premier = importer_quintes([course], base)
    second = importer_quintes([course], base)

    assert premier["payloads"] == 2
    assert premier["cotes_snapshots"] == 2
    assert second["payloads"] == 0
    assert second["cotes_snapshots"] == 0
    with connexion(base) as conn:
        assert conn.execute(
            "SELECT COUNT(*) FROM ingestion_payloads"
        ).fetchone()[0] == 2
        assert conn.execute(
            "SELECT COUNT(*) FROM cotes_snapshots"
        ).fetchone()[0] == 2


def test_catalogue_documente_toutes_les_features() -> None:
    catalogue = catalogue_formules()
    assert catalogue["feature"].tolist() == FEATURE_COLUMNS
    assert catalogue["nom"].notna().all()
    assert catalogue["formule"].notna().all()
    assert not catalogue["categorie"].eq("Autres").any()


def test_progression_musique_respecte_ordre_pmu() -> None:
    # La performance la plus récente se trouve à gauche.
    amelioration = _analyser_musique("1p2p3p", 12)
    degradation = _analyser_musique("3p2p1p", 12)
    assert amelioration["forme_musique_progression"] > 0
    assert degradation["forme_musique_progression"] < 0


def test_jours_a_rattraper_remonte_a_la_course_sans_resultat(tmp_path: Path) -> None:
    from src.import_pmu import jours_a_rattraper

    base = tmp_path / "rattrapage.db"
    initialiser_base(base)
    assert jours_a_rattraper(base, date(2026, 12, 19), 2, 120) == 120
    with connexion(base) as conn:
        conn.execute("INSERT INTO hippodromes(nom) VALUES ('Test')")
        conn.execute("INSERT INTO chevaux(nom) VALUES ('A')")
        for code, jour, classement in [
            ("C1", "2026-11-10", 1),
            ("C2", "2026-11-18", None),
            ("C3", "2026-12-20", None),
        ]:
            course_id = conn.execute(
                "INSERT INTO courses(code_source, date_course, hippodrome_id, "
                "discipline, distance, nombre_partants) "
                "VALUES (?, ?, 1, 'Plat', 2000, 10)",
                (code, jour),
            ).lastrowid
            conn.execute(
                "INSERT INTO participations(course_id, cheval_id, numero, "
                "classement_final) VALUES (?, 1, 1, ?)",
                (course_id, classement),
            )
    # 18/11 sans résultat → 32 jours à revérifier jusqu'au 19/12 inclus.
    assert jours_a_rattraper(base, date(2026, 12, 19), 2, 120) == 32
    assert jours_a_rattraper(base, date(2026, 12, 19), 2, 20) == 20


def test_telecharger_quintes_ignore_une_course_en_echec(monkeypatch) -> None:
    from src import import_pmu

    def programme(jour, perimetre=None):
        return [
            {"jour": jour, "reunion": 1, "course": numero, "hippodrome": "T",
             "donnees": {}, "programme_endpoint": "x"}
            for numero in (1, 2)
        ]

    def participants(course):
        if course["course"] == 2:
            raise RuntimeError("source indisponible")
        course["participants"] = []
        return course

    monkeypatch.setattr(import_pmu, "_programme", programme)
    monkeypatch.setattr(import_pmu, "_participants", participants)
    courses = import_pmu.telecharger_quintes(date(2026, 12, 19), jours=1)
    assert [course["course"] for course in courses] == [1]


def test_toutes_courses_entrainement_mais_quinte_seul_evalue(tmp_path: Path) -> None:
    courses = tmp_path / "courses.csv"
    participations = tmp_path / "participations.csv"
    base = tmp_path / "toutes.db"
    generer_donnees(courses, participations)
    importer_csv(courses, participations, base)
    with connexion(base) as conn:
        # Une course sur deux devient une course « ordinaire » (non Quinté+).
        conn.execute("UPDATE courses SET est_quinte = 0 WHERE id % 2 = 0")
        quinte_a_venir = conn.execute(
            "SELECT COUNT(*) FROM courses c WHERE est_quinte = 1 AND NOT EXISTS ("
            "SELECT 1 FROM participations p WHERE p.course_id = c.id "
            "AND p.classement_final IS NOT NULL)"
        ).fetchone()[0]

    scores = entrainer_modele(base, tmp_path / "m.joblib", tmp_path / "m.json")
    assert scores["backtest_test"]["nombre_courses"] == scores["courses_quinte_test"]
    assert scores["courses_quinte_test"] > 0
    a_predire = lister_courses_a_predire(base, a_partir_du="2000-01-01")
    assert len(a_predire) == quinte_a_venir
