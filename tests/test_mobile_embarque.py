"""Tests du moteur embarqué de l'appli Android (sans téléphone ni réseau)."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import zipfile
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from database import initialiser_base
from mobile import api_embarquee
from mobile.export_modeles import exporter_modeles
from mobile.moteur_embarque import charger_paquet, corriger_hachages
from mobile.preparer_android import CODE_EMBARQUE, embarquer, paquets_necessaires, preparer
from src import import_pmu
from src.entrainement import entrainer_modele
from src.generer_donnees_exemple import generer_donnees
from src.import_csv import importer_csv
from src.prediction import predire_course
import src.prediction as prediction

DONNEES = Path(__file__).parent / "donnees"


@pytest.fixture(scope="module")
def base_entrainee(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    dossier = tmp_path_factory.mktemp("embarque")
    generer_donnees(dossier / "courses.csv", dossier / "participations.csv")
    importer_csv(dossier / "courses.csv", dossier / "participations.csv", dossier / "base.db")
    entrainer_modele(dossier / "base.db", dossier / "modele.joblib", dossier / "metriques.json")
    return {
        "dossier": dossier,
        "base": dossier / "base.db",
        "modele": dossier / "modele.joblib",
    }


def test_corriger_hachages() -> None:
    mal_ecrit = "Fran\xc3\xa7ois"  # octets UTF-8 relus en Latin-1
    assert corriger_hachages({mal_ecrit: 1, "Plat": 2, "Déjà bon": 3}) == {
        "François": 1,
        "Plat": 2,
        "Déjà bon": 3,
    }


def test_export_modeles_identique_a_catboost(base_entrainee: dict[str, Path], monkeypatch) -> None:
    sortie = base_entrainee["dossier"] / "modeles"
    description = exporter_modeles(sortie, base_entrainee["base"], base_entrainee["modele"])
    assert set(description["modeles"]) == {"modele_top5", "modele_victoire", "modele_classement"}
    assert all(m["ecart_controle"] < 1e-9 for m in description["modeles"].values())
    assert description["sans_cote"]["modeles"]

    code = "EX-20250622-R1C1"
    reference, _ = predire_course(
        code, db_path=base_entrainee["base"], model_path=base_entrainee["modele"], enregistrer=False
    )
    paquet = charger_paquet(sortie)
    monkeypatch.setattr(prediction.joblib, "load", lambda _chemin: paquet)
    embarque, _ = predire_course(code, db_path=base_entrainee["base"], model_path="inutile", enregistrer=False)
    assert embarque["numero"].tolist() == reference["numero"].tolist()
    assert np.allclose(embarque["score_final"], reference["score_final"], atol=1e-12)
    assert np.allclose(embarque["probabilite_top5"], reference["probabilite_top5"], atol=1e-12)


def test_synchro_rejoue_les_reponses_pmu(tmp_path: Path, monkeypatch) -> None:
    fixture = json.loads((DONNEES / "pmu_19112026.json").read_text(encoding="utf-8"))
    base = tmp_path / "telephone.db"
    initialiser_base(base)
    monkeypatch.setattr(api_embarquee, "DB_PATH", base)
    monkeypatch.setattr(import_pmu, "PERIMETRE_IMPORT", "quinte")
    demandes: list[str] = []

    async def recuperer(url: str) -> str | None:
        demandes.append(url)
        if f"/programme/{fixture['jour']}?" in url:
            return json.dumps(fixture["programme"])
        if url == fixture["participants_endpoint"]:
            return json.dumps(fixture["participants"])
        return None  # autres jours : rien de publié

    courses = asyncio.run(
        api_embarquee.telecharger_avec(recuperer, date(2026, 11, 20), jours=3, jours_futurs=1)
    )
    assert len(courses) == 1
    assert courses[0]["participants"]
    assert fixture["participants_endpoint"] in demandes
    assert len(demandes) == len(set(demandes)) == 5  # 4 programmes + 1 partants

    compteurs = import_pmu.importer_quintes(courses, db_path=base)
    assert compteurs["courses"] == 1
    conn = sqlite3.connect(base)
    try:
        assert conn.execute("SELECT COUNT(*) FROM participations").fetchone()[0] == compteurs["participations"] > 0
    finally:
        conn.close()
    # Le code d'import habituel est bien restauré après la synchro.
    assert import_pmu.ThreadPoolExecutor.__name__ == "ThreadPoolExecutor"


def test_preparer_android(base_entrainee: dict[str, Path], tmp_path: Path) -> None:
    embarque = embarquer(base_entrainee["base"], base_entrainee["modele"], tmp_path / "embarque")
    assert (embarque / "base.db").exists()
    assert not (embarque / "base.db-wal").exists()

    # Fausse distribution Pyodide : seuls les noms de fichiers comptent ici.
    pyodide = tmp_path / "pyodide"
    pyodide.mkdir()
    paquets = {
        nom: {"file_name": f"{nom}.whl", "depends": deps}
        for nom, deps in {
            "numpy": [],
            "pandas": ["numpy", "python-dateutil", "pytz"],
            "python-dateutil": ["six"],
            "pytz": [],
            "six": [],
            "joblib": [],
            "tzdata": [],
            "scipy": ["numpy"],
        }.items()
    }
    (pyodide / "pyodide-lock.json").write_text(json.dumps({"packages": paquets}))
    for nom in ("pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "python_stdlib.zip"):
        (pyodide / nom).write_text("x")
    for infos in paquets.values():
        (pyodide / infos["file_name"]).write_text("x")

    sortie = tmp_path / "www"
    infos = preparer(pyodide, sortie, embarque=embarque)
    assert infos["paquets_pyodide"] == sorted(
        ["joblib", "numpy", "pandas", "python-dateutil", "pytz", "six", "tzdata"]
    )
    assert not (sortie / "pyodide" / "scipy.whl").exists()
    for fichier in ("index.html", "app.js", "moteur/moteur.mjs", "moteur/worker.mjs",
                    "moteur/base.db", "moteur/version.json"):
        assert (sortie / fichier).exists(), fichier
    assert not (sortie / "sw.js").exists()
    with zipfile.ZipFile(sortie / "moteur" / "moteur.zip") as zf:
        assert set(zf.namelist()) == set(CODE_EMBARQUE)
    with zipfile.ZipFile(sortie / "moteur" / "modeles.zip") as zf:
        assert "paquet.json" in zf.namelist()
    version = json.loads((sortie / "moteur" / "version.json").read_text())
    assert version["derniere_course"] == "2025-06-22"


def test_paquets_necessaires_suit_les_dependances() -> None:
    verrou = {"packages": {"a": {"depends": ["b"]}, "b": {"depends": ["c"]}, "c": {}}}
    assert paquets_necessaires(verrou, ("a",)) == ["a", "b", "c"]
