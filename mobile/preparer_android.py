"""Prépare le contenu de l'appli Android HUUHUU CHEVAL (moteur embarqué).

    python -m mobile.preparer_android --pyodide chemin/vers/pyodide --sortie appli-android/www

Le dossier produit contient l'interface (``mobile/static``), Python pour le
téléphone (Pyodide), le code du projet, les modèles exportés et la base.
Capacitor l'emballe ensuite dans l'APK (voir ``appli-android/README.md``).

Les modèles et la base embarqués viennent de ``appli-android/embarque/``
(produit sur le PC par ``python -m mobile.preparer_android --embarquer``),
pour que GitHub puisse fabriquer l'APK sans le PC.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from config import BASE_DIR, DB_PATH, MODEL_PATH

DOSSIER_STATIQUE = BASE_DIR / "mobile" / "static"
DOSSIER_EMBARQUE = BASE_DIR / "appli-android" / "embarque"

# Paquets Pyodide utilisés par le moteur (leurs dépendances sont ajoutées
# automatiquement d'après pyodide-lock.json).
PAQUETS_PYODIDE = ("numpy", "pandas", "joblib", "tzdata")
FICHIERS_PYODIDE = (
    "pyodide.mjs",
    "pyodide.asm.mjs",
    "pyodide.asm.wasm",
    "python_stdlib.zip",
    "pyodide-lock.json",
)

# Code Python embarqué : ce qu'il faut pour calculer, archiver et synchroniser.
CODE_EMBARQUE = (
    "config.py",
    "database.py",
    "schema.sql",
    "application_config.json",
    "model_config.json",
    "src/__init__.py",
    "src/archives.py",
    "src/features.py",
    "src/import_pmu.py",
    "src/paris.py",
    "src/prediction.py",
    "src/scoring.py",
    "mobile/__init__.py",
    "mobile/api_embarquee.py",
    "mobile/exporter.py",
    "mobile/moteur_embarque.py",
)


def paquets_necessaires(verrou: dict, noms: tuple[str, ...]) -> list[str]:
    """Noms des paquets Pyodide à embarquer, dépendances comprises."""
    a_voir = list(noms)
    vus: list[str] = []
    while a_voir:
        nom = a_voir.pop()
        if nom in vus:
            continue
        vus.append(nom)
        a_voir.extend(verrou["packages"][nom].get("depends", []))
    return sorted(vus)


def copier_pyodide(source: Path, cible: Path) -> list[str]:
    cible.mkdir(parents=True, exist_ok=True)
    for nom in FICHIERS_PYODIDE:
        shutil.copy2(source / nom, cible / nom)
    verrou = json.loads((source / "pyodide-lock.json").read_text(encoding="utf-8"))
    paquets = paquets_necessaires(verrou, PAQUETS_PYODIDE)
    for nom in paquets:
        shutil.copy2(source / verrou["packages"][nom]["file_name"], cible)
    return paquets


def zipper(fichiers: dict[str, Path], archive: Path) -> None:
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
        for nom, chemin in sorted(fichiers.items()):
            zf.write(chemin, nom)


def derniere_course(base: Path) -> str:
    conn = sqlite3.connect(base)
    try:
        return conn.execute("SELECT MAX(date_course) FROM courses").fetchone()[0] or ""
    finally:
        conn.close()


def embarquer(
    db_path: Path | str = DB_PATH,
    model_path: Path | str = MODEL_PATH,
    dossier: Path = DOSSIER_EMBARQUE,
) -> Path:
    """Sur le PC : copie la base et exporte les modèles pour l'appli."""
    from mobile.export_modeles import exporter_modeles

    dossier.mkdir(parents=True, exist_ok=True)
    source = sqlite3.connect(Path(db_path))
    cible = sqlite3.connect(dossier / "base.db")
    try:
        source.backup(cible)  # copie cohérente même si la base est ouverte
        # Un seul fichier, sans journal WAL à côté, pour l'embarquer tel quel.
        cible.execute("PRAGMA journal_mode=DELETE")
        cible.execute("VACUUM")
    finally:
        source.close()
        cible.close()
    exporter_modeles(dossier / "modeles", db_path=db_path, model_path=model_path)
    return dossier


def preparer(pyodide: Path | str, sortie: Path | str, embarque: Path = DOSSIER_EMBARQUE) -> dict:
    """Construit le dossier web de l'appli Android."""
    pyodide, sortie = Path(pyodide), Path(sortie)
    base = embarque / "base.db"
    modeles = embarque / "modeles"
    if not base.exists() or not (modeles / "paquet.json").exists():
        raise FileNotFoundError(
            f"{embarque} doit contenir base.db et modeles/ : lancez d'abord "
            "`python -m mobile.preparer_android --embarquer` sur le PC."
        )
    if sortie.exists():
        shutil.rmtree(sortie)
    shutil.copytree(DOSSIER_STATIQUE, sortie, ignore=shutil.ignore_patterns("sw.js"))
    paquets = copier_pyodide(pyodide, sortie / "pyodide")

    moteur = sortie / "moteur"
    zipper({nom: BASE_DIR / nom for nom in CODE_EMBARQUE}, moteur / "moteur.zip")
    zipper({p.name: p for p in modeles.iterdir() if p.is_file()}, moteur / "modeles.zip")
    shutil.copy2(base, moteur / "base.db")

    empreinte = hashlib.sha256()
    for chemin in [base, *sorted(modeles.iterdir())]:
        empreinte.update(chemin.read_bytes())
    version = {
        "version": empreinte.hexdigest()[:16],
        "derniere_course": derniere_course(base),
        "prepare_le": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (moteur / "version.json").write_text(json.dumps(version), encoding="utf-8")
    return {**version, "paquets_pyodide": paquets}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--embarquer",
        action="store_true",
        help="sur le PC : copier la base et exporter les modèles dans appli-android/embarque",
    )
    parser.add_argument("--pyodide", help="dossier de la distribution Pyodide")
    parser.add_argument("--sortie", default=str(BASE_DIR / "appli-android" / "www"))
    arguments = parser.parse_args()
    if arguments.embarquer:
        dossier = embarquer()
        print(f"Base et modèles prêts dans {dossier}. Committez ce dossier puis poussez sur GitHub.")
        return
    if not arguments.pyodide:
        parser.error("--pyodide est obligatoire pour construire l'appli")
    infos = preparer(arguments.pyodide, arguments.sortie)
    print(f"Appli prête dans {arguments.sortie} (base jusqu'au {infos['derniere_course']}).")


if __name__ == "__main__":
    main()
