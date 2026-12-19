"""Prépare l'application uniquement à partir des sources réelles configurées."""

from __future__ import annotations

from datetime import date

from config import APP_CONFIG, DB_PATH, MODEL_PATH
from database import base_contient_des_courses, initialiser_base
from src.entrainement import entrainer_modele
from src.import_pmu import importer_quintes, telecharger_quintes
from src.meteo_ecmwf import synchroniser_meteo


def initialiser_application(force: bool = False) -> None:
    """Initialise la base et le modèle sans injecter de données simulées."""
    initialiser_base(DB_PATH)
    synchronisation = APP_CONFIG["synchronisation"]

    if force or not base_contient_des_courses(DB_PATH):
        courses = telecharger_quintes(
            date_fin=date.today(),
            jours=int(synchronisation["jours_historique"]),
            jours_futurs=int(synchronisation["jours_futurs"]),
        )
        if not courses:
            raise RuntimeError(
                "La source PMU n'a retourné aucune course Quinté+ réelle."
            )
        compteurs = importer_quintes(
            courses,
            db_path=DB_PATH,
            remplacer=force,
        )
        synchroniser_meteo(
            db_path=DB_PATH,
            jours_historique=int(synchronisation["jours_historique"]),
            jours_futurs=int(synchronisation["jours_futurs"]),
            force=force,
        )
        print(
            f"Base réelle remplie : {compteurs['courses']} courses, "
            f"{compteurs['participations']} participations."
        )

    if force or not MODEL_PATH.exists():
        metriques = entrainer_modele()
        print(
            f"Modèle {metriques['moteur']} entraîné ; "
            f"AUC Top 5 : {metriques['roc_auc']!s}."
        )


# Compatibilité avec les anciens raccourcis et scripts du projet.
initialiser_demonstration = initialiser_application


if __name__ == "__main__":
    initialiser_application()
