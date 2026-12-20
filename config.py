"""Configuration centrale du projet PrevisionQuinte."""

import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

DB_PATH = DATA_DIR / "prevision_quinte.db"
COURSES_CSV = DATA_DIR / "courses_exemple.csv"
PARTICIPATIONS_CSV = DATA_DIR / "participations_exemple.csv"
MODEL_PATH = MODELS_DIR / "modele_quinte.joblib"
METADATA_PATH = MODELS_DIR / "metriques_modele.json"
MODEL_CONFIG_PATH = BASE_DIR / "model_config.json"
APP_CONFIG_PATH = BASE_DIR / "application_config.json"


def charger_configuration(chemin: Path) -> dict:
    """Charge les horizons et hyperparamètres versionnés hors du code."""
    return json.loads(chemin.read_text(encoding="utf-8"))


MODEL_CONFIG = charger_configuration(MODEL_CONFIG_PATH)
APP_CONFIG = charger_configuration(APP_CONFIG_PATH)
NB_COURSES_RECENTES = int(MODEL_CONFIG["historique"]["courses_recentes"])
JOURS_HISTORIQUE_MODELE = int(MODEL_CONFIG["historique"]["jours_entrainement"])
RANDOM_STATE = int(MODEL_CONFIG["entrainement"]["graine_aleatoire"])


def creer_dossiers() -> None:
    """Crée les dossiers générés s'ils n'existent pas encore."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
