"""Exporte le modèle entraîné pour le moteur embarqué de l'appli Android.

À lancer sur le PC après chaque entraînement :

    python -m mobile.export_modeles --sortie modeles_mobile

Chaque modèle CatBoost est écrit en Python pur par CatBoost lui-même, puis
rechargé avec ``mobile.moteur_embarque`` et comparé à l'original sur toute la
base : l'export échoue si une seule prédiction diffère.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from config import DB_PATH, MODEL_PATH
from mobile.moteur_embarque import FICHIER_PAQUET, ModeleExporte
from src.features import construire_features

MODELES = {
    "modele_top5": "classifieur",
    "modele_victoire": "classifieur",
    "modele_classement": "classement",
}
TOLERANCE = 1e-9


def _json_simple(valeur: Any) -> Any:
    """Garde seulement ce qui s'écrit en JSON (pas les objets CatBoost)."""
    try:
        json.dumps(valeur)
    except TypeError:
        return None
    return valeur


def _brut_catboost(modele: Any, donnees: pd.DataFrame, type_modele: str) -> np.ndarray:
    if type_modele == "classifieur":
        return np.asarray(modele.predict(donnees, prediction_type="RawFormulaVal"))
    return np.asarray(modele.predict(donnees))


def _exporter_groupe(
    groupe: dict[str, Any],
    prefixe: str,
    categorielles: list[str],
    donnees: pd.DataFrame,
    sortie: Path,
) -> dict[str, Any]:
    from catboost import CatBoost, Pool

    colonnes = list(groupe["feature_columns"])
    cats = [c for c in colonnes if c in set(categorielles)]
    echantillon = donnees[colonnes].copy()
    for colonne in cats:
        echantillon[colonne] = echantillon[colonne].astype(str)
    pool = Pool(echantillon, cat_features=cats)

    description: dict[str, Any] = {"feature_columns": colonnes, "modeles": {}}
    for cle, type_modele in MODELES.items():
        modele = groupe.get(cle)
        if modele is None:
            continue
        if not isinstance(modele, CatBoost):
            raise TypeError(
                f"{prefixe}{cle} n'est pas un modèle CatBoost "
                f"({type(modele).__name__}) : il ne peut pas être embarqué."
            )
        fichier = f"{prefixe}{cle}.py"
        modele.save_model(str(sortie / fichier), format="python", pool=pool)
        recharge = ModeleExporte(
            (sortie / fichier).read_text(encoding="utf-8"),
            colonnes,
            categorielles,
            type_modele,
        )
        ecart = float(
            np.max(
                np.abs(
                    recharge._brut(echantillon)
                    - _brut_catboost(modele, echantillon, type_modele)
                )
            )
        )
        if ecart > TOLERANCE:
            raise RuntimeError(
                f"{fichier} : l'export Python diffère de CatBoost (écart {ecart:.3g})."
            )
        description["modeles"][cle] = {
            "fichier": fichier,
            "type": type_modele,
            "ecart_controle": ecart,
        }
    return description


def exporter_modeles(
    sortie: Path | str,
    db_path: Path | str = DB_PATH,
    model_path: Path | str = MODEL_PATH,
) -> dict[str, Any]:
    """Écrit les modèles exportés et ``paquet.json`` dans ``sortie``."""
    sortie = Path(sortie)
    if sortie.exists():
        shutil.rmtree(sortie)
    sortie.mkdir(parents=True)

    paquet = joblib.load(Path(model_path))
    categorielles = list(paquet.get("categorical_columns", []))
    donnees = construire_features(db_path)

    description = {
        cle: _json_simple(valeur)
        for cle, valeur in paquet.items()
        if cle not in {"modele", "sans_cote", *MODELES}
    }
    description.update(
        _exporter_groupe(paquet, "", categorielles, donnees, sortie)
    )
    if paquet.get("sans_cote"):
        description["sans_cote"] = _exporter_groupe(
            paquet["sans_cote"], "sans_cote_", categorielles, donnees, sortie
        )
    (sortie / FICHIER_PAQUET).write_text(
        json.dumps(description, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return description


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sortie", default="modeles_mobile")
    arguments = parser.parse_args()
    description = exporter_modeles(arguments.sortie)
    nombre = len(description["modeles"]) + len(
        (description.get("sans_cote") or {}).get("modeles", {})
    )
    print(f"{nombre} modèles exportés et vérifiés dans {arguments.sortie}/.")


if __name__ == "__main__":
    main()
