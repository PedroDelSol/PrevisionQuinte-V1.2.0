"""Moteur embarqué dans l'appli Android : le code Python du projet, sans CatBoost.

Sur le téléphone, Python tourne dans l'appli (Pyodide, WebAssembly) et
CatBoost n'existe pas. Les trois modèles sont donc exportés sur le PC en
Python pur par CatBoost lui-même (``python -m mobile.export_modeles``), et ce
module les recharge sous la forme attendue par ``src.prediction`` :
``predict_proba`` pour les classifieurs, ``predict`` pour le classement.

Tout le reste (variables, normalisation, score secondaire, contrôle des
paris, import PMU) est exactement le code du projet.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

FICHIER_PAQUET = "paquet.json"


def corriger_hachages(hachages: dict[str, int]) -> dict[str, int]:
    """Répare les libellés accentués mal écrits par l'export Python de CatBoost.

    CatBoost écrit les octets UTF-8 des valeurs catégorielles sous forme
    d'échappements (« Fran\\xC3\\xA7ois ») qu'un fichier Python 3 relit comme
    du Latin-1 (« FranÃ§ois »). Sans correction, tous les chevaux, jockeys
    ou hippodromes accentués étaient traités comme inconnus.
    """
    corriges = {}
    for libelle, valeur in hachages.items():
        try:
            libelle = libelle.encode("latin-1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
        corriges[libelle] = valeur
    return corriges


def charger_module(source: str) -> dict[str, Any]:
    """Exécute le code d'un modèle exporté et renvoie ses fonctions."""
    espace: dict[str, Any] = {}
    exec(compile(source, "<modele catboost>", "exec"), espace)  # noqa: S102
    hachages = espace["cat_features_hashes"]
    corriges = corriger_hachages(hachages)
    hachages.clear()
    hachages.update(corriges)
    # Les seuils sont écrits en décimal : on les ramène à la valeur exacte en
    # simple précision que CatBoost utilise, sinon une variable égale à un
    # seuil pouvait passer du mauvais côté de l'arbre.
    modele = espace["catboost_model"]
    modele.float_feature_borders = [
        [float(np.float32(seuil)) for seuil in seuils]
        for seuils in modele.float_feature_borders
    ]
    return espace


class ModeleExporte:
    """Modèle CatBoost exporté en Python, avec l'interface scikit-learn utile."""

    def __init__(
        self,
        source: str,
        colonnes: Sequence[str],
        categorielles: Sequence[str],
        type_modele: str,
    ) -> None:
        self._module = charger_module(source)
        self._appliquer = self._module["apply_catboost_model"]
        self.colonnes = list(colonnes)
        self.categorielles = [c for c in self.colonnes if c in set(categorielles)]
        self.numeriques = [c for c in self.colonnes if c not in set(categorielles)]
        self.type_modele = type_modele

    def _brut(self, donnees: pd.DataFrame) -> np.ndarray:
        numeriques = (
            donnees[self.numeriques]
            .apply(pd.to_numeric, errors="coerce")
            .astype(float)
            .to_numpy()
            # CatBoost compare les variables en simple précision : sans cet
            # arrondi, une valeur égale à un seuil tombait du mauvais côté.
            .astype(np.float32)
        )
        categorielles = donnees[self.categorielles].astype(object).to_numpy()
        resultats = np.empty(len(donnees), dtype=float)
        for indice in range(len(donnees)):
            valeurs = [
                math.nan if v is None else float(v) for v in numeriques[indice]
            ]
            categories = [
                "nan" if v is None or (isinstance(v, float) and math.isnan(v)) else str(v)
                for v in categorielles[indice]
            ]
            resultats[indice] = self._appliquer(valeurs, categories)
        return resultats

    def predict(self, donnees: pd.DataFrame) -> np.ndarray:
        brut = self._brut(donnees)
        if self.type_modele == "classifieur":
            return (brut > 0).astype(int)
        return brut

    def predict_proba(self, donnees: pd.DataFrame) -> np.ndarray:
        if self.type_modele != "classifieur":
            raise AttributeError("predict_proba n'existe que pour un classifieur.")
        probabilite = 1.0 / (1.0 + np.exp(-self._brut(donnees)))
        return np.column_stack([1.0 - probabilite, probabilite])


def _modeles(
    dossier: Path,
    description: dict[str, Any],
    categorielles: Sequence[str],
) -> dict[str, Any]:
    resultat: dict[str, Any] = {"feature_columns": description["feature_columns"]}
    for cle, infos in description["modeles"].items():
        resultat[cle] = ModeleExporte(
            (dossier / infos["fichier"]).read_text(encoding="utf-8"),
            description["feature_columns"],
            categorielles,
            infos["type"],
        )
    return resultat


def charger_paquet(dossier: Path | str) -> dict[str, Any]:
    """Recharge un modèle exporté sous la forme du paquet ``joblib`` habituel."""
    dossier = Path(dossier)
    description = json.loads((dossier / FICHIER_PAQUET).read_text(encoding="utf-8"))
    categorielles = description["categorical_columns"]
    paquet = {
        cle: valeur
        for cle, valeur in description.items()
        if cle not in {"modeles", "sans_cote"}
    }
    paquet.update(_modeles(dossier, description, categorielles))
    paquet["modele"] = paquet.get("modele_top5")
    if description.get("sans_cote"):
        paquet["sans_cote"] = _modeles(dossier, description["sans_cote"], categorielles)
    return paquet


def brancher(dossier_modeles: Path | str) -> None:
    """Fait lire le modèle exporté par ``src.prediction`` à la place de joblib."""
    import src.prediction as prediction

    paquet = charger_paquet(dossier_modeles)

    class _JoblibEmbarque:
        @staticmethod
        def load(_chemin: Any) -> dict[str, Any]:
            return paquet

    prediction.joblib = _JoblibEmbarque()
