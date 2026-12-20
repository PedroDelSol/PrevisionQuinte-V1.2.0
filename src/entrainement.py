"""Entraîne le classement Quinté+ et les probabilités Top 5 / victoire."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from config import (
    DB_PATH,
    JOURS_HISTORIQUE_MODELE,
    METADATA_PATH,
    MODEL_CONFIG,
    MODEL_PATH,
    RANDOM_STATE,
    creer_dossiers,
)
from database import connexion, initialiser_base
from src.features import (
    CATEGORICAL_COLUMNS,
    FEATURE_COLUMNS,
    NUMERIC_COLUMNS,
    construire_features,
)
from src.scoring import (
    COMPOSANTES_SCORE,
    coefficients_par_defaut,
    evaluer_backtest,
    optimiser_coefficients,
)


def _separer_temporellement(
    donnees: Any,
) -> tuple[Any, Any, Any, str, str]:
    """Sépare les dates en apprentissage, optimisation et test final."""
    dates = sorted(donnees["date_course"].dt.date.unique())
    minimum_dates = int(MODEL_CONFIG["entrainement"]["nombre_dates_minimum"])
    if len(dates) < minimum_dates:
        raise ValueError(
            f"Au moins {minimum_dates} dates de courses terminées sont nécessaires."
        )

    part_validation = float(MODEL_CONFIG["entrainement"]["part_validation"])
    nombre_hors_entrainement = max(2, int(np.ceil(len(dates) * part_validation)))
    nombre_hors_entrainement = min(nombre_hors_entrainement, len(dates) - 2)
    index_hors_entrainement = len(dates) - nombre_hors_entrainement
    dates_hors_entrainement = dates[index_hors_entrainement:]
    nombre_optimisation = max(1, len(dates_hors_entrainement) // 2)
    dates_optimisation = dates_hors_entrainement[:nombre_optimisation]
    dates_test = dates_hors_entrainement[nombre_optimisation:]

    apprentissage = donnees[
        donnees["date_course"].dt.date < dates_optimisation[0]
    ].copy()
    optimisation = donnees[
        donnees["date_course"].dt.date.isin(dates_optimisation)
    ].copy()
    test = donnees[donnees["date_course"].dt.date.isin(dates_test)].copy()
    if apprentissage.empty or optimisation.empty or test.empty:
        raise ValueError(
            "La séparation chronologique n'a pas produit trois jeux non vides."
        )
    return (
        apprentissage,
        optimisation,
        test,
        str(dates_optimisation[0]),
        str(dates_test[0]),
    )


def _creer_preprocesseur(
    colonnes_categorielles: list[str],
    colonnes_numeriques: list[str],
) -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "numeriques",
                SimpleImputer(strategy="median"),
                colonnes_numeriques,
            ),
            (
                "categories",
                Pipeline(
                    [
                        ("imputation", SimpleImputer(strategy="most_frequent")),
                        (
                            "encodage",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                colonnes_categorielles,
            ),
        ]
    )


def _creer_classifieur(
    colonnes_categorielles: list[str],
    colonnes_numeriques: list[str],
) -> tuple[Any, str]:
    try:
        from catboost import CatBoostClassifier

        parametres = dict(MODEL_CONFIG["catboost"])
        parametres.pop("early_stopping_rounds", None)
        modele = CatBoostClassifier(
            **parametres,
            random_seed=RANDOM_STATE,
            verbose=False,
            allow_writing_files=False,
        )
        return modele, "CatBoost"
    except ImportError:
        modele = Pipeline(
            [
                (
                    "preparation",
                    _creer_preprocesseur(
                        colonnes_categorielles,
                        colonnes_numeriques,
                    ),
                ),
                (
                    "classification",
                    RandomForestClassifier(
                        **MODEL_CONFIG["entrainement"]["random_forest_secours"],
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )
        return modele, "RandomForest (solution de secours)"


def _creer_ranker(
    colonnes_categorielles: list[str],
    colonnes_numeriques: list[str],
) -> tuple[Any, str]:
    try:
        from catboost import CatBoostRanker

        parametres = dict(MODEL_CONFIG["catboost_ranker"])
        parametres.pop("early_stopping_rounds", None)
        modele = CatBoostRanker(
            **parametres,
            random_seed=RANDOM_STATE,
            verbose=False,
            allow_writing_files=False,
        )
        return modele, "CatBoostRanker"
    except ImportError:
        parametres = dict(MODEL_CONFIG["entrainement"]["random_forest_secours"])
        parametres.pop("class_weight", None)
        modele = Pipeline(
            [
                (
                    "preparation",
                    _creer_preprocesseur(
                        colonnes_categorielles,
                        colonnes_numeriques,
                    ),
                ),
                (
                    "regression",
                    RandomForestRegressor(
                        **parametres,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )
        return modele, "RandomForestRanker (solution de secours)"


def _ajuster_et_evaluer_classifieur(
    x_train: Any,
    y_train: Any,
    x_optimisation: Any,
    y_optimisation: Any,
    x_test: Any,
    y_test: Any,
    colonnes_categorielles: list[str],
    colonnes_numeriques: list[str],
) -> tuple[Any, str, dict[str, float | None]]:
    modele, moteur = _creer_classifieur(
        colonnes_categorielles,
        colonnes_numeriques,
    )
    if moteur == "CatBoost":
        modele.fit(
            x_train,
            y_train,
            cat_features=colonnes_categorielles,
            eval_set=(x_optimisation, y_optimisation),
            early_stopping_rounds=int(
                MODEL_CONFIG["catboost"]["early_stopping_rounds"]
            ),
            verbose=False,
        )
    else:
        modele.fit(x_train, y_train)

    probabilites = modele.predict_proba(x_test)[:, 1]
    classes = (
        probabilites
        >= float(MODEL_CONFIG["entrainement"]["seuil_classification"])
    ).astype(int)
    auc = (
        float(roc_auc_score(y_test, probabilites))
        if len(np.unique(y_test)) == 2
        else None
    )
    return (
        modele,
        moteur,
        {
            "accuracy": float(accuracy_score(y_test, classes)),
            "precision": float(
                precision_score(y_test, classes, zero_division=0)
            ),
            "recall": float(recall_score(y_test, classes, zero_division=0)),
            "roc_auc": auc,
        },
    )


def _ajuster_ranker(
    x_train: Any,
    y_train: Any,
    groupes_train: Any,
    x_optimisation: Any,
    y_optimisation: Any,
    groupes_optimisation: Any,
    x_test: Any,
    colonnes_categorielles: list[str],
    colonnes_numeriques: list[str],
) -> tuple[Any, str, np.ndarray, np.ndarray]:
    modele, moteur = _creer_ranker(
        colonnes_categorielles,
        colonnes_numeriques,
    )
    if moteur == "CatBoostRanker":
        from catboost import Pool

        apprentissage = Pool(
            x_train,
            label=y_train,
            group_id=groupes_train,
            cat_features=colonnes_categorielles,
        )
        validation = Pool(
            x_optimisation,
            label=y_optimisation,
            group_id=groupes_optimisation,
            cat_features=colonnes_categorielles,
        )
        modele.fit(
            apprentissage,
            eval_set=validation,
            early_stopping_rounds=int(
                MODEL_CONFIG["catboost_ranker"]["early_stopping_rounds"]
            ),
            verbose=False,
        )
    else:
        modele.fit(x_train, y_train)
    return (
        modele,
        moteur,
        np.asarray(modele.predict(x_optimisation), dtype=float),
        np.asarray(modele.predict(x_test), dtype=float),
    )


# Variables qui dépendent de la cote du jour. Beaucoup de partants n'ont pas
# encore de cote quand le pronostic est calculé (la veille ou le matin) : un
# second jeu de modèles, entraîné sans elles, prend alors le relais.
COLONNES_MARCHE = ("cote_avant_course", "probabilite_marche", "rang_cote_relatif")


def _entrainer_sans_cote(
    apprentissage: Any,
    optimisation: Any,
    test: Any,
    colonnes: list[str],
) -> tuple[dict[str, Any], np.ndarray]:
    """Entraîne ranker et classifieurs sans les variables de cote."""
    colonnes_sans_cote = [c for c in colonnes if c not in COLONNES_MARCHE]
    categorielles = [c for c in CATEGORICAL_COLUMNS if c in colonnes_sans_cote]
    numeriques = [c for c in NUMERIC_COLUMNS if c in colonnes_sans_cote]
    x_train = apprentissage[colonnes_sans_cote]
    x_optimisation = optimisation[colonnes_sans_cote]
    x_test = test[colonnes_sans_cote]
    modeles: dict[str, Any] = {"feature_columns": colonnes_sans_cote}
    for cible, nom in (("cible_top5", "modele_top5"), ("cible_victoire", "modele_victoire")):
        modele, _, _ = _ajuster_et_evaluer_classifieur(
            x_train,
            apprentissage[cible].astype(int),
            x_optimisation,
            optimisation[cible].astype(int),
            x_test,
            test[cible].astype(int),
            categorielles,
            numeriques,
        )
        modeles[nom] = modele
    modele_classement, _, _, scores_test = _ajuster_ranker(
        x_train,
        apprentissage["performance_normalisee"].fillna(0).astype(float),
        apprentissage["course_id"].astype(str),
        x_optimisation,
        optimisation["performance_normalisee"].fillna(0).astype(float),
        optimisation["course_id"].astype(str),
        x_test,
        categorielles,
        numeriques,
    )
    modeles["modele_classement"] = modele_classement
    return modeles, scores_test


def validation_glissante(
    donnees: Any,
    colonnes: list[str],
    nombre_plis: int = 4,
) -> dict[str, Any]:
    """Backtest sur plusieurs périodes successives (validation « walk-forward »).

    Les dates terminées sont découpées en ``nombre_plis + 1`` blocs. Pour
    chaque pli k, le ranker apprend sur tous les blocs avant k (le dernier
    servant à l'arrêt anticipé) et il est testé sur le bloc k. On compare
    au classement par la cote seule sur exactement les mêmes courses. C'est
    beaucoup plus fiable qu'un seul test sur une vingtaine de courses.
    """
    dates = sorted(donnees["date_course"].dt.date.unique())
    blocs = np.array_split(np.asarray(dates, dtype=object), nombre_plis + 2)
    categorielles = [c for c in CATEGORICAL_COLUMNS if c in colonnes]
    numeriques = [c for c in NUMERIC_COLUMNS if c in colonnes]
    coefficients_ranker = {nom: 0.0 for nom in COMPOSANTES_SCORE}
    coefficients_ranker["catboost"] = 1.0
    coefficients_marche = {nom: 0.0 for nom in COMPOSANTES_SCORE}
    coefficients_marche["marche"] = 1.0
    resultats: dict[str, list[dict[str, Any]]] = {
        "Modèle": [],
        "Marché seul": [],
    }
    plis = []
    for indice in range(2, len(blocs)):
        if not len(blocs[indice]) or not len(blocs[indice - 1]):
            continue
        debut_validation = blocs[indice - 1][0]
        debut_test = blocs[indice][0]
        fin_test = blocs[indice][-1]
        jour = donnees["date_course"].dt.date
        apprentissage = donnees.loc[jour < debut_validation]
        validation = donnees.loc[(jour >= debut_validation) & (jour < debut_test)]
        test = donnees.loc[(jour >= debut_test) & (jour <= fin_test)]
        if apprentissage.empty or validation.empty or test.empty:
            continue
        _, _, _, scores_test = _ajuster_ranker(
            apprentissage[colonnes],
            apprentissage["performance_normalisee"].fillna(0).astype(float),
            apprentissage["course_id"].astype(str),
            validation[colonnes],
            validation["performance_normalisee"].fillna(0).astype(float),
            validation["course_id"].astype(str),
            test[colonnes],
            categorielles,
            numeriques,
        )
        masque = test["est_quinte"].eq(1).to_numpy()
        if not masque.any():
            continue
        test_quinte = test.loc[masque]
        scores_quinte = np.asarray(scores_test)[masque]
        modele = evaluer_backtest(test_quinte, scores_quinte, coefficients_ranker)
        marche = evaluer_backtest(test_quinte, scores_quinte, coefficients_marche)
        resultats["Modèle"].append(modele)
        resultats["Marché seul"].append(marche)
        plis.append(
            {
                "debut_test": str(debut_test),
                "fin_test": str(fin_test),
                "nombre_courses": modele["nombre_courses"],
                "modele_top5": modele["horizons"]["5"]["moyenne"],
                "marche_top5": marche["horizons"]["5"]["moyenne"],
            }
        )
    synthese = {}
    for methode, liste in resultats.items():
        courses = sum(r["nombre_courses"] for r in liste)
        synthese[methode] = {
            "nombre_courses": courses,
            "horizons": {
                horizon: (
                    sum(
                        r["horizons"][horizon]["moyenne"] * r["nombre_courses"]
                        for r in liste
                    )
                    / courses
                    if courses
                    else 0.0
                )
                for horizon in ("5", "7", "8")
            },
        }
    details = {
        methode: {
            str(course["course_id"]): int(course["top5"])
            for resultat in liste
            for course in resultat.get("courses", [])
        }
        for methode, liste in resultats.items()
    }
    return {"plis": plis, "synthese": synthese, "details_top5": details}


def entrainer_modele(
    db_path: Path | str = DB_PATH,
    model_path: Path | str = MODEL_PATH,
    metadata_path: Path | str = METADATA_PATH,
) -> dict[str, Any]:
    """Entraîne, optimise hors apprentissage puis backteste sur le futur récent."""
    creer_dossiers()
    initialiser_base(db_path)
    donnees = construire_features(db_path)
    donnees = donnees.loc[donnees["course_terminee"].eq(1)].copy()
    if donnees.empty or donnees["cible_top5"].nunique() < 2:
        raise ValueError(
            "Les données terminées doivent contenir des Top 5 et des non-Top 5."
        )
    date_reference = donnees["date_course"].max()
    date_debut_historique = date_reference - timedelta(
        days=JOURS_HISTORIQUE_MODELE - 1
    )
    donnees = donnees.loc[
        donnees["date_course"].ge(date_debut_historique)
    ].copy()
    donnees = donnees.sort_values(
        ["date_course", "course_id", "numero"],
        kind="stable",
    )

    (
        apprentissage,
        optimisation,
        test,
        date_coupure_optimisation,
        date_coupure_test,
    ) = _separer_temporellement(donnees)

    desactivees = set(MODEL_CONFIG.get("features_desactivees", []))
    candidates = [
        colonne for colonne in FEATURE_COLUMNS if colonne not in desactivees
    ]
    couverture_minimale = float(
        MODEL_CONFIG["selection_features"]["couverture_minimale"]
    )
    colonnes = []
    colonnes_ignorees = []
    for colonne in candidates:
        serie = apprentissage[colonne]
        couverture = (
            1.0
            if colonne in CATEGORICAL_COLUMNS
            else float(serie.notna().mean())
        )
        if couverture >= couverture_minimale and serie.nunique(dropna=True) > 1:
            colonnes.append(colonne)
        else:
            colonnes_ignorees.append(
                {
                    "feature": colonne,
                    "couverture": couverture,
                    "modalites": int(serie.nunique(dropna=True)),
                }
            )
    colonnes_categorielles = [
        colonne for colonne in CATEGORICAL_COLUMNS if colonne in colonnes
    ]
    colonnes_numeriques = [
        colonne for colonne in NUMERIC_COLUMNS if colonne in colonnes
    ]

    x_train = apprentissage[colonnes].copy()
    x_optimisation = optimisation[colonnes].copy()
    x_test = test[colonnes].copy()
    y_train = apprentissage["cible_top5"].astype(int)
    y_optimisation = optimisation["cible_top5"].astype(int)
    y_test = test["cible_top5"].astype(int)
    y_train_victoire = apprentissage["cible_victoire"].astype(int)
    y_optimisation_victoire = optimisation["cible_victoire"].astype(int)
    y_test_victoire = test["cible_victoire"].astype(int)

    modele_top5, moteur_top5, scores_top5 = _ajuster_et_evaluer_classifieur(
        x_train,
        y_train,
        x_optimisation,
        y_optimisation,
        x_test,
        y_test,
        colonnes_categorielles,
        colonnes_numeriques,
    )
    (
        modele_victoire,
        moteur_victoire,
        scores_victoire,
    ) = _ajuster_et_evaluer_classifieur(
        x_train,
        y_train_victoire,
        x_optimisation,
        y_optimisation_victoire,
        x_test,
        y_test_victoire,
        colonnes_categorielles,
        colonnes_numeriques,
    )
    (
        modele_classement,
        moteur_classement,
        scores_ranker_optimisation,
        scores_ranker_test,
    ) = _ajuster_ranker(
        x_train,
        apprentissage["performance_normalisee"].fillna(0).astype(float),
        apprentissage["course_id"].astype(str),
        x_optimisation,
        optimisation["performance_normalisee"].fillna(0).astype(float),
        optimisation["course_id"].astype(str),
        x_test,
        colonnes_categorielles,
        colonnes_numeriques,
    )

    # Le modèle apprend sur toutes les courses importées, mais les coefficients
    # et les backtests ne portent que sur les Quinté+, seules courses
    # pronostiquées par l'application.
    masque_optimisation = optimisation["est_quinte"].eq(1).to_numpy()
    masque_test = test["est_quinte"].eq(1).to_numpy()
    if not masque_optimisation.any() or not masque_test.any():
        raise ValueError(
            "Les périodes d'optimisation et de test doivent contenir des Quinté+."
        )
    optimisation_quinte = optimisation.loc[masque_optimisation]
    test_quinte = test.loc[masque_test]
    scores_ranker_optimisation_quinte = np.asarray(scores_ranker_optimisation)[
        masque_optimisation
    ]
    scores_ranker_test_quinte = np.asarray(scores_ranker_test)[masque_test]

    coefficients_optimises, rapport_optimisation = optimiser_coefficients(
        optimisation_quinte,
        scores_ranker_optimisation_quinte,
    )
    backtest_optimisation = evaluer_backtest(
        optimisation_quinte,
        scores_ranker_optimisation_quinte,
        coefficients_optimises,
    )
    backtest_test = evaluer_backtest(
        test_quinte,
        scores_ranker_test_quinte,
        coefficients_optimises,
    )
    coefficients_ranker = {nom: 0.0 for nom in COMPOSANTES_SCORE}
    coefficients_ranker["catboost"] = 1.0
    coefficients_marche = {nom: 0.0 for nom in COMPOSANTES_SCORE}
    coefficients_marche["marche"] = 1.0
    backtest_ranker_seul = evaluer_backtest(
        test_quinte,
        scores_ranker_test_quinte,
        coefficients_ranker,
    )
    backtest_coefficients_defaut = evaluer_backtest(
        test_quinte,
        scores_ranker_test_quinte,
        coefficients_par_defaut(),
    )
    backtest_marche_seul = evaluer_backtest(
        test_quinte,
        scores_ranker_test_quinte,
        coefficients_marche,
    )

    modeles_sans_cote, scores_ranker_test_sans_cote = _entrainer_sans_cote(
        apprentissage,
        optimisation,
        test,
        colonnes,
    )
    backtest_sans_cote = evaluer_backtest(
        test_quinte,
        scores_ranker_test_sans_cote[masque_test],
        coefficients_ranker,
    )
    validation = (
        validation_glissante(donnees, colonnes)
        if MODEL_CONFIG["entrainement"].get("validation_glissante", True)
        else {"plis": [], "synthese": {}}
    )

    horodatage = datetime.now(timezone.utc).isoformat()
    moteur = f"{moteur_classement} + {moteur_top5}"
    metriques = {
        "moteur": moteur,
        "moteur_classement": moteur_classement,
        "moteur_probabilites": moteur_top5,
        "date_entrainement_utc": horodatage,
        "jours_historique": JOURS_HISTORIQUE_MODELE,
        "date_debut_historique": str(date_debut_historique.date()),
        "date_coupure_optimisation": date_coupure_optimisation,
        "date_coupure_test": date_coupure_test,
        "lignes_apprentissage": int(len(apprentissage)),
        "lignes_optimisation": int(len(optimisation)),
        "lignes_test": int(len(test)),
        "courses_quinte_test": int(test_quinte["course_id"].nunique()),
        "courses_apprentissage": int(apprentissage["course_id"].nunique()),
        "accuracy": scores_top5["accuracy"],
        "precision": scores_top5["precision"],
        "recall": scores_top5["recall"],
        "roc_auc": scores_top5["roc_auc"],
        "accuracy_victoire": scores_victoire["accuracy"],
        "precision_victoire": scores_victoire["precision"],
        "recall_victoire": scores_victoire["recall"],
        "roc_auc_victoire": scores_victoire["roc_auc"],
        "nombre_features": len(colonnes),
        "features_ignorees_automatiquement": colonnes_ignorees,
        "coefficients_optimises": coefficients_optimises,
        "optimisation_coefficients": rapport_optimisation,
        "backtest_optimisation": backtest_optimisation,
        "backtest_test": backtest_test,
        "backtest_ranker_seul": backtest_ranker_seul,
        "backtest_coefficients_defaut": backtest_coefficients_defaut,
        "backtest_marche_seul": backtest_marche_seul,
        "backtest_sans_cote": backtest_sans_cote,
        "validation_glissante": validation,
        "avertissement": (
            "Validation strictement chronologique sur un historique encore limité : "
            "ces scores ne garantissent aucune performance future ni aucun gain."
        ),
    }

    importances_top5 = []
    if moteur_top5 == "CatBoost":
        importances_top5 = sorted(
            [
                {"feature": colonne, "importance": float(importance)}
                for colonne, importance in zip(
                    colonnes,
                    modele_top5.get_feature_importance(),
                )
            ],
            key=lambda item: item["importance"],
            reverse=True,
        )
    importances_classement = []
    if moteur_classement == "CatBoostRanker":
        importances_classement = sorted(
            [
                {"feature": colonne, "importance": float(importance)}
                for colonne, importance in zip(
                    colonnes,
                    modele_classement.get_feature_importance(
                        type="PredictionValuesChange"
                    ),
                )
            ],
            key=lambda item: item["importance"],
            reverse=True,
        )
    metriques["importance_features_top5"] = importances_top5
    metriques["importance_features_classement"] = importances_classement

    paquet = {
        "modele": modele_top5,
        "modele_top5": modele_top5,
        "modele_victoire": modele_victoire,
        "modele_classement": modele_classement,
        "moteur": moteur,
        "moteur_top5": moteur_top5,
        "moteur_victoire": moteur_victoire,
        "moteur_classement": moteur_classement,
        "feature_columns": colonnes,
        "categorical_columns": colonnes_categorielles,
        "coefficients_optimises": coefficients_optimises,
        "backtest_test": backtest_test,
        "sans_cote": modeles_sans_cote,
        "configuration": MODEL_CONFIG,
        "date_entrainement_utc": horodatage,
    }
    joblib.dump(paquet, Path(model_path))
    Path(metadata_path).write_text(
        json.dumps(metriques, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with connexion(db_path) as conn:
        conn.execute(
            """
            INSERT INTO entrainements_modeles(
                version_modele, date_entrainement, moteur,
                configuration_json, features_json, metriques_json
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(version_modele) DO UPDATE SET
                date_entrainement = excluded.date_entrainement,
                moteur = excluded.moteur,
                configuration_json = excluded.configuration_json,
                features_json = excluded.features_json,
                metriques_json = excluded.metriques_json
            """,
            (
                horodatage,
                horodatage,
                moteur,
                json.dumps(MODEL_CONFIG, ensure_ascii=False, sort_keys=True),
                json.dumps(colonnes, ensure_ascii=False),
                json.dumps(metriques, ensure_ascii=False, sort_keys=True),
            ),
        )
    return metriques


def main() -> None:
    parser = argparse.ArgumentParser(description="Entraîne le modèle Quinté.")
    parser.add_argument("--base", type=Path, default=DB_PATH)
    parser.add_argument("--modele", type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    metriques = entrainer_modele(args.base, args.modele)
    print(json.dumps(metriques, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
