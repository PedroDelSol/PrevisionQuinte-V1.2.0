"""Score de classement secondaire, optimisation et backtest Quinté+."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from config import MODEL_CONFIG, RANDOM_STATE
from src.paris import evaluer_paris, resumer_paris


COMPOSANTES_SCORE = (
    "catboost",
    "forme",
    "jockey",
    "entraineur",
    "distance",
    "hippodrome",
    "terrain",
    "poids",
    "regularite",
    "marche",
)

LIBELLES_COMPOSANTES = {
    "catboost": "CatBoost Ranker",
    "forme": "Forme récente",
    "jockey": "Jockey / driver",
    "entraineur": "Entraîneur",
    "distance": "Distance",
    "hippodrome": "Hippodrome",
    "terrain": "Terrain / piste",
    "poids": "Poids",
    "regularite": "Régularité",
    "marche": "Cotes du marché",
}


def coefficients_par_defaut(
    configuration: Mapping[str, Any] | None = None,
) -> dict[str, float]:
    """Retourne une copie complète des coefficients configurés."""
    configuration = configuration or MODEL_CONFIG
    configures = configuration.get("score_secondaire", {}).get(
        "coefficients_defaut",
        {},
    )
    coefficients = {
        nom: max(0.0, float(configures.get(nom, 1.0)))
        for nom in COMPOSANTES_SCORE
    }
    if not any(coefficients.values()):
        coefficients["catboost"] = 1.0
    return coefficients


def normaliser_coefficients(
    coefficients: Mapping[str, float] | None,
    configuration: Mapping[str, Any] | None = None,
) -> dict[str, float]:
    """Complète, borne et ramène les coefficients à une somme de un."""
    valeurs = coefficients_par_defaut(configuration)
    if coefficients is not None:
        for nom in COMPOSANTES_SCORE:
            if nom in coefficients:
                valeurs[nom] = max(0.0, float(coefficients[nom]))
    total = sum(valeurs.values())
    if total <= 0:
        valeurs = {nom: 0.0 for nom in COMPOSANTES_SCORE}
        valeurs["catboost"] = 1.0
        return valeurs
    return {nom: valeur / total for nom, valeur in valeurs.items()}


def _serie_numerique(
    donnees: pd.DataFrame,
    colonne: str,
) -> pd.Series:
    if colonne not in donnees:
        return pd.Series(np.nan, index=donnees.index, dtype=float)
    return pd.to_numeric(donnees[colonne], errors="coerce")


def _normaliser_par_course(
    valeurs: pd.Series,
    groupes: pd.Series,
    inverse: bool = False,
) -> pd.Series:
    """Normalise entre 0 et 1 dans chaque peloton, 1 étant toujours meilleur."""
    valeurs = pd.to_numeric(valeurs, errors="coerce")
    medianes = valeurs.groupby(groupes, sort=False).transform("median")
    completees = valeurs.fillna(medianes)
    minimums = completees.groupby(groupes, sort=False).transform("min")
    maximums = completees.groupby(groupes, sort=False).transform("max")
    amplitudes = maximums - minimums
    score = (completees - minimums) / amplitudes.replace(0, np.nan)
    score = score.fillna(0.5).clip(0, 1)
    return 1 - score if inverse else score


def _moyenne_composantes(
    composantes: Sequence[pd.Series],
    index: pd.Index,
) -> pd.Series:
    if not composantes:
        return pd.Series(0.5, index=index, dtype=float)
    tableau = pd.concat(composantes, axis=1)
    return tableau.mean(axis=1, skipna=True).fillna(0.5).clip(0, 1)


def construire_composantes_score(
    donnees: pd.DataFrame,
    score_catboost: Sequence[float] | pd.Series,
) -> pd.DataFrame:
    """Construit dix scores comparables, exclusivement relatifs à la course."""
    if "course_id" not in donnees:
        raise ValueError("La colonne course_id est requise pour comparer les partants.")
    groupes = donnees["course_id"]
    index = donnees.index

    def positif(colonne: str) -> pd.Series:
        return _normaliser_par_course(
            _serie_numerique(donnees, colonne),
            groupes,
        )

    def negatif(colonne: str) -> pd.Series:
        return _normaliser_par_course(
            _serie_numerique(donnees, colonne),
            groupes,
            inverse=True,
        )

    brut_catboost = pd.Series(score_catboost, index=index, dtype=float)
    resultat = pd.DataFrame(index=index)
    resultat["score_catboost"] = _normaliser_par_course(
        brut_catboost,
        groupes,
    )
    resultat["score_forme"] = _moyenne_composantes(
        [
            positif("performance_normalisee_ponderee"),
            positif("performance_normalisee_recente"),
            positif("taux_top5_recent"),
            positif("forme_musique_top5"),
            negatif("classement_pondere_recent"),
            negatif("forme_musique_moyenne"),
        ],
        index,
    )
    resultat["score_jockey"] = _moyenne_composantes(
        [
            positif("taux_top5_jockey_avant"),
            positif("taux_top5_jockey_hippodrome_avant"),
            positif("taux_top5_couple_cheval_jockey_avant"),
        ],
        index,
    )
    resultat["score_entraineur"] = _moyenne_composantes(
        [
            positif("taux_top5_entraineur_avant"),
            positif("taux_top5_entraineur_hippodrome_avant"),
        ],
        index,
    )
    resultat["score_distance"] = _moyenne_composantes(
        [
            positif("taux_top5_cheval_distance_avant"),
            negatif("ecart_distance_moyenne_recente"),
        ],
        index,
    )
    resultat["score_hippodrome"] = _moyenne_composantes(
        [
            positif("taux_top5_cheval_hippodrome_avant"),
            positif("taux_top5_jockey_hippodrome_avant"),
            positif("taux_top5_entraineur_hippodrome_avant"),
        ],
        index,
    )
    resultat["score_terrain"] = _moyenne_composantes(
        [
            positif("taux_top5_cheval_type_piste_avant"),
            positif("taux_top5_cheval_etat_piste_avant"),
        ],
        index,
    )
    resultat["score_poids"] = _moyenne_composantes(
        [
            negatif("poids_relatif_course"),
            negatif("variation_poids"),
        ],
        index,
    )
    resultat["score_regularite"] = _moyenne_composantes(
        [
            negatif("regularite_classement_recent"),
            negatif("forme_musique_regularite"),
            negatif("taux_disqualification_recent"),
            negatif("forme_musique_disqualification"),
        ],
        index,
    )
    resultat["score_marche"] = _moyenne_composantes(
        [
            positif("probabilite_marche"),
            negatif("rang_cote_relatif"),
            negatif("cote_avant_course"),
        ],
        index,
    )
    return resultat


def appliquer_score_secondaire(
    donnees: pd.DataFrame,
    score_catboost: Sequence[float] | pd.Series,
    coefficients: Mapping[str, float] | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Ajoute les composantes et le score final sans modifier les features ML."""
    poids = normaliser_coefficients(coefficients)
    composantes = construire_composantes_score(donnees, score_catboost)
    score_final = pd.Series(0.0, index=donnees.index)
    for nom in COMPOSANTES_SCORE:
        score_final += composantes[f"score_{nom}"] * poids[nom]
    composantes["score_final"] = score_final.clip(0, 1)
    return composantes, poids


def evaluer_backtest(
    donnees: pd.DataFrame,
    score_catboost: Sequence[float] | pd.Series,
    coefficients: Mapping[str, float] | None = None,
    horizons: Sequence[int] = (5, 7, 8),
) -> dict[str, Any]:
    """Mesure le nombre de vrais Top 5 retrouvés dans les sélections Top K."""
    if donnees.empty:
        return {"nombre_courses": 0, "horizons": {}}
    scores, poids = appliquer_score_secondaire(
        donnees,
        score_catboost,
        coefficients,
    )
    travail = donnees.copy()
    travail["score_final"] = scores["score_final"]
    rang_max = int(MODEL_CONFIG["cibles"]["rang_max_top5"])
    resultats = {int(horizon): [] for horizon in horizons}
    details = []
    for course_id, course in travail.groupby("course_id", sort=False):
        vrais = set(
            course.loc[
                course["classement_final"].between(1, rang_max)
                & course["disqualifie"].fillna(0).eq(0),
                "cheval_id",
            ].astype(int)
        )
        ordonnee = course.sort_values(
            ["score_final", "cote_avant_course"],
            ascending=[False, True],
            kind="stable",
        )
        detail = {"course_id": int(course_id)}
        arrivee = course.loc[
            course["classement_final"].notna()
            & course["disqualifie"].fillna(0).eq(0)
        ].sort_values("classement_final", kind="stable")["numero"]
        detail["paris"] = evaluer_paris(
            ordonnee["numero"].astype(int).tolist(),
            arrivee.astype(int).tolist(),
        )
        for horizon in horizons:
            selection = set(
                ordonnee.head(int(horizon))["cheval_id"].astype(int)
            )
            trouves = len(vrais & selection)
            resultats[int(horizon)].append(trouves)
            detail[f"top{int(horizon)}"] = trouves
        details.append(detail)

    resume_horizons: dict[str, Any] = {}
    for horizon, valeurs in resultats.items():
        tableau = np.asarray(valeurs, dtype=int)
        resume_horizons[str(horizon)] = {
            "moyenne": float(tableau.mean()) if len(tableau) else 0.0,
            "maximum": int(tableau.max()) if len(tableau) else 0,
            "distribution": {
                str(nombre): {
                    "nombre": int(np.sum(tableau == nombre)),
                    "taux": float(np.mean(tableau == nombre)),
                }
                for nombre in range(rang_max + 1)
            },
        }
    return {
        "nombre_courses": len(details),
        "coefficients": poids,
        "horizons": resume_horizons,
        "paris": resumer_paris(detail["paris"] for detail in details),
        "courses": details,
    }


def optimiser_coefficients(
    donnees: pd.DataFrame,
    score_catboost: Sequence[float] | pd.Series,
    nombre_essais: int | None = None,
    random_state: int = RANDOM_STATE,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Recherche des poids sur des courses hors entraînement du modèle."""
    if donnees.empty or donnees["course_id"].nunique() < 1:
        poids = normaliser_coefficients(None)
        return poids, {"nombre_essais": 0, "nombre_courses": 0}

    donnees = donnees.reset_index(drop=True).copy()
    score_catboost = np.asarray(score_catboost, dtype=float)

    config = MODEL_CONFIG.get("score_secondaire", {})
    essais = int(
        nombre_essais
        if nombre_essais is not None
        else config.get("nombre_essais_optimisation", 2000)
    )
    composantes = construire_composantes_score(donnees, score_catboost)
    matrice = composantes[
        [f"score_{nom}" for nom in COMPOSANTES_SCORE]
    ].to_numpy(dtype=float)
    generateur = np.random.default_rng(random_state)
    aleatoires = generateur.dirichlet(
        np.ones(len(COMPOSANTES_SCORE), dtype=float),
        size=max(0, essais),
    )
    minimum_catboost = float(config.get("poids_minimum_catboost", 0.35))
    minimum_catboost = min(max(minimum_catboost, 0.0), 1.0)

    def avec_plancher_catboost(poids: np.ndarray) -> np.ndarray:
        ajustes = np.asarray(poids, dtype=float).copy()
        ajustes[0] = minimum_catboost + (1 - minimum_catboost) * ajustes[0]
        ajustes[1:] *= 1 - minimum_catboost
        return ajustes / ajustes.sum()

    aleatoires = np.asarray(
        [avec_plancher_catboost(poids) for poids in aleatoires],
        dtype=float,
    )
    defaut = np.asarray(
        list(normaliser_coefficients(None).values()),
        dtype=float,
    )
    defaut = avec_plancher_catboost(defaut)
    egalitaire = avec_plancher_catboost(
        np.full(len(COMPOSANTES_SCORE), 1 / len(COMPOSANTES_SCORE))
    )
    catboost_seul = np.zeros(len(COMPOSANTES_SCORE), dtype=float)
    catboost_seul[0] = 1.0
    candidats = [defaut, egalitaire, catboost_seul]
    if len(aleatoires):
        candidats.extend(aleatoires)
    candidats_array = np.asarray(candidats, dtype=float)
    scores = matrice @ candidats_array.T

    rang_max = int(MODEL_CONFIG["cibles"]["rang_max_top5"])
    objectifs = np.zeros(len(candidats_array), dtype=float)
    objectifs_top7 = np.zeros(len(candidats_array), dtype=float)
    nombre_courses = 0
    for _, index_course in donnees.groupby("course_id", sort=False).groups.items():
        index_course = np.asarray(list(index_course), dtype=int)
        course = donnees.iloc[index_course]
        vrais = set(
            course.loc[
                course["classement_final"].between(1, rang_max)
                & course["disqualifie"].fillna(0).eq(0),
                "cheval_id",
            ].astype(int)
        )
        if not vrais:
            continue
        scores_course = scores[index_course]
        cotes = pd.to_numeric(
            course["cote_avant_course"],
            errors="coerce",
        ).fillna(np.inf).to_numpy(dtype=float)
        for candidat in range(len(candidats_array)):
            ordre = np.lexsort((cotes, -scores_course[:, candidat]))
            chevaux = course.iloc[ordre]["cheval_id"].astype(int).to_numpy()
            objectifs[candidat] += len(vrais & set(chevaux[:5]))
            objectifs_top7[candidat] += len(vrais & set(chevaux[:7]))
        nombre_courses += 1

    if nombre_courses == 0:
        poids = normaliser_coefficients(None)
        return poids, {"nombre_essais": len(candidats_array), "nombre_courses": 0}
    objectifs /= nombre_courses
    objectifs_top7 /= nombre_courses
    ecarts_defaut = np.square(candidats_array - defaut).sum(axis=1)
    meilleur = int(
        max(
            range(len(candidats_array)),
            key=lambda index: (
                objectifs[index],
                objectifs_top7[index],
                -ecarts_defaut[index],
            ),
        )
    )
    poids = {
        nom: float(candidats_array[meilleur, index])
        for index, nom in enumerate(COMPOSANTES_SCORE)
    }
    return normaliser_coefficients(poids), {
        "nombre_essais": int(len(candidats_array)),
        "nombre_courses": int(nombre_courses),
        "moyenne_top5": float(objectifs[meilleur]),
        "moyenne_top7": float(objectifs_top7[meilleur]),
    }
