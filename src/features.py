"""Construction de variables disponibles avant le départ de chaque course."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    DB_PATH,
    JOURS_HISTORIQUE_MODELE,
    MODEL_CONFIG,
    NB_COURSES_RECENTES,
)
from database import connexion


CATEGORICAL_COLUMNS = [
    "nom_cheval",
    "nom_jockey",
    "nom_entraineur",
    "hippodrome",
    "discipline",
    "type_depart",
    "etat_piste",
    "sexe",
    "corde",
    "type_piste",
    "categorie_course",
    "oeilleres",
    "deferre",
    "avis_entraineur",
]

NUMERIC_COLUMNS = [
    "distance",
    "allocation",
    "nombre_partants",
    "numero",
    "position_depart",
    "age",
    "poids",
    "cote_avant_course",
    "jours_depuis_derniere_course",
    "nb_courses_recentes",
    "classement_moyen_recent",
    "meilleur_classement_recent",
    "taux_top5_recent",
    "taux_victoire_recent",
    "taux_disqualification_recent",
    "cote_moyenne_recente",
    "distance_moyenne_recente",
    "taux_top5_jockey_avant",
    "taux_top5_entraineur_avant",
    "temperature_c",
    "humidite_pct",
    "precipitation_6h_mm",
    "precipitation_24h_mm",
    "vent_kmh",
    "valeur_handicap",
    "handicap_distance",
    "nombre_courses_carriere",
    "gains_carriere",
    "gains_annee",
    "taux_victoire_carriere",
    "taux_place_carriere",
    "gain_moyen_carriere",
    "forme_musique_moyenne",
    "forme_musique_regularite",
    "forme_musique_progression",
    "forme_musique_top5",
    "forme_musique_disqualification",
    "performance_normalisee_recente",
    "performance_normalisee_ponderee",
    "classement_pondere_recent",
    "regularite_classement_recent",
    "progression_classement_recent",
    "allocation_moyenne_recente",
    "ecart_distance_moyenne_recente",
    "variation_poids",
    "poids_relatif_course",
    "position_depart_relative",
    "probabilite_marche",
    "rang_cote_relatif",
    "niveau_moyen_adversaires",
    "ecart_niveau_adversaires",
    "rang_forme_course",
    "ecart_forme_meilleur_cheval",
    "forme_vs_moyenne_course",
    "gains_vs_moyenne_course",
    "age_vs_moyenne_course",
    "taux_top5_cheval_hippodrome_avant",
    "nb_cheval_hippodrome_avant",
    "taux_top5_cheval_distance_avant",
    "nb_cheval_distance_avant",
    "taux_top5_cheval_type_piste_avant",
    "nb_cheval_type_piste_avant",
    "taux_top5_cheval_etat_piste_avant",
    "nb_cheval_etat_piste_avant",
    "taux_top5_jockey_hippodrome_avant",
    "nb_jockey_hippodrome_avant",
    "taux_top5_couple_cheval_jockey_avant",
    "nb_couple_cheval_jockey_avant",
    "taux_top5_entraineur_hippodrome_avant",
    "nb_entraineur_hippodrome_avant",
    "nb_courses_fenetre",
    "vitesse_relative_moyenne_recente",
    "changement_equipement",
    "changement_jockey",
    "engagement",
    "supplement",
    "taux_donnees_disponibles",
    # Variables ajoutées en V1.3 (voir NOUVELLES_FEATURES ci-dessous).
    "taux_top5_jockey_recent",
    "nb_jockey_recent",
    "taux_top5_entraineur_recent",
    "nb_entraineur_recent",
    "taux_top5_corde_hippodrome_avant",
    "nb_corde_hippodrome_avant",
    "deferre_4",
    "premier_deferre_4",
    "premieres_oeilleres",
    "variation_valeur_handicap",
    "est_quinte",
]

# Groupes de variables ajoutés en V1.3, évalués un par un face aux cotes par
# src/evaluation_variables.py.
NOUVELLES_FEATURES = {
    "Jockey / entraîneur récents": [
        "taux_top5_jockey_recent",
        "nb_jockey_recent",
        "taux_top5_entraineur_recent",
        "nb_entraineur_recent",
    ],
    "Corde × hippodrome": [
        "taux_top5_corde_hippodrome_avant",
        "nb_corde_hippodrome_avant",
    ],
    "Ferrure et œillères": [
        "deferre_4",
        "premier_deferre_4",
        "premieres_oeilleres",
    ],
    "Variation de valeur handicap": [
        "variation_valeur_handicap",
    ],
}

FEATURE_COLUMNS = CATEGORICAL_COLUMNS + NUMERIC_COLUMNS

QUALITY_COLUMNS = [
    "musique",
    "valeur_handicap",
    "nombre_courses_carriere",
    "gains_carriere",
    "poids",
    "position_depart",
    "cote_avant_course",
    "oeilleres",
    "deferre",
    "temperature_c",
    "precipitation_24h_mm",
]


def charger_participations(db_path: Path | str = DB_PATH) -> pd.DataFrame:
    """Charge une vue dénormalisée des courses et de leurs partants."""
    requete = """
        SELECT
            p.id AS participation_id,
            c.id AS course_id,
            c.code_source,
            c.date_course,
            c.heure_depart,
            h.nom AS hippodrome,
            c.discipline,
            c.distance,
            c.type_depart,
            c.allocation,
            c.etat_piste,
            c.nombre_partants,
            c.corde,
            c.type_piste,
            c.categorie AS categorie_course,
            c.est_quinte,
            ch.id AS cheval_id,
            ch.nom AS nom_cheval,
            ch.sexe,
            j.id AS jockey_id,
            j.nom AS nom_jockey,
            e.id AS entraineur_id,
            e.nom AS nom_entraineur,
            p.numero,
            p.position_depart,
            p.age,
            p.poids,
            p.cote_avant_course,
            p.classement_final,
            p.temps_course,
            p.reduction_km,
            p.disqualifie,
            p.gain,
            p.musique,
            p.valeur_handicap,
            p.handicap_distance,
            p.nombre_courses_carriere,
            p.nombre_victoires_carriere,
            p.nombre_places_carriere,
            p.gains_carriere,
            p.gains_annee,
            p.oeilleres,
            p.deferre,
            p.avis_entraineur,
            p.changement_jockey,
            p.cote_reference,
            p.evolution_cote,
            p.engagement,
            p.supplement,
            m.temperature_c,
            m.humidite_pct,
            m.precipitation_6h_mm,
            m.precipitation_24h_mm,
            m.vent_kmh,
            CASE WHEN EXISTS (
                SELECT 1
                FROM participations resultat
                WHERE resultat.course_id = c.id
                  AND resultat.classement_final IS NOT NULL
            ) THEN 1 ELSE 0 END AS course_terminee
        FROM participations p
        JOIN courses c ON c.id = p.course_id
        JOIN hippodromes h ON h.id = c.hippodrome_id
        JOIN chevaux ch ON ch.id = p.cheval_id
        LEFT JOIN jockeys j ON j.id = p.jockey_id
        LEFT JOIN entraineurs e ON e.id = p.entraineur_id
        LEFT JOIN meteo_courses m ON m.course_id = c.id
        ORDER BY c.date_course, c.id, p.numero
    """
    with connexion(db_path) as conn:
        donnees = pd.read_sql_query(requete, conn)
    donnees["date_course"] = pd.to_datetime(donnees["date_course"])
    return donnees


def _rolling_avant(
    donnees: pd.DataFrame,
    colonne: str,
    fonction: str,
) -> pd.Series:
    # Version vectorisée (rolling groupé de pandas) : même résultat que
    # serie.shift(1).rolling(...) cheval par cheval, mais beaucoup plus rapide
    # quand toutes les courses PMU sont importées.
    cheval = donnees["cheval_id"]
    decale = donnees.groupby(cheval, sort=False)[colonne].shift(1)
    historique = decale.groupby(cheval, sort=False).rolling(
        NB_COURSES_RECENTES, min_periods=1
    )
    resultat = getattr(historique, fonction)()
    return resultat.reset_index(level=0, drop=True).reindex(donnees.index)


def _statistiques_entite_avant_course(
    donnees: pd.DataFrame,
    colonnes_entite: str | list[str],
) -> tuple[pd.Series, pd.Series]:
    """Calcule taux et effectif antérieurs sans utiliser la course courante."""
    colonnes = (
        [colonnes_entite]
        if isinstance(colonnes_entite, str)
        else list(colonnes_entite)
    )
    resume = (
        donnees.groupby(
            [*colonnes, "course_id", "date_course"],
            as_index=False,
            dropna=False,
        )["top5_observe"]
        .mean()
        .sort_values([*colonnes, "date_course", "course_id"])
    )
    resultat_present = resume["top5_observe"].notna().astype(int)
    somme = resume["top5_observe"].fillna(0)
    groupes = [resume[colonne] for colonne in colonnes]
    resume["somme_avant"] = somme.groupby(groupes, sort=False).cumsum() - somme
    resume["nombre_avant"] = (
        resultat_present.groupby(groupes, sort=False).cumsum()
        - resultat_present
    )
    resume["taux_avant"] = resume["somme_avant"] / resume["nombre_avant"].replace(0, np.nan)
    index_colonnes = [*colonnes, "course_id"]
    index = pd.MultiIndex.from_frame(donnees[index_colonnes])
    taux = resume.set_index(index_colonnes)["taux_avant"].reindex(index)
    nombres = resume.set_index(index_colonnes)["nombre_avant"].reindex(index)
    return (
        pd.Series(taux.to_numpy(), index=donnees.index),
        pd.Series(nombres.to_numpy(), index=donnees.index),
    )


def _tendance_rolling_avant(serie: pd.Series) -> pd.Series:
    """Mesure une amélioration des rangs sur les sorties antérieures."""
    def tendance(valeurs: np.ndarray) -> float:
        propres = valeurs[np.isfinite(valeurs)]
        nombre = len(propres)
        if nombre < 2:
            return np.nan
        # Pente des moindres carrés, comme np.polyfit(x, y, 1)[0], en
        # forme fermée (bien plus rapide sur des dizaines de milliers de lignes).
        x = np.arange(nombre, dtype=float)
        x -= x.mean()
        return float(-(x @ (propres - propres.mean())) / (x @ x))

    return serie.shift(1).rolling(
        NB_COURSES_RECENTES,
        min_periods=2,
    ).apply(tendance, raw=True)


def _forme_ponderee_avant(
    donnees: pd.DataFrame,
) -> tuple[pd.Series, pd.Series]:
    """Pondère les sorties antérieures selon leur ancienneté réelle.

    Moyenne des NB_COURSES_RECENTES sorties précédentes du cheval, pondérée
    par exp(-jours / decroissance). Calcul vectorisé par décalage (une passe
    par sortie antérieure) au lieu d'une boucle ligne à ligne.
    """
    decroissance = float(
        MODEL_CONFIG["historique"].get("decroissance_forme_jours", 60)
    )
    groupes = donnees.groupby("cheval_id", sort=False)
    dates = donnees["date_course"]
    sommes = {"performance_normalisee": 0.0, "rang_observe": 0.0}
    poids_totaux = {"performance_normalisee": 0.0, "rang_observe": 0.0}
    for decalage in range(1, NB_COURSES_RECENTES + 1):
        date_passee = groupes["date_course"].shift(decalage)
        jours = (dates - date_passee).dt.total_seconds().to_numpy() / 86400
        poids = np.exp(-np.maximum(jours, 0) / decroissance)
        for colonne in sommes:
            valeurs = groupes[colonne].shift(decalage).to_numpy(dtype=float)
            valides = np.isfinite(valeurs) & np.isfinite(poids)
            sommes[colonne] = sommes[colonne] + np.where(valides, poids * valeurs, 0.0)
            poids_totaux[colonne] = poids_totaux[colonne] + np.where(valides, poids, 0.0)
    resultats = []
    for colonne in ("performance_normalisee", "rang_observe"):
        total = np.asarray(poids_totaux[colonne], dtype=float)
        moyenne = np.where(total > 0, sommes[colonne] / np.where(total > 0, total, 1), np.nan)
        resultats.append(pd.Series(moyenne, index=donnees.index, dtype=float))
    return resultats[0], resultats[1]


COLONNES_MUSIQUE = (
    "forme_musique_moyenne",
    "forme_musique_regularite",
    "forme_musique_progression",
    "forme_musique_top5",
    "forme_musique_disqualification",
)
_MOTIF_MUSIQUE = re.compile(r"(?i)(\d+|D|A|T|R)[a-z]")
_LETTRES_INCIDENT = {"D", "A", "T", "R"}


def _poids_musique(nombre: int) -> np.ndarray:
    poids_configures = np.asarray(
        MODEL_CONFIG["historique"].get(
            "poids_musique_recente",
            [0.30, 0.24, 0.18, 0.13, 0.09, 0.06],
        ),
        dtype=float,
    )
    if len(poids_configures) < nombre:
        facteur = poids_configures[-1] if len(poids_configures) else 1.0
        complement = facteur * np.power(
            0.7,
            np.arange(1, nombre - len(poids_configures) + 1),
        )
        poids_configures = np.concatenate([poids_configures, complement])
    poids = poids_configures[:nombre]
    return poids / poids.sum() if poids.sum() > 0 else np.ones(nombre) / nombre


def _analyser_musique_valeurs(
    musique: object,
    nombre_partants: object,
) -> tuple[float, float, float, float, float]:
    """Indicateurs de la musique PMU, dans l'ordre de COLONNES_MUSIQUE."""
    texte = str(musique or "")
    tokens = _MOTIF_MUSIQUE.findall(texte)[:NB_COURSES_RECENTES]
    if not tokens:
        return (np.nan, np.nan, np.nan, np.nan, np.nan)
    rangs_numeriques = [
        float(token) for token in tokens if token.isdigit() and float(token) > 0
    ]
    taille_lot = (
        float(nombre_partants)
        if pd.notna(nombre_partants)
        else max(rangs_numeriques, default=1.0)
    )
    rangs_liste: list[float] = []
    disqualifications_liste: list[float] = []
    for token in tokens:
        if token.upper() in _LETTRES_INCIDENT:
            rangs_liste.append(taille_lot + 1)
            disqualifications_liste.append(1.0)
        else:
            rang = float(token)
            rangs_liste.append(taille_lot if rang == 0 else rang)
            disqualifications_liste.append(0.0)
    rangs = np.asarray(rangs_liste, dtype=float)
    disqualifications = np.asarray(disqualifications_liste, dtype=float)
    nombre = len(rangs)
    poids = _poids_musique(nombre)
    rang_moyen = float(poids @ rangs)
    if nombre >= 2:
        # Pente des moindres carrés (équivalent de np.polyfit(x, rangs, 1)[0]).
        x = np.arange(nombre, dtype=float)
        x -= x.mean()
        progression = float((x @ (rangs - rangs.mean())) / (x @ x))
        regularite = float(np.sqrt(poids @ ((rangs - rang_moyen) ** 2)))
    else:
        progression = np.nan
        regularite = 0.0
    top5 = float(poids @ (rangs <= int(MODEL_CONFIG["cibles"]["rang_max_top5"])))
    return (
        rang_moyen,
        regularite,
        progression,
        top5,
        float(poids @ disqualifications),
    )


def _analyser_musique(musique: object, nombre_partants: object) -> pd.Series:
    """Transforme la musique PMU pré-course en indicateurs numériques."""
    return pd.Series(
        dict(zip(COLONNES_MUSIQUE, _analyser_musique_valeurs(musique, nombre_partants)))
    )


def _compter_courses_fenetre(donnees: pd.DataFrame, jours: int) -> pd.Series:
    """Compte les courses antérieures du cheval sur une fenêtre glissante."""
    resultat = pd.Series(0.0, index=donnees.index)
    for _, groupe in donnees.groupby("cheval_id", sort=False):
        dates = groupe["date_course"].to_numpy(dtype="datetime64[ns]")
        fenetre = np.timedelta64(int(jours), "D")
        comptes = []
        for jour in dates:
            fin = np.searchsorted(dates, jour, side="left")
            debut = np.searchsorted(dates, jour - fenetre, side="left")
            comptes.append(float(fin - debut))
        resultat.loc[groupe.index] = comptes
    return resultat


def _taux_entite_fenetre(
    donnees: pd.DataFrame,
    cle: str,
    jours: int,
) -> tuple[pd.Series, pd.Series]:
    """Taux de Top 5 d'une entité sur les ``jours`` précédant la course.

    Seules les courses des jours strictement antérieurs comptent : une course
    du même jour, même plus tôt, n'est pas prise en compte.
    """
    resume = (
        donnees.groupby([cle, "course_id", "date_course"], as_index=False)[
            "top5_observe"
        ]
        .agg(["sum", "count"])
        .reset_index()
        .sort_values([cle, "date_course"])
    )
    taux = pd.Series(np.nan, index=resume.index, dtype=float)
    nombres = pd.Series(0.0, index=resume.index, dtype=float)
    fenetre = np.timedelta64(int(jours), "D")
    for _, groupe in resume.groupby(cle, sort=False):
        dates = groupe["date_course"].to_numpy(dtype="datetime64[ns]")
        sommes = np.concatenate([[0.0], np.cumsum(groupe["sum"].to_numpy(float))])
        comptes = np.concatenate([[0.0], np.cumsum(groupe["count"].to_numpy(float))])
        fins = np.searchsorted(dates, dates, side="left")
        debuts = np.searchsorted(dates, dates - fenetre, side="left")
        total = comptes[fins] - comptes[debuts]
        succes = sommes[fins] - sommes[debuts]
        nombres.loc[groupe.index] = total
        taux.loc[groupe.index] = np.where(total > 0, succes / np.maximum(total, 1), np.nan)
    resume["taux"] = taux
    resume["nombre"] = nombres
    index = pd.MultiIndex.from_frame(donnees[[cle, "course_id"]])
    indexe = resume.set_index([cle, "course_id"])
    return (
        pd.Series(indexe["taux"].reindex(index).to_numpy(), index=donnees.index),
        pd.Series(indexe["nombre"].reindex(index).to_numpy(), index=donnees.index),
    )


def construire_features(
    db_path: Path | str = DB_PATH,
) -> pd.DataFrame:
    """Retourne une ligne par partant, avec uniquement l'historique antérieur."""
    donnees = charger_participations(db_path)
    if donnees.empty:
        return donnees

    donnees = donnees.sort_values(
        ["date_course", "course_id", "numero"], kind="stable"
    ).reset_index(drop=True)
    terminee = donnees["course_terminee"].eq(1)
    disqualifiee = donnees["disqualifie"].eq(1)

    # Cote du marché connue AVANT le départ. Pour une course terminée, la
    # « cote directe » PMU est la cote finale, publiée après la fermeture des
    # paris : l'utiliser à l'entraînement donnait au modèle une information
    # qu'il n'a jamais au moment du pronostic. On prend donc la cote de
    # référence (instantané PMU environ 30 minutes avant le départ). Pour une
    # course à venir, on prend la dernière cote disponible.
    donnees["cote_finale"] = donnees["cote_avant_course"].where(terminee)
    donnees["cote_avant_course"] = donnees["cote_reference"].where(
        terminee,
        donnees["cote_avant_course"].fillna(donnees["cote_reference"]),
    )

    taille_lot_secours = pd.to_numeric(
        donnees["nombre_partants"], errors="coerce"
    ).median()
    donnees["rang_observe"] = donnees["classement_final"].astype(float)
    donnees.loc[terminee & disqualifiee, "rang_observe"] = (
        donnees.loc[terminee & disqualifiee, "nombre_partants"].fillna(
            taille_lot_secours
        )
        + 1
    )
    donnees.loc[~terminee, "rang_observe"] = np.nan
    rang_max_top5 = int(MODEL_CONFIG["cibles"]["rang_max_top5"])
    rang_victoire = int(MODEL_CONFIG["cibles"]["rang_victoire"])
    donnees["top5_observe"] = np.where(
        terminee,
        (
            (donnees["classement_final"] <= rang_max_top5)
            & ~disqualifiee
        ).astype(float),
        np.nan,
    )
    donnees["victoire_observee"] = np.where(
        terminee,
        (donnees["classement_final"] == rang_victoire).astype(float),
        np.nan,
    )
    donnees["disqualification_observee"] = np.where(
        terminee, disqualifiee.astype(float), np.nan
    )
    nombre_partants_valide = pd.to_numeric(
        donnees["nombre_partants"], errors="coerce"
    ).clip(lower=2)
    donnees["performance_normalisee"] = (
        1
        - (donnees["rang_observe"] - 1)
        / (nombre_partants_valide - 1)
    ).clip(lower=0, upper=1)

    date_precedente = donnees.groupby("cheval_id", sort=False)["date_course"].shift(1)
    donnees["jours_depuis_derniere_course"] = (
        donnees["date_course"] - date_precedente
    ).dt.days
    donnees["nb_courses_recentes"] = _rolling_avant(
        donnees, "rang_observe", "count"
    )
    donnees["classement_moyen_recent"] = _rolling_avant(
        donnees, "rang_observe", "mean"
    )
    donnees["meilleur_classement_recent"] = _rolling_avant(
        donnees, "rang_observe", "min"
    )
    donnees["taux_top5_recent"] = _rolling_avant(
        donnees, "top5_observe", "mean"
    )
    donnees["taux_victoire_recent"] = _rolling_avant(
        donnees, "victoire_observee", "mean"
    )
    donnees["taux_disqualification_recent"] = _rolling_avant(
        donnees, "disqualification_observee", "mean"
    )
    donnees["performance_normalisee_recente"] = _rolling_avant(
        donnees, "performance_normalisee", "mean"
    )
    (
        donnees["performance_normalisee_ponderee"],
        donnees["classement_pondere_recent"],
    ) = _forme_ponderee_avant(donnees)
    donnees["regularite_classement_recent"] = _rolling_avant(
        donnees, "rang_observe", "std"
    )
    donnees["progression_classement_recent"] = donnees.groupby(
        "cheval_id", sort=False
    )["rang_observe"].transform(_tendance_rolling_avant)

    donnees["cote_historique"] = donnees["cote_avant_course"].where(terminee)
    donnees["distance_historique"] = donnees["distance"].where(terminee)
    donnees["allocation_historique"] = donnees["allocation"].where(terminee)
    donnees["cote_moyenne_recente"] = _rolling_avant(
        donnees, "cote_historique", "mean"
    )
    donnees["distance_moyenne_recente"] = _rolling_avant(
        donnees, "distance_historique", "mean"
    )
    donnees["allocation_moyenne_recente"] = _rolling_avant(
        donnees, "allocation_historique", "mean"
    )
    donnees["ecart_distance_moyenne_recente"] = (
        donnees["distance"] - donnees["distance_moyenne_recente"]
    ).abs()

    # Une seule analyse par couple (musique, partants) distinct, puis une
    # construction en bloc : bien plus rapide qu'un apply ligne à ligne.
    cles_musique = list(
        zip(donnees["musique"].tolist(), donnees["nombre_partants"].tolist())
    )
    analyses = {
        cle: _analyser_musique_valeurs(*cle) for cle in dict.fromkeys(cles_musique)
    }
    colonnes_musique = list(COLONNES_MUSIQUE)
    musique = pd.DataFrame(
        np.asarray([analyses[cle] for cle in cles_musique], dtype=float),
        columns=colonnes_musique,
        index=donnees.index,
    )
    donnees[colonnes_musique] = musique

    courses_carriere = pd.to_numeric(
        donnees["nombre_courses_carriere"], errors="coerce"
    ).replace(0, np.nan)
    victoires_carriere = pd.to_numeric(
        donnees["nombre_victoires_carriere"], errors="coerce"
    )
    places_carriere = pd.to_numeric(
        donnees["nombre_places_carriere"], errors="coerce"
    )
    gains_carriere = pd.to_numeric(donnees["gains_carriere"], errors="coerce")
    donnees["taux_victoire_carriere"] = victoires_carriere / courses_carriere
    donnees["taux_place_carriere"] = places_carriere / courses_carriere
    donnees["gain_moyen_carriere"] = gains_carriere / courses_carriere
    donnees["niveau_moyen_adversaires"] = donnees.groupby(
        "course_id", sort=False
    )["taux_place_carriere"].transform("mean")
    donnees["ecart_niveau_adversaires"] = (
        donnees["taux_place_carriere"]
        - donnees["niveau_moyen_adversaires"]
    )
    forme_reference = donnees["performance_normalisee_ponderee"].fillna(
        donnees["performance_normalisee_recente"]
    )
    donnees["rang_forme_course"] = forme_reference.groupby(
        donnees["course_id"], sort=False
    ).rank(method="average", ascending=False)
    meilleure_forme = forme_reference.groupby(
        donnees["course_id"], sort=False
    ).transform("max")
    forme_moyenne = forme_reference.groupby(
        donnees["course_id"], sort=False
    ).transform("mean")
    donnees["ecart_forme_meilleur_cheval"] = meilleure_forme - forme_reference
    donnees["forme_vs_moyenne_course"] = forme_reference - forme_moyenne
    donnees["gains_vs_moyenne_course"] = gains_carriere - gains_carriere.groupby(
        donnees["course_id"], sort=False
    ).transform("mean")
    age_numerique = pd.to_numeric(donnees["age"], errors="coerce")
    donnees["age_vs_moyenne_course"] = age_numerique - age_numerique.groupby(
        donnees["course_id"], sort=False
    ).transform("mean")

    poids_precedent = donnees.groupby("cheval_id", sort=False)["poids"].shift(1)
    donnees["variation_poids"] = donnees["poids"] - poids_precedent
    donnees["poids_relatif_course"] = donnees["poids"] - donnees.groupby(
        "course_id", sort=False
    )["poids"].transform("mean")
    donnees["position_depart_relative"] = (
        pd.to_numeric(donnees["position_depart"], errors="coerce") - 1
    ) / (nombre_partants_valide - 1)

    inverse_cote = 1 / pd.to_numeric(
        donnees["cote_avant_course"], errors="coerce"
    ).where(lambda serie: serie > 0)
    somme_inverse = inverse_cote.groupby(donnees["course_id"]).transform("sum")
    donnees["probabilite_marche"] = inverse_cote / somme_inverse.replace(0, np.nan)
    donnees["rang_cote_relatif"] = donnees.groupby(
        "course_id", sort=False
    )["cote_avant_course"].rank(method="average", pct=True)

    equipement = (
        donnees["oeilleres"].fillna("Inconnu").astype(str)
        + "|"
        + donnees["deferre"].fillna("Inconnu").astype(str)
    )
    equipement_precedent = equipement.groupby(donnees["cheval_id"]).shift(1)
    donnees["changement_equipement"] = (
        equipement.ne(equipement_precedent).astype(float)
    ).where(equipement_precedent.notna())
    donnees["nb_courses_fenetre"] = _compter_courses_fenetre(
        donnees, JOURS_HISTORIQUE_MODELE
    )

    vitesse = pd.to_numeric(donnees["distance"], errors="coerce") / pd.to_numeric(
        donnees["temps_course"], errors="coerce"
    ).replace(0, np.nan)
    vitesse = vitesse.where(terminee)
    vitesse_mediane_course = vitesse.groupby(donnees["course_id"]).transform(
        "median"
    )
    donnees["vitesse_relative_historique"] = (
        vitesse / vitesse_mediane_course.replace(0, np.nan)
    )
    donnees["vitesse_relative_moyenne_recente"] = _rolling_avant(
        donnees, "vitesse_relative_historique", "mean"
    )

    statistiques = {
        "jockey": ("jockey_id", "taux_top5_jockey_avant", None),
        "entraineur": (
            "entraineur_id",
            "taux_top5_entraineur_avant",
            None,
        ),
        "cheval_hippodrome": (
            ["cheval_id", "hippodrome"],
            "taux_top5_cheval_hippodrome_avant",
            "nb_cheval_hippodrome_avant",
        ),
        "cheval_distance": (
            ["cheval_id", "distance"],
            "taux_top5_cheval_distance_avant",
            "nb_cheval_distance_avant",
        ),
        "cheval_type_piste": (
            ["cheval_id", "type_piste"],
            "taux_top5_cheval_type_piste_avant",
            "nb_cheval_type_piste_avant",
        ),
        "cheval_etat_piste": (
            ["cheval_id", "etat_piste"],
            "taux_top5_cheval_etat_piste_avant",
            "nb_cheval_etat_piste_avant",
        ),
        "jockey_hippodrome": (
            ["jockey_id", "hippodrome"],
            "taux_top5_jockey_hippodrome_avant",
            "nb_jockey_hippodrome_avant",
        ),
        "couple_cheval_jockey": (
            ["cheval_id", "jockey_id"],
            "taux_top5_couple_cheval_jockey_avant",
            "nb_couple_cheval_jockey_avant",
        ),
        "entraineur_hippodrome": (
            ["entraineur_id", "hippodrome"],
            "taux_top5_entraineur_hippodrome_avant",
            "nb_entraineur_hippodrome_avant",
        ),
    }
    for _, (cles, colonne_taux, colonne_nombre) in statistiques.items():
        taux, nombres = _statistiques_entite_avant_course(donnees, cles)
        donnees[colonne_taux] = taux
        if colonne_nombre:
            donnees[colonne_nombre] = nombres

    # --- Variables V1.3 -------------------------------------------------
    jours_forme_entites = int(
        MODEL_CONFIG["historique"].get("jours_forme_jockey_entraineur", 60)
    )
    for entite, prefixe in (("jockey_id", "jockey"), ("entraineur_id", "entraineur")):
        taux, nombres = _taux_entite_fenetre(
            donnees.assign(**{entite: donnees[entite].fillna(-1)}),
            entite,
            jours_forme_entites,
        )
        donnees[f"taux_top5_{prefixe}_recent"] = taux.where(donnees[entite].notna())
        donnees[f"nb_{prefixe}_recent"] = nombres.where(donnees[entite].notna())

    # Effet de la place au départ, propre à l'hippodrome, à la discipline et
    # à la distance : taux de Top 5 historique des partants partis du même
    # tiers de la corde (intérieur, milieu, extérieur), toutes courses
    # antérieures confondues.
    position = pd.to_numeric(donnees["position_depart"], errors="coerce").fillna(
        pd.to_numeric(donnees["numero"], errors="coerce")
    )
    relative = (position - 1) / (nombre_partants_valide - 1)
    donnees["tiers_corde"] = pd.cut(
        relative.clip(0, 1),
        bins=[-0.01, 1 / 3, 2 / 3, 1.0],
        labels=["interieur", "milieu", "exterieur"],
    ).astype(str)
    donnees["tranche_distance"] = (
        pd.to_numeric(donnees["distance"], errors="coerce") / 200
    ).round().mul(200)
    (
        donnees["taux_top5_corde_hippodrome_avant"],
        donnees["nb_corde_hippodrome_avant"],
    ) = _statistiques_entite_avant_course(
        donnees,
        ["hippodrome", "discipline", "tranche_distance", "tiers_corde"],
    )

    # Ferrure et œillères : « D4 » = déferré des quatre pieds (trot). Les
    # « premières » fois ne sont connues que si la sortie précédente du
    # cheval est dans la base ; sinon la valeur reste vide.
    deferre = donnees["deferre"].fillna("").astype(str)
    donnees["deferre_4"] = deferre.eq("DEFERRE_ANTERIEURS_POSTERIEURS").astype(float)
    precedent_d4 = donnees.groupby("cheval_id", sort=False)["deferre_4"].shift(1)
    donnees["premier_deferre_4"] = (
        (donnees["deferre_4"].eq(1) & precedent_d4.eq(0)).astype(float)
    ).where(precedent_d4.notna())
    avec_oeilleres = (
        donnees["oeilleres"].fillna("SANS_OEILLERES").astype(str).ne("SANS_OEILLERES")
    ).astype(float)
    precedent_oeilleres = avec_oeilleres.groupby(donnees["cheval_id"]).shift(1)
    donnees["premieres_oeilleres"] = (
        (avec_oeilleres.eq(1) & precedent_oeilleres.eq(0)).astype(float)
    ).where(precedent_oeilleres.notna())

    valeur = pd.to_numeric(donnees["valeur_handicap"], errors="coerce")
    donnees["variation_valeur_handicap"] = valeur - valeur.groupby(
        donnees["cheval_id"], sort=False
    ).shift(1)

    donnees["taux_donnees_disponibles"] = donnees[QUALITY_COLUMNS].notna().mean(
        axis=1
    )

    for colonne in CATEGORICAL_COLUMNS:
        donnees[colonne] = donnees[colonne].fillna("Inconnu").astype(str)
    for colonne in NUMERIC_COLUMNS:
        donnees[colonne] = pd.to_numeric(donnees[colonne], errors="coerce")

    donnees = donnees.copy()
    donnees["cible_top5"] = donnees["top5_observe"]
    donnees["cible_victoire"] = donnees["victoire_observee"]
    return donnees


if __name__ == "__main__":
    frame = construire_features()
    print(
        frame[
            [
                "date_course",
                "nom_cheval",
                "classement_moyen_recent",
                "cible_top5",
            ]
        ].tail(15)
    )
