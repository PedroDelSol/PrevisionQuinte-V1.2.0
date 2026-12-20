"""Catalogue pédagogique des features et contributions locales du modèle."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any, Literal

import numpy as np
import pandas as pd

from config import (
    JOURS_HISTORIQUE_MODELE,
    MODEL_CONFIG,
    NB_COURSES_RECENTES,
)
from src.features import (
    CATEGORICAL_COLUMNS,
    FEATURE_COLUMNS,
    QUALITY_COLUMNS,
)


def _definition(
    categorie: str,
    nom: str,
    formule: str,
    source: str,
    interpretation: str,
    sens: str = "contextuel",
) -> dict[str, str]:
    return {
        "categorie": categorie,
        "nom": nom,
        "formule": formule,
        "source": source,
        "interpretation": interpretation,
        "sens": sens,
    }


def _definitions(configuration: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    nombre_recent = int(configuration["historique"]["courses_recentes"])
    jours = int(configuration["historique"]["jours_entrainement"])
    decroissance = int(
        configuration["historique"].get("decroissance_forme_jours", 60)
    )
    rang_top5 = int(configuration["cibles"]["rang_max_top5"])
    direct = "Valeur pré-course lue dans le flux source, sans transformation."
    historique = (
        f"Calcul sur les {nombre_recent} résultats antérieurs au maximum ; "
        "la course courante est exclue par shift(1)."
    )
    definitions: dict[str, dict[str, str]] = {}

    identite = {
        "nom_cheval": ("Cheval", "Identifiant du partant"),
        "nom_jockey": ("Jockey / driver", "Professionnel associé au partant"),
        "nom_entraineur": ("Entraîneur", "Entraîneur déclaré"),
        "sexe": ("Sexe", "Sexe du cheval"),
    }
    for feature, (nom, interpretation) in identite.items():
        definitions[feature] = _definition(
            "Identité",
            nom,
            direct,
            "PMU · participants",
            interpretation,
        )

    course = {
        "hippodrome": ("Hippodrome", "Contexte géographique de la course"),
        "discipline": ("Discipline", "Plat, trot ou obstacle"),
        "type_depart": ("Mode de départ", "Autostart, volté, stalles…"),
        "etat_piste": ("État de la piste", "État annoncé avant le départ"),
        "corde": ("Corde", "Sens ou côté de la piste"),
        "type_piste": ("Type de piste", "Surface déclarée"),
        "categorie_course": ("Catégorie", "Niveau réglementaire de la course"),
        "distance": ("Distance", "Distance officielle en mètres"),
        "allocation": ("Allocation", "Montant total de la course"),
        "nombre_partants": ("Nombre de partants", "Taille du lot"),
        "numero": ("Numéro PMU", "Numéro officiel du partant"),
        "position_depart": ("Position au départ", "Corde ou position initiale"),
        "age": ("Âge", "Âge déclaré du cheval"),
    }
    for feature, (nom, interpretation) in course.items():
        definitions[feature] = _definition(
            "Course & profil",
            nom,
            direct,
            "PMU · programme et participants",
            interpretation,
        )

    forme = {
        "jours_depuis_derniere_course": (
            "Jours depuis la dernière sortie",
            "date_course − date_sortie_précédente",
            "Une valeur élevée traduit davantage de fraîcheur ou d'absence.",
        ),
        "nb_courses_recentes": (
            "Sorties récentes disponibles",
            f"nombre de résultats disponibles parmi les {nombre_recent} sorties antérieures",
            "Indique la profondeur réelle de l'historique récent.",
        ),
        "classement_moyen_recent": (
            "Classement moyen récent",
            f"moyenne(rang des {nombre_recent} sorties antérieures)",
            "Plus faible signifie généralement une meilleure forme.",
        ),
        "meilleur_classement_recent": (
            "Meilleur classement récent",
            f"min(rang des {nombre_recent} sorties antérieures)",
            "Meilleure performance brute de la fenêtre.",
        ),
        "taux_top5_recent": (
            "Taux de Top 5 récent",
            f"Σ 1[rang ≤ {rang_top5}] / sorties antérieures disponibles",
            "Fréquence récente de présence dans le Top 5.",
        ),
        "taux_victoire_recent": (
            "Taux de victoire récent",
            "Σ 1[rang = rang_victoire] / sorties antérieures disponibles",
            "Fréquence récente de victoires.",
        ),
        "taux_disqualification_recent": (
            "Taux de faute récent",
            "Σ 1[disqualifié] / sorties antérieures disponibles",
            "Mesure la fiabilité récente.",
        ),
        "cote_moyenne_recente": (
            "Cote moyenne récente",
            f"moyenne(cote pré-course des {nombre_recent} sorties antérieures)",
            "Niveau d'attente moyen du marché sur les sorties passées.",
        ),
        "distance_moyenne_recente": (
            "Distance moyenne récente",
            f"moyenne(distance des {nombre_recent} sorties antérieures)",
            "Distance de référence récente.",
        ),
        "performance_normalisee_recente": (
            "Performance normalisée récente",
            (
                f"moyenne(clip(1 − (rang−1)/(partants−1), 0, 1)) "
                f"sur {nombre_recent} sorties"
            ),
            "Compare les rangs malgré des tailles de peloton différentes.",
        ),
        "performance_normalisee_ponderee": (
            "Forme récente pondérée",
            (
                "Σ(performance_normalisée × exp(−jours/"
                f"{decroissance})) / Σ poids"
            ),
            "Donne davantage d'influence aux sorties les plus récentes.",
        ),
        "classement_pondere_recent": (
            "Classement récent pondéré",
            f"Σ(rang × exp(−jours/{decroissance})) / Σ poids",
            "Rang moyen où l'influence décroît avec l'ancienneté.",
        ),
        "regularite_classement_recent": (
            "Régularité des classements",
            f"écart_type(rang des {nombre_recent} sorties antérieures)",
            "Une dispersion faible traduit davantage de régularité.",
        ),
        "progression_classement_recent": (
            "Progression récente",
            f"− pente_linéaire(rang des {nombre_recent} sorties antérieures)",
            "Une valeur positive correspond à une amélioration des rangs.",
        ),
        "allocation_moyenne_recente": (
            "Allocation moyenne récente",
            f"moyenne(allocation des {nombre_recent} sorties antérieures)",
            "Approximation du niveau d'opposition récemment rencontré.",
        ),
        "ecart_distance_moyenne_recente": (
            "Écart à la distance habituelle",
            "|distance actuelle − distance moyenne récente|",
            "Mesure le changement de distance demandé.",
        ),
        "nb_courses_fenetre": (
            f"Nombre de courses sur {jours} jours",
            f"nombre de départs strictement antérieurs dans les {jours} jours",
            "Mesure le rythme de compétition récent.",
        ),
        "vitesse_relative_moyenne_recente": (
            "Vitesse relative récente",
            (
                f"moyenne((distance/temps) / médiane_course(distance/temps)) "
                f"sur {nombre_recent} sorties"
            ),
            "Compare la vitesse au niveau propre de chaque course.",
        ),
    }
    for feature, (nom, formule, interpretation) in forme.items():
        definitions[feature] = _definition(
            "Forme récente",
            nom,
            formule,
            "Historique SQLite · résultats PMU antérieurs",
            interpretation,
        )

    musique = {
        "forme_musique_moyenne": (
            "Rang moyen de la musique",
            f"moyenne pondérée(rangs des {nombre_recent} symboles récents)",
            "Synthèse compacte de la musique officielle.",
        ),
        "forme_musique_regularite": (
            "Régularité de la musique",
            "écart_type(rangs encodés dans la musique)",
            "Dispersion des performances déclarées.",
        ),
        "forme_musique_progression": (
            "Progression de la musique",
            (
                "pente_linéaire(rangs lus récent → ancien), "
                "équivalente à −pente(ancien → récent)"
            ),
            "Tendance récente extraite de la musique.",
        ),
        "forme_musique_top5": (
            "Top 5 dans la musique",
            f"moyenne pondérée(1[rang ≤ {rang_top5}])",
            "Part de résultats Top 5 dans la musique.",
        ),
        "forme_musique_disqualification": (
            "Fautes dans la musique",
            "Σ 1[symbole ∈ {D,A,T,R}] / symboles analysés",
            "Risque historique de faute ou d'arrêt.",
        ),
    }
    for feature, (nom, formule, interpretation) in musique.items():
        definitions[feature] = _definition(
            "Forme officielle",
            nom,
            formule,
            "PMU · musique pré-course",
            interpretation,
        )

    carriere = {
        "nombre_courses_carriere": (
            "Courses en carrière",
            direct,
            "Volume d'expérience déclaré.",
        ),
        "gains_carriere": (
            "Gains en carrière",
            direct,
            "Gains cumulés déclarés.",
        ),
        "gains_annee": (
            "Gains de l'année",
            direct,
            "Gains sur l'année courante.",
        ),
        "taux_victoire_carriere": (
            "Taux de victoire carrière",
            "nombre_victoires / nombre_courses",
            "Fréquence de victoire sur la carrière.",
        ),
        "taux_place_carriere": (
            "Taux de places carrière",
            "nombre_places / nombre_courses",
            "Fréquence de places déclarée.",
        ),
        "gain_moyen_carriere": (
            "Gain moyen par course",
            "gains_carriere / nombre_courses",
            "Rendement financier historique moyen.",
        ),
    }
    for feature, (nom, formule, interpretation) in carriere.items():
        definitions[feature] = _definition(
            "Niveau & carrière",
            nom,
            formule,
            "PMU · statistiques carrière pré-course",
            interpretation,
        )

    marche = {
        "cote_avant_course": (
            "Cote avant départ",
            direct,
            (
                "Course terminée : cote de référence PMU (environ 30 min avant "
                "le départ), jamais la cote finale. Course à venir : dernière "
                "cote disponible."
            ),
        ),
        "probabilite_marche": (
            "Probabilité implicite normalisée",
            "(1 / cote_cheval) / Σ_course(1 / cote_partant)",
            "Consensus relatif du marché, corrigé de la somme des probabilités.",
        ),
        "rang_cote_relatif": (
            "Rang relatif de cote",
            "rang_percentile(cote dans la course)",
            "Position du cheval dans la hiérarchie des cotes.",
        ),
    }
    for feature, (nom, formule, interpretation) in marche.items():
        definitions[feature] = _definition(
            "Marché",
            nom,
            formule,
            "PMU · instantanés de cotes horodatés",
            interpretation,
        )

    opposition = {
        "niveau_moyen_adversaires": (
            "Niveau moyen des adversaires",
            "moyenne_course(taux_place_carrière)",
            "Repère la qualité moyenne du lot.",
        ),
        "ecart_niveau_adversaires": (
            "Écart au niveau du lot",
            "taux_place_cheval − niveau_moyen_adversaires",
            "Positionne le cheval par rapport à ses adversaires.",
        ),
        "rang_forme_course": (
            "Rang de forme dans la course",
            "rang décroissant(forme pondérée dans le peloton)",
            "Positionne directement la forme du cheval parmi ses concurrents.",
        ),
        "ecart_forme_meilleur_cheval": (
            "Écart au meilleur cheval en forme",
            "meilleure_forme_course − forme_cheval",
            "Mesure le retard de forme sur la référence du peloton.",
        ),
        "forme_vs_moyenne_course": (
            "Forme par rapport au peloton",
            "forme_cheval − moyenne_course(forme)",
            "Une valeur positive indique une forme supérieure à la moyenne.",
        ),
        "gains_vs_moyenne_course": (
            "Gains par rapport au peloton",
            "gains_carrière − moyenne_course(gains_carrière)",
            "Situe le niveau de gains relatif dans la course.",
        ),
        "age_vs_moyenne_course": (
            "Âge par rapport au peloton",
            "âge_cheval − moyenne_course(âge)",
            "Situe l'âge du cheval par rapport à ses concurrents.",
        ),
    }
    for feature, (nom, formule, interpretation) in opposition.items():
        definitions[feature] = _definition(
            "Opposition",
            nom,
            formule,
            "PMU · statistiques pré-course du peloton",
            interpretation,
        )

    conditions = {
        "poids": ("Poids", direct, "Poids porté ou condition montée."),
        "valeur_handicap": (
            "Valeur handicap",
            direct,
            "Valeur officielle utilisée dans les handicaps.",
        ),
        "handicap_distance": (
            "Handicap de distance",
            direct,
            "Recul ou rendement de distance au trot.",
        ),
        "variation_poids": (
            "Variation de poids",
            "poids_actuel − poids_sortie_précédente",
            "Changement de charge depuis la sortie précédente.",
        ),
        "poids_relatif_course": (
            "Poids relatif au lot",
            "poids_cheval − moyenne_course(poids)",
            "Écart de poids par rapport aux adversaires.",
        ),
        "position_depart_relative": (
            "Position de départ relative",
            "(position_départ − 1) / (partants − 1)",
            "Ramène la position de départ entre 0 et 1.",
        ),
        "oeilleres": ("Œillères", direct, "Configuration d'œillères annoncée."),
        "deferre": ("Déferrage", direct, "Configuration de ferrure annoncée."),
        "avis_entraineur": (
            "Avis entraîneur",
            direct,
            "Information textuelle disponible avant la course.",
        ),
        "changement_equipement": (
            "Changement d'équipement",
            "1[équipement_actuel ≠ équipement_sortie_précédente]",
            "Signale une modification œillères/déferrage.",
        ),
        "changement_jockey": (
            "Changement de jockey",
            direct,
            "Signale le changement fourni par la source.",
        ),
        "engagement": (
            "Indicateur d'engagement",
            direct,
            "Information d'engagement déclarée.",
        ),
        "supplement": (
            "Supplément",
            direct,
            "Supplément éventuel déclaré.",
        ),
    }
    for feature, (nom, formule, interpretation) in conditions.items():
        definitions[feature] = _definition(
            "Conditions du jour",
            nom,
            formule,
            "PMU · participants pré-course",
            interpretation,
        )

    entites = {
        "taux_top5_jockey_avant": (
            "Réussite récente du jockey",
            "Σ Top5 antérieurs du jockey / résultats antérieurs du jockey",
        ),
        "taux_top5_entraineur_avant": (
            "Réussite récente de l'entraîneur",
            "Σ Top5 antérieurs entraîneur / résultats antérieurs entraîneur",
        ),
        "taux_top5_cheval_hippodrome_avant": (
            "Réussite cheval / hippodrome",
            "Σ Top5 antérieurs / nb_cheval_hippodrome_avant",
        ),
        "nb_cheval_hippodrome_avant": (
            "Expérience cheval / hippodrome",
            "nombre de courses antérieures du couple cheval–hippodrome",
        ),
        "taux_top5_cheval_distance_avant": (
            "Réussite cheval / distance",
            "Σ Top5 antérieurs / nb_cheval_distance_avant",
        ),
        "nb_cheval_distance_avant": (
            "Expérience cheval / distance",
            "nombre de courses antérieures du couple cheval–distance",
        ),
        "taux_top5_cheval_type_piste_avant": (
            "Réussite cheval / type de piste",
            "Σ Top5 antérieurs / nb_cheval_type_piste_avant",
        ),
        "nb_cheval_type_piste_avant": (
            "Expérience cheval / type de piste",
            "nombre de courses antérieures du couple cheval–type de piste",
        ),
        "taux_top5_cheval_etat_piste_avant": (
            "Réussite cheval / état de piste",
            "Σ Top5 antérieurs / nb_cheval_etat_piste_avant",
        ),
        "nb_cheval_etat_piste_avant": (
            "Expérience cheval / état de piste",
            "nombre de courses antérieures du couple cheval–état de piste",
        ),
        "taux_top5_jockey_hippodrome_avant": (
            "Réussite jockey / hippodrome",
            "Σ Top5 antérieurs / nb_jockey_hippodrome_avant",
        ),
        "nb_jockey_hippodrome_avant": (
            "Expérience jockey / hippodrome",
            "nombre de courses antérieures du couple jockey–hippodrome",
        ),
        "taux_top5_couple_cheval_jockey_avant": (
            "Réussite cheval / jockey",
            "Σ Top5 antérieurs / nb_couple_cheval_jockey_avant",
        ),
        "nb_couple_cheval_jockey_avant": (
            "Expérience cheval / jockey",
            "nombre de courses antérieures du couple cheval–jockey",
        ),
        "taux_top5_entraineur_hippodrome_avant": (
            "Réussite entraîneur / hippodrome",
            "Σ Top5 antérieurs / nb_entraineur_hippodrome_avant",
        ),
        "nb_entraineur_hippodrome_avant": (
            "Expérience entraîneur / hippodrome",
            "nombre de courses antérieures du couple entraîneur–hippodrome",
        ),
    }
    for feature, (nom, formule) in entites.items():
        definitions[feature] = _definition(
            "Aptitudes contextuelles",
            nom,
            formule,
            "Historique SQLite · résultats strictement antérieurs",
            "Mesure l'expérience ou le taux de réussite dans ce contexte précis.",
        )

    meteo = {
        "temperature_c": ("Température", "température ECMWF à l'heure la plus proche"),
        "humidite_pct": ("Humidité", "humidité ECMWF à l'heure la plus proche"),
        "precipitation_6h_mm": (
            "Précipitations 6 h",
            "Σ précipitations horaires sur les 6 h précédant le départ",
        ),
        "precipitation_24h_mm": (
            "Précipitations 24 h",
            "Σ précipitations horaires sur les 24 h précédant le départ",
        ),
        "vent_kmh": ("Vent", "vitesse du vent ECMWF à l'heure la plus proche"),
    }
    for feature, (nom, formule) in meteo.items():
        definitions[feature] = _definition(
            "Météo",
            nom,
            formule,
            "ECMWF IFS via Open-Meteo · prévision pré-course",
            "Décrit les conditions atmosphériques attendues.",
        )

    jours_recents = int(
        configuration["historique"].get("jours_forme_jockey_entraineur", 60)
    )
    nouvelles = {
        "taux_top5_jockey_recent": (
            "Jockey / entraîneur",
            f"Top 5 jockey récents ({jours_recents} j)",
            f"Σ Top 5 du jockey / Σ montes sur les {jours_recents} jours précédents",
            "Forme du moment du jockey ou driver, jours strictement antérieurs.",
        ),
        "nb_jockey_recent": (
            "Jockey / entraîneur",
            f"Montes récentes du jockey ({jours_recents} j)",
            f"nombre de montes terminées sur les {jours_recents} jours précédents",
            "Effectif qui fiabilise le taux récent du jockey.",
        ),
        "taux_top5_entraineur_recent": (
            "Jockey / entraîneur",
            f"Top 5 entraîneur récents ({jours_recents} j)",
            f"Σ Top 5 de l'entraîneur / Σ partants sur les {jours_recents} jours précédents",
            "Forme du moment de l'écurie.",
        ),
        "nb_entraineur_recent": (
            "Jockey / entraîneur",
            f"Partants récents de l'entraîneur ({jours_recents} j)",
            f"nombre de partants terminés sur les {jours_recents} jours précédents",
            "Effectif qui fiabilise le taux récent de l'entraîneur.",
        ),
        "taux_top5_corde_hippodrome_avant": (
            "Départ",
            "Top 5 selon la corde",
            "Top 5 / partants antérieurs du même hippodrome, discipline, "
            "tranche de 200 m et tiers de corde (intérieur, milieu, extérieur)",
            "Avantage ou handicap historique de la place au départ sur ce parcours.",
        ),
        "nb_corde_hippodrome_avant": (
            "Départ",
            "Partants comparables selon la corde",
            "nombre de partants antérieurs dans le même contexte de corde",
            "Effectif qui fiabilise le taux selon la corde.",
        ),
        "deferre_4": (
            "Équipement",
            "Déferré des quatre pieds (D4)",
            "1 si déferré antérieurs et postérieurs, sinon 0",
            "Au trot, le D4 est souvent un signe d'objectif.",
        ),
        "premier_deferre_4": (
            "Équipement",
            "Premier D4",
            "1 si D4 aujourd'hui et pas à la sortie précédente (vide sans sortie connue)",
            "Changement de ferrure annonçant souvent une course visée.",
        ),
        "premieres_oeilleres": (
            "Équipement",
            "Premières œillères",
            "1 si œillères aujourd'hui et pas à la sortie précédente (vide sans sortie connue)",
            "Changement d'équipement pour corriger le comportement.",
        ),
        "variation_valeur_handicap": (
            "Poids et handicap",
            "Variation de valeur handicap",
            "valeur handicap actuelle − valeur à la sortie précédente",
            "Positif : le handicapeur a remonté le cheval ; négatif : il l'a baissé.",
        ),
    }
    nouvelles["est_quinte"] = (
        "Course",
        "Course Quinté+",
        "1 si la course support du Quinté+, 0 pour les autres courses importées",
        "Les Quinté+ sont des handicaps à gros pelotons, plus ouverts que la moyenne.",
    )
    for feature, (categorie, nom, formule, interpretation) in nouvelles.items():
        definitions[feature] = _definition(
            categorie,
            nom,
            formule,
            "Historique SQLite et PMU · informations antérieures au départ",
            interpretation,
        )

    definitions["taux_donnees_disponibles"] = _definition(
        "Qualité",
        "Couverture des données",
        f"champs présents / {len(QUALITY_COLUMNS)} champs qualité contrôlés",
        "Contrôle interne des données pré-course",
        "Plus le taux est élevé, plus le dossier du partant est complet.",
    )
    return definitions


def catalogue_formules(
    configuration: Mapping[str, Any] | None = None,
    features_actives: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Retourne une définition pour chaque feature calculée par le pipeline."""
    configuration = configuration or MODEL_CONFIG
    definitions = _definitions(configuration)
    actives = (
        set(features_actives)
        if features_actives is not None
        else set(FEATURE_COLUMNS)
    )
    lignes = []
    for feature in FEATURE_COLUMNS:
        definition = definitions.get(
            feature,
            _definition(
                "Autres",
                feature.replace("_", " ").capitalize(),
                "Transformation documentée dans le moteur de features.",
                "Pipeline interne",
                "Variable technique du modèle.",
            ),
        )
        lignes.append(
            {
                "feature": feature,
                **definition,
                "active": feature in actives,
            }
        )
    return pd.DataFrame(lignes)


POURCENTAGES = {
    feature
    for feature in FEATURE_COLUMNS
    if feature.startswith("taux_")
    or feature.startswith("probabilite_")
    or feature in {
        "evolution_cote",
        "rang_cote_relatif",
        "forme_musique_top5",
        "forme_musique_disqualification",
        "performance_normalisee_recente",
        "performance_normalisee_ponderee",
        "forme_vs_moyenne_course",
        "vitesse_relative_moyenne_recente",
    }
}


def _manquante(valeur: Any) -> bool:
    if valeur is None:
        return True
    try:
        return bool(pd.isna(valeur))
    except (TypeError, ValueError):
        return False


def _afficher_valeur(feature: str, valeur: Any) -> str:
    if _manquante(valeur):
        return "Non disponible"
    if feature in POURCENTAGES:
        return f"{float(valeur):.1%}"
    if feature in {"allocation", "gains_carriere", "gains_annee", "supplement"}:
        return f"{float(valeur):,.0f} €".replace(",", " ")
    if isinstance(valeur, (float, np.floating)):
        return f"{float(valeur):.3f}".rstrip("0").rstrip(".")
    return str(valeur)


def _trace_valeurs(feature: str, ligne: Mapping[str, Any]) -> str:
    """Illustre la formule sans remplacer la valeur officielle du pipeline."""
    valeur = ligne.get(feature)
    if _manquante(valeur):
        return "Calcul non effectué : donnée source insuffisante."

    def nombre(cle: str) -> float | None:
        candidat = ligne.get(cle)
        return None if _manquante(candidat) else float(candidat)

    if feature == "probabilite_marche":
        cote = nombre("cote_avant_course")
        probabilite = float(valeur)
        if cote and probabilite > 0:
            somme = (1 / cote) / probabilite
            return (
                f"(1 / {cote:.2f}) / {somme:.4f} "
                f"= {probabilite:.2%}"
            )
    if feature == "evolution_cote":
        directe, reference = nombre("cote_avant_course"), nombre("cote_reference")
        if directe is not None and reference:
            return (
                f"({directe:.2f} − {reference:.2f}) / {reference:.2f} "
                f"= {float(valeur):.2%}"
            )
    if feature in {"taux_victoire_carriere", "taux_place_carriere"}:
        courses = nombre("nombre_courses_carriere")
        if courses:
            succes = float(valeur) * courses
            return f"{succes:.0f} / {courses:.0f} = {float(valeur):.2%}"
    if feature == "gain_moyen_carriere":
        gains, courses = nombre("gains_carriere"), nombre("nombre_courses_carriere")
        if gains is not None and courses:
            return f"{gains:.0f} € / {courses:.0f} = {float(valeur):.2f} €"
    if feature == "ecart_niveau_adversaires":
        cheval = nombre("taux_place_carriere")
        lot = nombre("niveau_moyen_adversaires")
        if cheval is not None and lot is not None:
            return f"{cheval:.2%} − {lot:.2%} = {float(valeur):.2%}"
    if feature == "poids_relatif_course":
        poids = nombre("poids")
        if poids is not None:
            moyenne = poids - float(valeur)
            return f"{poids:.1f} − {moyenne:.1f} = {float(valeur):+.1f} kg"
    if feature == "variation_poids":
        poids = nombre("poids")
        if poids is not None:
            precedent = poids - float(valeur)
            return f"{poids:.1f} − {precedent:.1f} = {float(valeur):+.1f} kg"
    if feature == "position_depart_relative":
        position, partants = nombre("position_depart"), nombre("nombre_partants")
        if position is not None and partants and partants > 1:
            return (
                f"({position:.0f} − 1) / ({partants:.0f} − 1) "
                f"= {float(valeur):.3f}"
            )
    if feature == "ecart_distance_moyenne_recente":
        distance = nombre("distance")
        moyenne = nombre("distance_moyenne_recente")
        if distance is not None and moyenne is not None:
            return (
                f"|{distance:.0f} − {moyenne:.0f}| "
                f"= {float(valeur):.0f} m"
            )
    if feature == "taux_donnees_disponibles":
        presents = round(float(valeur) * len(QUALITY_COLUMNS))
        return (
            f"{presents} champs présents / {len(QUALITY_COLUMNS)} "
            f"= {float(valeur):.1%}"
        )
    if feature in {
        "taux_top5_recent",
        "taux_victoire_recent",
        "taux_disqualification_recent",
    }:
        nombre_courses = nombre("nb_courses_recentes")
        if nombre_courses:
            succes = float(valeur) * nombre_courses
            return (
                f"{succes:.1f} succès / {nombre_courses:.0f} sorties "
                f"= {float(valeur):.1%}"
            )
    paires_effectifs = {
        "taux_top5_cheval_hippodrome_avant": "nb_cheval_hippodrome_avant",
        "taux_top5_cheval_distance_avant": "nb_cheval_distance_avant",
        "taux_top5_cheval_type_piste_avant": "nb_cheval_type_piste_avant",
        "taux_top5_cheval_etat_piste_avant": "nb_cheval_etat_piste_avant",
        "taux_top5_jockey_hippodrome_avant": "nb_jockey_hippodrome_avant",
        "taux_top5_couple_cheval_jockey_avant": "nb_couple_cheval_jockey_avant",
        "taux_top5_entraineur_hippodrome_avant": "nb_entraineur_hippodrome_avant",
    }
    if feature in paires_effectifs:
        effectif = nombre(paires_effectifs[feature])
        if effectif:
            succes = float(valeur) * effectif
            return f"{succes:.1f} Top 5 / {effectif:.0f} courses = {float(valeur):.1%}"
    return f"Valeur transmise au modèle : {_afficher_valeur(feature, valeur)}"


def tableau_calculs(
    ligne: pd.Series | Mapping[str, Any],
    features_actives: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Joint une ligne de features au catalogue, sans recalculer sa valeur."""
    donnees = ligne.to_dict() if isinstance(ligne, pd.Series) else dict(ligne)
    catalogue = catalogue_formules(
        features_actives=features_actives,
    )
    catalogue["valeur"] = catalogue["feature"].map(donnees)
    catalogue["valeur_affichee"] = catalogue.apply(
        lambda element: _afficher_valeur(
            str(element["feature"]),
            element["valeur"],
        ),
        axis=1,
    )
    catalogue["calcul_avec_valeurs"] = catalogue["feature"].map(
        lambda feature: _trace_valeurs(str(feature), donnees)
    )
    catalogue["disponible"] = ~catalogue["valeur"].map(_manquante)
    return catalogue


def contributions_locales(
    ligne: pd.Series | Mapping[str, Any],
    paquet: Mapping[str, Any],
    cible: Literal["top5", "victoire"] = "top5",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Décompose une prédiction CatBoost dans l'espace logit avec SHAP."""
    if "CatBoost" not in str(paquet.get("moteur", "")):
        raise NotImplementedError(
            "Les contributions locales sont disponibles pour CatBoost uniquement."
        )
    from catboost import Pool

    colonnes = list(paquet["feature_columns"])
    categories = [
        feature
        for feature in paquet.get("categorical_columns", CATEGORICAL_COLUMNS)
        if feature in colonnes
    ]
    donnees = ligne.to_dict() if isinstance(ligne, pd.Series) else dict(ligne)
    frame = pd.DataFrame([{feature: donnees.get(feature) for feature in colonnes}])
    for feature in categories:
        frame[feature] = frame[feature].fillna("Inconnu").astype(str)

    cle_modele = "modele_top5" if cible == "top5" else "modele_victoire"
    modele = paquet.get(cle_modele)
    if modele is None:
        raise ValueError(f"Modèle absent pour la cible {cible}.")
    pool = Pool(frame, cat_features=categories)
    valeurs_shap = np.asarray(
        modele.get_feature_importance(pool, type="ShapValues")
    )[0]
    contributions = valeurs_shap[:-1].astype(float)
    biais = float(valeurs_shap[-1])
    logit = biais + float(contributions.sum())
    probabilite_reconstituee = (
        1 / (1 + math.exp(-logit))
        if logit >= 0
        else math.exp(logit) / (1 + math.exp(logit))
    )
    probabilite_modele = float(modele.predict_proba(frame)[0, 1])

    catalogue = catalogue_formules(features_actives=colonnes).set_index("feature")
    resultat = pd.DataFrame(
        {
            "feature": colonnes,
            "valeur": [
                _afficher_valeur(feature, donnees.get(feature))
                for feature in colonnes
            ],
            "contribution_logit": contributions,
        }
    )
    resultat["nom"] = resultat["feature"].map(catalogue["nom"])
    resultat["categorie"] = resultat["feature"].map(catalogue["categorie"])
    resultat["effet"] = np.select(
        [
            resultat["contribution_logit"] > 1e-9,
            resultat["contribution_logit"] < -1e-9,
        ],
        [
            "Augmente la probabilité",
            "Réduit la probabilité",
        ],
        default="Effet neutre",
    )
    resultat["amplitude"] = resultat["contribution_logit"].abs()
    resultat = resultat.sort_values("amplitude", ascending=False).reset_index(
        drop=True
    )
    resume = {
        "biais_logit": biais,
        "somme_contributions": float(contributions.sum()),
        "logit": logit,
        "probabilite_reconstituee": probabilite_reconstituee,
        "probabilite_modele": probabilite_modele,
        "ecart": abs(probabilite_reconstituee - probabilite_modele),
    }
    return resultat, resume
