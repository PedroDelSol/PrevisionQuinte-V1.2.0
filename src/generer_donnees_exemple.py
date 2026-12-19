"""Génère un petit historique fictif, cohérent et reproductible.

Les noms et résultats sont entièrement fictifs. Le fichier sert uniquement à
valider la chaîne CSV -> SQLite -> features -> modèle -> pronostic.
"""

from __future__ import annotations

import csv
import math
import random
from datetime import date, timedelta
from pathlib import Path

from config import COURSES_CSV, PARTICIPATIONS_CSV, RANDOM_STATE, creer_dossiers


CHEVAUX = [
    ("Astre Royal", "M", 2018, 0.96),
    ("Belle Victoire", "F", 2019, 0.86),
    ("Cobalt du Parc", "H", 2018, 0.78),
    ("Diva des Prés", "F", 2020, 0.72),
    ("Éclair Matinal", "M", 2019, 0.90),
    ("Flamme d'Or", "F", 2018, 0.68),
    ("Galop Secret", "H", 2017, 0.62),
    ("Horizon Bleu", "M", 2020, 0.82),
    ("Iris de Lune", "F", 2019, 0.75),
    ("Joker du Vent", "H", 2018, 0.58),
    ("Ksar Volant", "M", 2020, 0.66),
    ("Légende d'Avril", "F", 2017, 0.70),
    ("Mistral Gagnant", "H", 2019, 0.80),
    ("Noble Espoir", "M", 2018, 0.64),
]

JOCKEYS = [
    ("Alice Martin", 0.10),
    ("Benoît Leroy", 0.07),
    ("Claire Dubois", 0.05),
    ("David Bernard", 0.02),
    ("Emma Petit", 0.08),
    ("François Roux", 0.00),
    ("Gaëlle Moreau", 0.04),
]

ENTRAINEURS = [
    ("Écurie Lambert", 0.07),
    ("Écurie Garnier", 0.04),
    ("Écurie Fontaine", 0.02),
    ("Écurie Chevalier", 0.06),
    ("Écurie Robin", 0.00),
]

HIPPODROMES = ["Vincennes", "Longchamp", "Chantilly", "Deauville", "Auteuil"]
DISCIPLINES = ["Trot attelé", "Plat"]


def _ecrire_csv(chemin: Path, colonnes: list[str], lignes: list[dict]) -> None:
    with chemin.open("w", encoding="utf-8-sig", newline="") as fichier:
        writer = csv.DictWriter(fichier, fieldnames=colonnes, delimiter=";")
        writer.writeheader()
        writer.writerows(lignes)


def generer_donnees(
    courses_path: Path = COURSES_CSV,
    participations_path: Path = PARTICIPATIONS_CSV,
) -> tuple[int, int]:
    """Crée 24 courses terminées et une course à pronostiquer."""
    creer_dossiers()
    rng = random.Random(RANDOM_STATE)
    courses: list[dict] = []
    participations: list[dict] = []
    debut = date(2025, 1, 5)
    nombre_courses_historiques = 24

    for index_course in range(nombre_courses_historiques + 1):
        est_future = index_course == nombre_courses_historiques
        date_course = debut + timedelta(days=7 * index_course)
        hippodrome = HIPPODROMES[index_course % len(HIPPODROMES)]
        discipline = DISCIPLINES[index_course % len(DISCIPLINES)]
        distance = (
            [2100, 2700, 2850][index_course % 3]
            if discipline == "Trot attelé"
            else [1600, 2000, 2400][index_course % 3]
        )
        type_depart = (
            ["Autostart", "Voltée"][index_course % 2]
            if discipline == "Trot attelé"
            else "Stalles"
        )
        code_course = f"EX-{date_course:%Y%m%d}-R1C1"

        # Dix partants tournants, afin que chacun possède plusieurs antécédents.
        indices = [((index_course * 3) + decalage) % len(CHEVAUX) for decalage in range(10)]
        rng.shuffle(indices)
        courses.append(
            {
                "code_source": code_course,
                "date_course": date_course.isoformat(),
                "hippodrome": hippodrome,
                "discipline": discipline,
                "distance": distance,
                "type_depart": type_depart,
                "allocation": 42_000 + (index_course % 5) * 8_000,
                "etat_piste": ["Bon", "Souple", "Standard"][index_course % 3],
                "nombre_partants": len(indices),
            }
        )

        concurrents: list[dict] = []
        for numero, indice_cheval in enumerate(indices, start=1):
            nom, sexe, annee_naissance, niveau = CHEVAUX[indice_cheval]
            nom_jockey, bonus_jockey = JOCKEYS[(indice_cheval + index_course) % len(JOCKEYS)]
            nom_entraineur, bonus_entraineur = ENTRAINEURS[indice_cheval % len(ENTRAINEURS)]
            affinite = 0.04 if (indice_cheval + index_course) % len(HIPPODROMES) == index_course % len(HIPPODROMES) else 0.0
            bruit = rng.gauss(0, 0.16)
            score = niveau + bonus_jockey + bonus_entraineur + affinite + bruit
            cote = max(1.8, round(18.0 / max(score, 0.25) + rng.uniform(-3, 3), 1))
            disqualifie = (not est_future) and discipline == "Trot attelé" and rng.random() < 0.045
            concurrents.append(
                {
                    "code_source": code_course,
                    "nom_cheval": nom,
                    "sexe": sexe,
                    "annee_naissance": annee_naissance,
                    "jockey": nom_jockey,
                    "entraineur": nom_entraineur,
                    "numero": numero,
                    "position_depart": numero,
                    "age": date_course.year - annee_naissance,
                    "poids": round(54 + (indice_cheval % 7) * 0.8, 1) if discipline == "Plat" else "",
                    "cote_avant_course": cote,
                    "_score": -math.inf if disqualifie else score,
                    "disqualifie": int(disqualifie),
                }
            )

        classement = sorted(concurrents, key=lambda ligne: ligne["_score"], reverse=True)
        rangs = {
            ligne["nom_cheval"]: rang
            for rang, ligne in enumerate(
                [ligne for ligne in classement if not ligne["disqualifie"]],
                start=1,
            )
        }
        for ligne in concurrents:
            rang = "" if est_future or ligne["disqualifie"] else rangs[ligne["nom_cheval"]]
            gain = ""
            if not est_future and rang != "":
                gain = round(max(0, (6 - int(rang))) * 1_250 + rng.uniform(0, 300), 2)
            temps = ""
            reduction = ""
            if not est_future and not ligne["disqualifie"]:
                temps = round(
                    distance / (15.0 if discipline == "Trot attelé" else 16.5)
                    + rng.uniform(-3, 3),
                    2,
                )
                if discipline == "Trot attelé":
                    reduction = round(float(temps) * 1000 / distance, 2)
            ligne.update(
                {
                    "classement_final": rang,
                    "temps_course": temps,
                    "reduction_km": reduction,
                    "gain": gain,
                }
            )
            ligne.pop("_score")
            participations.append(ligne)

    _ecrire_csv(
        courses_path,
        [
            "code_source",
            "date_course",
            "hippodrome",
            "discipline",
            "distance",
            "type_depart",
            "allocation",
            "etat_piste",
            "nombre_partants",
        ],
        courses,
    )
    _ecrire_csv(
        participations_path,
        [
            "code_source",
            "nom_cheval",
            "sexe",
            "annee_naissance",
            "jockey",
            "entraineur",
            "numero",
            "position_depart",
            "age",
            "poids",
            "cote_avant_course",
            "classement_final",
            "temps_course",
            "reduction_km",
            "disqualifie",
            "gain",
        ],
        participations,
    )
    return len(courses), len(participations)


if __name__ == "__main__":
    nb_courses, nb_participations = generer_donnees()
    print(f"{nb_courses} courses et {nb_participations} participations générées.")
