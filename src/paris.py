"""Contrôle des paris Tiercé, Quarté+ et Quinté+ d'un pronostic.

Le pronostic est lu dans l'ordre du classement prédit : les 3 premiers
chevaux forment le Tiercé, les 4 premiers le Quarté+ et les 5 premiers le
Quinté+. Chaque pari est comparé à l'arrivée officielle (chevaux non
disqualifiés, dans l'ordre d'arrivée).

Résultats possibles, du meilleur au moins bon :

- Tiercé : Ordre, Désordre ;
- Quarté+ : Ordre, Désordre, Bonus 3 (les 3 premiers parmi les 4 joués) ;
- Quinté+ : Ordre, Désordre, Bonus 4 (les 4 premiers parmi les 5 joués),
  Bonus 4 sur 5 (4 des 5 premiers parmi les 5 joués, sans les 4 premiers),
  Bonus 3 (les 3 premiers parmi les 5 joués).

Les arrivées avec ex æquo ou les non-partants ne sont pas gérés : le
contrôle porte uniquement sur l'ordre d'arrivée enregistré.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

PERDU = "Perdu"

PARIS = ("tierce", "quarte", "quinte")

LIBELLES_PARIS = {
    "tierce": "Tiercé",
    "quarte": "Quarté+",
    "quinte": "Quinté+",
}

# Résultats gagnants de chaque pari, du meilleur au moins bon.
RESULTATS_PARIS = {
    "tierce": ("Ordre", "Désordre"),
    "quarte": ("Ordre", "Désordre", "Bonus 3"),
    "quinte": ("Ordre", "Désordre", "Bonus 4", "Bonus 4 sur 5", "Bonus 3"),
}

TAILLES_PARIS = {"tierce": 3, "quarte": 4, "quinte": 5}


def _evaluer(joues: list[int], arrivee: list[int], pari: str) -> str:
    taille = TAILLES_PARIS[pari]
    premiers = arrivee[:taille]
    if len(joues) < taille or len(premiers) < taille:
        return PERDU
    if joues == premiers:
        return "Ordre"
    ensemble = set(joues)
    if ensemble == set(premiers):
        return "Désordre"
    if pari == "quarte" and set(arrivee[:3]) <= ensemble:
        return "Bonus 3"
    if pari == "quinte":
        if set(arrivee[:4]) <= ensemble:
            return "Bonus 4"
        if len(ensemble & set(premiers)) >= 4:
            return "Bonus 4 sur 5"
        if set(arrivee[:3]) <= ensemble:
            return "Bonus 3"
    return PERDU


def evaluer_paris(
    pronostic: Sequence[int],
    arrivee: Sequence[int],
) -> dict[str, str] | None:
    """Indique, pour chaque pari, le résultat obtenu par le pronostic.

    ``pronostic`` : numéros dans l'ordre du classement prédit.
    ``arrivee`` : numéros dans l'ordre d'arrivée officiel.
    Retourne ``None`` si l'arrivée ne compte pas encore cinq chevaux.
    """
    joues = [int(numero) for numero in pronostic]
    premiers = [int(numero) for numero in arrivee]
    if len(premiers) < TAILLES_PARIS["quinte"]:
        return None
    return {
        pari: _evaluer(joues[: TAILLES_PARIS[pari]], premiers, pari)
        for pari in PARIS
    }


def resumer_paris(resultats: Iterable[dict[str, str] | None]) -> dict[str, Any]:
    """Compte les résultats de chaque pari sur un ensemble de courses."""
    valides = [resultat for resultat in resultats if resultat]
    nombre = len(valides)
    resume: dict[str, Any] = {"nombre_courses": nombre, "paris": {}}
    for pari in PARIS:
        comptes = {}
        for libelle in (*RESULTATS_PARIS[pari], PERDU):
            total = sum(1 for resultat in valides if resultat[pari] == libelle)
            comptes[libelle] = {
                "nombre": total,
                "taux": total / nombre if nombre else 0.0,
            }
        gagnes = nombre - comptes[PERDU]["nombre"]
        resume["paris"][pari] = {
            "resultats": comptes,
            "gagnes": gagnes,
            "taux_gain": gagnes / nombre if nombre else 0.0,
        }
    return resume
