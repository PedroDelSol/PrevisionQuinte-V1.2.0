"""Tests du contrôle Tiercé / Quarté+ / Quinté+."""

from __future__ import annotations

import pytest

from src.paris import PERDU, evaluer_paris, resumer_paris

ARRIVEE = [7, 3, 12, 1, 9, 4, 5]


@pytest.mark.parametrize(
    ("pronostic", "attendu"),
    [
        ([7, 3, 12, 1, 9], {"tierce": "Ordre", "quarte": "Ordre", "quinte": "Ordre"}),
        ([3, 7, 12, 9, 1], {"tierce": "Désordre", "quarte": "Bonus 3", "quinte": "Désordre"}),
        ([3, 7, 1, 12, 9], {"tierce": PERDU, "quarte": "Désordre", "quinte": "Désordre"}),
        # Les 4 premiers parmi les 5 joués, mais pas le 5e.
        ([1, 12, 3, 7, 4], {"tierce": PERDU, "quarte": "Désordre", "quinte": "Bonus 4"}),
        # 4 des 5 premiers sans les 4 premiers (il manque le 1er : n° 7).
        ([3, 12, 1, 9, 4], {"tierce": PERDU, "quarte": PERDU, "quinte": "Bonus 4 sur 5"}),
        # Les 3 premiers seulement.
        ([12, 7, 3, 4, 5], {"tierce": "Désordre", "quarte": "Bonus 3", "quinte": "Bonus 3"}),
        ([2, 6, 8, 10, 11], {"tierce": PERDU, "quarte": PERDU, "quinte": PERDU}),
    ],
)
def test_evaluer_paris(pronostic: list[int], attendu: dict[str, str]) -> None:
    assert evaluer_paris(pronostic + [99, 98], ARRIVEE) == attendu


def test_arrivee_incomplete() -> None:
    assert evaluer_paris([1, 2, 3, 4, 5], [1, 2, 3]) is None


def test_resumer_paris() -> None:
    resume = resumer_paris(
        [
            evaluer_paris([7, 3, 12, 1, 9], ARRIVEE),
            evaluer_paris([2, 6, 8, 10, 11], ARRIVEE),
            None,
        ]
    )
    assert resume["nombre_courses"] == 2
    assert resume["paris"]["quinte"]["gagnes"] == 1
    assert resume["paris"]["quinte"]["resultats"]["Ordre"]["taux"] == 0.5
    assert resume["paris"]["tierce"]["taux_gain"] == 0.5


def test_normaliser_probabilites() -> None:
    import numpy as np

    from src.prediction import normaliser_probabilites

    victoire = normaliser_probabilites([0.5, 0.3, 0.3, 0.1], total=1)
    assert abs(victoire.sum() - 1) < 1e-9
    assert np.all(np.diff(victoire) <= 1e-12)  # l'ordre est conservé
    top5 = normaliser_probabilites([0.95, 0.9, 0.6, 0.5, 0.4, 0.3, 0.2], total=5)
    assert abs(top5.sum() - 5) < 1e-6
    assert top5.max() <= 1.0
