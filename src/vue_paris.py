"""Affichage Streamlit du contrôle Tiercé / Quarté+ / Quinté+."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd
import streamlit as st

from src.paris import LIBELLES_PARIS, PARIS, PERDU, RESULTATS_PARIS


def afficher_paris_course(paris: Mapping[str, str] | None) -> None:
    """Affiche le résultat de chaque pari pour une course terminée."""
    if not paris:
        st.caption("Contrôle des paris disponible dès que l'arrivée est connue.")
        return
    with st.container(horizontal=True):
        for pari in PARIS:
            resultat = paris.get(pari, PERDU)
            st.metric(
                LIBELLES_PARIS[pari],
                resultat,
                delta="Gagné" if resultat != PERDU else None,
                delta_color="normal",
                border=True,
            )


def tableau_resume_paris(
    resumes: Mapping[str, Mapping[str, Any]],
) -> pd.DataFrame:
    """Construit un tableau : une ligne par résultat, une colonne par méthode."""
    lignes = []
    for pari in PARIS:
        for libelle in (*RESULTATS_PARIS[pari], "Total gagné"):
            ligne: dict[str, Any] = {
                "Pari": LIBELLES_PARIS[pari],
                "Résultat": libelle,
            }
            for methode, resume in resumes.items():
                detail = (resume.get("paris") or {}).get(pari)
                if not detail:
                    ligne[methode] = None
                elif libelle == "Total gagné":
                    ligne[methode] = float(detail["taux_gain"])
                else:
                    ligne[methode] = float(detail["resultats"][libelle]["taux"])
            lignes.append(ligne)
    return pd.DataFrame(lignes)


def afficher_resume_paris(
    resumes: Mapping[str, Mapping[str, Any]],
) -> None:
    """Affiche la part des courses où chaque pari aurait été gagné."""
    resumes = {
        methode: resume
        for methode, resume in resumes.items()
        if resume and resume.get("nombre_courses")
    }
    if not resumes:
        st.info("Aucune course terminée pour contrôler les paris.")
        return
    tableau = tableau_resume_paris(resumes)
    st.dataframe(
        tableau,
        width="stretch",
        hide_index=True,
        column_config={
            methode: st.column_config.NumberColumn(format="percent")
            for methode in resumes
        },
    )
    nombres = " · ".join(
        f"{methode} : {int(resume['nombre_courses'])} courses"
        for methode, resume in resumes.items()
    )
    st.caption(
        "Part des courses où la sélection aurait gagné ce pari "
        "(Tiercé = 3 premiers du pronostic, Quarté+ = 4 premiers, "
        f"Quinté+ = 5 premiers). {nombres}."
    )
