"""Vue Streamlit des pronostics archivés."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from config import DB_PATH, MODEL_PATH
from src.archives import (
    bilan_paris_archives,
    charger_archive,
    lister_courses_archivees,
    lister_courses_sans_archive,
)
from src.prediction import predire_course
from src.ui import titre_section
from src.vue_paris import afficher_paris_course, afficher_resume_paris


@st.cache_data(show_spinner=False, max_entries=8)
def _archives(version_base: int) -> pd.DataFrame:
    del version_base
    return lister_courses_archivees()


@st.cache_data(show_spinner=False, max_entries=16)
def _detail_archive(
    code_course: str,
    version_base: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    del version_base
    return charger_archive(code_course)


@st.cache_data(show_spinner=False, max_entries=8)
def _bilan_paris(version_base: int) -> dict[str, dict[str, Any]]:
    del version_base
    return {
        "Toutes les archives": bilan_paris_archives(),
        "Enregistrées avant la course": bilan_paris_archives(
            inclure_reconstituees=False
        ),
    }


@st.cache_data(show_spinner=False, max_entries=8)
def _archives_manquantes(version_base: int) -> pd.DataFrame:
    del version_base
    return lister_courses_sans_archive()


def _format_course(ligne: pd.Series) -> str:
    date_course = pd.to_datetime(ligne["date_course"])
    libelle = ligne.get("libelle") or ligne["hippodrome"]
    suffixe = " · recalculée" if bool(ligne.get("est_reconstituee", 0)) else ""
    return f"{date_course:%d/%m/%Y} · {ligne['hippodrome']} · {libelle}{suffixe}"


def _afficher_detail(
    classement: pd.DataFrame,
    resume: dict[str, Any],
) -> None:
    date_course = resume["date_course"]
    titre_section(
        "Mémoire du modèle",
        str(resume["libelle"] or resume["hippodrome"]),
        (
            f"{date_course:%d/%m/%Y} · {resume['hippodrome']} · "
            f"{resume['discipline']} · {resume['distance']} m"
        ),
    )

    if resume["est_reconstituee"]:
        date_recalcul = resume["date_prediction"]
        date_texte = (
            date_recalcul.strftime("%d/%m/%Y à %H:%M")
            if pd.notna(date_recalcul)
            else "date inconnue"
        )
        st.warning(
            "Archive reconstituée : ce pronostic a été recalculé le "
            f"{date_texte} avec le modèle {resume['version_modele'] or 'actuel'}. "
            "Il ne s’agit pas d’une copie exacte d’un écran affiché avant la course."
        )

    metriques = st.container(horizontal=True)
    metriques.metric(
        "Quinté prédit",
        " – ".join(map(str, resume["quinte"])),
        border=True,
    )
    metriques.metric(
        "Compléments",
        " – ".join(map(str, resume["complements"])) or "—",
        border=True,
    )
    metriques.metric(
        "Arrivée réelle",
        " – ".join(map(str, resume["arrivee"])) or "En attente",
        border=True,
    )
    score = (
        f"{resume['chevaux_trouves']} / 5"
        if resume["course_terminee"]
        else "En attente"
    )
    metriques.metric("Trouvés dans le Top 5", score, border=True)
    afficher_paris_course(resume.get("paris"))

    graphique, tableau = st.columns([1, 1.6], gap="large")
    with graphique:
        titre_section(
            "Lecture rapide",
            "Probabilité Top 5",
            "Probabilités sauvegardées au moment de l’archivage.",
        )
        donnees_graphique = classement.set_index("nom_cheval")[[
            "probabilite_top5"
        ]].sort_values("probabilite_top5")
        st.bar_chart(
            donnees_graphique,
            horizontal=True,
            color="#d7b568",
            height=max(360, 28 * len(donnees_graphique)),
            x_label="Probabilité",
            y_label="Cheval",
        )

    with tableau:
        titre_section(
            "Comparaison",
            "Pronostic et résultat",
            "Le ✓ indique un cheval réellement classé dans les cinq premiers.",
        )
        donnees = classement[[
            "rang_predit",
            "numero",
            "nom_cheval",
            "nom_jockey",
            "probabilite_top5",
            "probabilite_victoire",
            "score_final",
            "niveau_confiance",
            "selection",
            "classement_final",
            "arrivee_top5",
        ]].copy()
        donnees["probabilite_top5"] *= 100
        donnees["probabilite_victoire"] *= 100
        donnees["score_final"] *= 100
        donnees["arrivee_top5"] = donnees["arrivee_top5"].map(
            {True: "✓", False: ""}
        )
        donnees = donnees.rename(columns={
            "rang_predit": "Rang prédit",
            "numero": "N°",
            "nom_cheval": "Cheval",
            "nom_jockey": "Jockey / driver",
            "probabilite_top5": "Top 5",
            "probabilite_victoire": "Victoire",
            "score_final": "Score final",
            "niveau_confiance": "Confiance",
            "selection": "Sélection",
            "classement_final": "Rang réel",
            "arrivee_top5": "Top 5 réel",
        })
        st.dataframe(
            donnees,
            width="stretch",
            hide_index=True,
            height=min(720, 38 * len(donnees) + 45),
            column_config={
                "Rang prédit": st.column_config.NumberColumn(format="%d"),
                "N°": st.column_config.NumberColumn(format="%d"),
                "Top 5": st.column_config.ProgressColumn(
                    format="%.1f %%", min_value=0, max_value=100
                ),
                "Victoire": st.column_config.ProgressColumn(
                    format="%.1f %%", min_value=0, max_value=100
                ),
                "Score final": st.column_config.ProgressColumn(
                    format="%.1f %%", min_value=0, max_value=100
                ),
                "Rang réel": st.column_config.NumberColumn(format="%d"),
            },
        )

    date_prediction = resume["date_prediction"]
    horodatage = (
        date_prediction.strftime("%d/%m/%Y à %H:%M")
        if pd.notna(date_prediction)
        else "non renseigné"
    )
    st.caption(
        f"Archive enregistrée le {horodatage} · "
        f"Version du modèle : {resume['version_modele'] or 'non renseignée'}"
    )


def afficher_archives(version_base: int, version_modele: int) -> None:
    """Affiche les archives et permet de recréer celles qui manquent."""
    titre_section(
        "Historique des pronostics",
        "Archives du modèle",
        (
            "Retrouvez les classements réellement sauvegardés et comparez-les "
            "aux arrivées officielles lorsqu’elles sont disponibles."
        ),
    )
    archives = _archives(version_base)
    if archives.empty:
        st.info("Aucun pronostic n’a encore été archivé.")
    else:
        libelles = {
            ligne.code_source: _format_course(pd.Series(ligne._asdict()))
            for ligne in archives.itertuples(index=False)
        }
        course_demandee = st.session_state.pop("archive_a_ouvrir", None)
        if course_demandee in libelles:
            st.session_state.pop("course_archivee", None)
        index_course = (
            list(libelles).index(course_demandee)
            if course_demandee in libelles
            else 0
        )
        code_course = st.selectbox(
            "Course archivée",
            list(libelles),
            index=index_course,
            format_func=libelles.get,
            key="course_archivee",
        )
        classement, resume = _detail_archive(code_course, version_base)
        _afficher_detail(classement, resume)

        st.divider()
        titre_section(
            "Bilan",
            "Paris gagnés par les archives",
            (
                "Tiercé = 3 premiers du pronostic, Quarté+ = 4 premiers, "
                "Quinté+ = 5 premiers, comparés à l’arrivée officielle."
            ),
        )
        afficher_resume_paris(_bilan_paris(version_base))

    st.divider()
    with st.expander("Archives manquantes et reconstitution"):
        st.write(
            "Une course passée sans sauvegarde peut être recalculée avec le "
            "modèle actuellement installé. Elle sera clairement marquée comme "
            "reconstituée."
        )
        manquantes = _archives_manquantes(version_base)
        if manquantes.empty:
            st.success("Toutes les courses passées disponibles ont une archive.")
            return
        libelles_manquants = {
            ligne.code_source: _format_course(pd.Series(ligne._asdict()))
            for ligne in manquantes.itertuples(index=False)
        }
        code_manquant = st.selectbox(
            "Course à reconstituer",
            list(libelles_manquants),
            format_func=libelles_manquants.get,
            key="course_archive_manquante",
        )
        if st.button(
            "Reconstituer cette archive",
            type="primary",
            key="reconstituer_archive",
        ):
            try:
                with st.spinner("Recalcul et archivage du pronostic…"):
                    predire_course(
                        code_manquant,
                        db_path=DB_PATH,
                        model_path=MODEL_PATH,
                        enregistrer=True,
                        reconstituee=True,
                    )
            except Exception as erreur:
                st.error(f"Reconstitution impossible : {erreur}")
            else:
                st.session_state["archive_a_ouvrir"] = code_manquant
                st.cache_data.clear()
                st.success("Archive reconstituée et enregistrée.")
                st.rerun()
