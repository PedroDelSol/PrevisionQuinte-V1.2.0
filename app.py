"""HUUUHUUUHUUU CHEVEL !!"""

from __future__ import annotations

import threading
import time
from datetime import date
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

from config import APP_CONFIG, DB_PATH, MODEL_PATH
from initialiser import initialiser_application
from src.features import charger_participations
from src.import_pmu import (
    importer_quintes,
    jours_a_rattraper,
    telecharger_quintes,
)
from src.meteo_ecmwf import synchroniser_meteo
from src.prediction import lister_courses_a_predire, predire_course
from src.scoring import (
    COMPOSANTES_SCORE,
    LIBELLES_COMPOSANTES,
    coefficients_par_defaut,
)
from src.ui import (
    ICONE_APPLICATION,
    afficher_entete,
    afficher_statut,
    injecter_style,
)
from src.vue_archives import afficher_archives
from src.vues import (
    afficher_donnees,
    afficher_forme_recente,
    afficher_modele,
    afficher_vue_ensemble,
)


st.set_page_config(
    page_title="HUUHUUHUUUUU CHEVAL !!",
    page_icon=str(ICONE_APPLICATION) if ICONE_APPLICATION.exists() else "🏇",
    layout="wide",
    initial_sidebar_state="expanded",
)
injecter_style()


def _version_fichier(chemin: Path) -> int:
    return chemin.stat().st_mtime_ns if chemin.exists() else 0


@st.cache_data(show_spinner=False, max_entries=8)
def _courses_a_venir(version_base: int) -> pd.DataFrame:
    del version_base
    return lister_courses_a_predire()


@st.cache_data(show_spinner=False, max_entries=32)
def _prediction(
    code_course: str,
    version_base: int,
    version_modele: int,
    coefficients: tuple[tuple[str, float], ...],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    del version_base, version_modele
    return predire_course(
        code_course,
        enregistrer=True,
        coefficients_score=dict(coefficients),
    )


@st.cache_data(show_spinner=False, max_entries=8)
def _historique(version_base: int) -> pd.DataFrame:
    del version_base
    return charger_participations()


@st.cache_data(show_spinner=False, max_entries=8)
def _parametres_score(version_modele: int) -> dict[str, dict[str, float]]:
    del version_modele
    defaut = coefficients_par_defaut()
    if not MODEL_PATH.exists():
        return {"defaut": defaut, "optimises": defaut}
    paquet = joblib.load(MODEL_PATH)
    optimises = paquet.get("coefficients_optimises") or defaut
    return {
        "defaut": defaut,
        "optimises": {
            nom: float(optimises.get(nom, defaut[nom]))
            for nom in COMPOSANTES_SCORE
        },
    }


# Une seule synchronisation PMU/ECMWF à la fois pour tout le serveur, et au
# plus une fois par intervalle. Avant, chaque nouvelle session (nouvel onglet,
# ou reconnexion du navigateur mobile après une rotation d'écran) relançait
# l'initialisation et la synchronisation en parallèle des sessions existantes,
# ce qui pouvait bloquer SQLite et faire planter l'application.
# app.py est réexécuté à chaque interaction : le verrou et l'état doivent donc
# vivre dans st.cache_resource, partagé par toutes les sessions du serveur.
INTERVALLE_SYNCHRONISATION_SECONDES = 15 * 60


@st.cache_resource(show_spinner=False)
def _etat_serveur() -> dict[str, Any]:
    """État partagé par toutes les sessions du processus Streamlit."""
    return {
        "verrou": threading.Lock(),
        "initialise": False,
        "derniere_synchro": 0.0,
        "rattrapage_effectue": False,
        "message": None,
        "erreur": None,
    }


def _initialiser_une_fois() -> None:
    etat = _etat_serveur()
    if etat["initialise"]:
        return
    with etat["verrou"]:
        if not etat["initialise"]:
            initialiser_application()
            etat["initialise"] = True


def _synchronisation_automatique() -> None:
    etat = _etat_serveur()
    if time.monotonic() - etat["derniere_synchro"] < INTERVALLE_SYNCHRONISATION_SECONDES:
        return
    if not etat["verrou"].acquire(blocking=False):
        # Une autre session synchronise déjà : on affiche les données actuelles.
        return
    synchronisation = APP_CONFIG["synchronisation"]
    try:
        with st.spinner("Actualisation discrète des prochains Quinté+…"):
            # Au premier passage après le démarrage du serveur, remonte jusqu'à
            # la plus ancienne course sans résultat pour combler les jours où
            # l'application est restée fermée. Ensuite, quelques jours suffisent.
            jours_pmu = (
                int(synchronisation["jours_recherche_automatique"])
                if etat["rattrapage_effectue"]
                else jours_a_rattraper(DB_PATH)
            )
            courses = telecharger_quintes(
                date_fin=date.today(),
                jours=jours_pmu,
                jours_futurs=int(synchronisation["jours_futurs"]),
            )
            resultat_pmu = importer_quintes(
                courses,
                db_path=DB_PATH,
                remplacer=False,
            )
            resultat_meteo = synchroniser_meteo(
                db_path=DB_PATH,
                jours_historique=max(
                    jours_pmu,
                    int(synchronisation["jours_historique"]),
                ),
                jours_futurs=int(synchronisation["jours_futurs"]),
            )
        etat["message"] = (
            f"PMU vérifié : {resultat_pmu['courses']} courses, "
            f"{resultat_pmu['participations']} partants et "
            f"{resultat_pmu['cotes_snapshots']} nouvelles cotes · "
            f"ECMWF : {resultat_meteo['courses']} mises à jour."
        )
        etat["erreur"] = None
        etat["rattrapage_effectue"] = True
        st.cache_data.clear()
    except Exception as erreur:
        etat["erreur"] = str(erreur)
    finally:
        etat["derniere_synchro"] = time.monotonic()
        etat["verrou"].release()


try:
    _initialiser_une_fois()
except Exception as erreur:
    afficher_entete()
    st.error(f"Impossible d'initialiser les données : {erreur}")
    st.stop()

afficher_entete()
_synchronisation_automatique()

if erreur := _etat_serveur()["erreur"]:
    afficher_statut(
        erreur_statut=(
            "La synchronisation automatique n'a pas abouti. "
            f"Relancez-la depuis Données. Détail : {erreur}"
        )
    )
elif message := _etat_serveur()["message"]:
    afficher_statut(message_statut=message)

version_base = _version_fichier(DB_PATH)
version_modele = _version_fichier(MODEL_PATH)
parametres_score = _parametres_score(version_modele)
if st.session_state.get("version_coefficients_classement") != version_modele:
    st.session_state["coefficients_classement"] = parametres_score["optimises"]
    st.session_state["version_coefficients_classement"] = version_modele
st.session_state.setdefault(
    "coefficients_classement",
    parametres_score["optimises"],
)
courses = _courses_a_venir(version_base)
code_course: str | None = None
course_selectionnee: pd.Series | None = None

with st.sidebar:
    st.markdown("### ◈ Course active")
    st.caption("La sélection pilote toutes les vues d'analyse.")
    if courses.empty:
        st.info("Aucun Quinté+ à venir n'est publié.")
    else:
        libelles = {
            ligne.code_source: (
                f"{pd.to_datetime(ligne.date_course):%d/%m} · "
                f"{ligne.hippodrome} · {ligne.discipline}"
            )
            for ligne in courses.itertuples()
        }
        code_course = st.selectbox(
            "Prochain Quinté+",
            list(libelles),
            format_func=libelles.get,
            key="course_active",
        )
        course_selectionnee = courses.loc[
            courses["code_source"].eq(code_course)
        ].iloc[0]
        st.divider()
        st.markdown(
            f"**{course_selectionnee.get('libelle') or course_selectionnee['hippodrome']}**"
        )
        st.caption(
            f"{int(course_selectionnee['distance'])} m · "
            f"{int(course_selectionnee['nombre_partants'])} partants · "
            f"{course_selectionnee['code_source']}"
        )
        if pd.notna(course_selectionnee.get("heure_depart")):
            depart = pd.to_datetime(course_selectionnee["heure_depart"])
            st.metric("Départ prévu", depart.strftime("%H:%M"))
        if pd.notna(course_selectionnee.get("temperature_c")):
            st.metric(
                "Conditions",
                f"{float(course_selectionnee['temperature_c']):.1f} °C",
                str(course_selectionnee.get("etat_piste") or "ECMWF"),
            )
    st.divider()
    with st.expander("Influence des facteurs"):
        st.caption(
            "Les réglages modifient le score final sans réentraîner CatBoost."
        )
        coefficients_courants = st.session_state["coefficients_classement"]
        with st.form("reglage_coefficients", border=False):
            valeurs_saisies = {
                nom: st.slider(
                    LIBELLES_COMPOSANTES[nom],
                    min_value=0.0,
                    max_value=2.0,
                    value=float(coefficients_courants[nom]),
                    step=0.05,
                    format="%.2f",
                )
                for nom in COMPOSANTES_SCORE
            }
            appliquer = st.form_submit_button(
                "Appliquer les coefficients",
                type="primary",
                icon=":material/tune:",
                width="stretch",
            )
            optimiser = st.form_submit_button(
                "Optimiser automatiquement",
                icon=":material/auto_awesome:",
                width="stretch",
            )
        if appliquer:
            st.session_state["coefficients_classement"] = valeurs_saisies
            st.cache_data.clear()
            st.rerun()
        if optimiser:
            st.session_state["coefficients_classement"] = parametres_score[
                "optimises"
            ]
            st.cache_data.clear()
            st.rerun()
        st.caption(
            "Optimisation calculée sur des courses non utilisées pour l’apprentissage."
        )
    st.divider()
    st.caption(
        "Les probabilités sont informatives et issue du modèle CatBoost Opensource."
    )

navigation = st.radio(
    "Navigation",
    [
        "Vue d'ensemble",
        "Archives",
        "Calculs détaillés",
        "Forme récente",
        "Modèle",
        "Données",
    ],
    horizontal=True,
    label_visibility="collapsed",
    key="navigation_principale",
)

coefficients_prediction = tuple(
    (nom, round(float(st.session_state["coefficients_classement"][nom]), 8))
    for nom in COMPOSANTES_SCORE
)

classement: pd.DataFrame | None = None
resume: dict[str, Any] | None = None
if code_course is not None and navigation in {
    "Vue d'ensemble",
    "Calculs détaillés",
    "Forme récente",
}:
    with st.spinner("Calcul du classement probabiliste…"):
        classement, resume = _prediction(
            code_course,
            version_base,
            version_modele,
            coefficients_prediction,
        )

if navigation == "Vue d'ensemble":
    if course_selectionnee is None or classement is None or resume is None:
        st.info(
            "Aucun Quinté+ à venir n'est encore disponible. "
            "Ouvrez Données pour relancer la synchronisation."
        )
    else:
        afficher_vue_ensemble(course_selectionnee, classement, resume)

elif navigation == "Calculs détaillés":
    if course_selectionnee is None or classement is None or resume is None:
        st.info("Sélectionnez une course disponible pour détailler les calculs.")
    else:
        from src.vue_calculs import afficher_calculs_detailles

        afficher_calculs_detailles(
            code_course=code_course,
            course=course_selectionnee,
            classement=classement,
            version_base=version_base,
            version_modele=version_modele,
            coefficients=resume.get("coefficients", {}),
            modele_sans_cote=bool(resume.get("modele_sans_cote")),
        )

elif navigation == "Archives":
    afficher_archives(version_base, version_modele)

elif navigation == "Forme récente":
    cheval_initial = (
        str(classement.iloc[0]["nom_cheval"])
        if classement is not None and not classement.empty
        else None
    )
    afficher_forme_recente(
        _historique(version_base),
        cheval_initial=cheval_initial,
    )

elif navigation == "Modèle":
    afficher_modele()

elif navigation == "Données":
    afficher_donnees()

st.divider()
st.caption(
    "HUUUHUUUHUUUU CHEVAL !!! "
    "A dada sur mon bidet!"
)
