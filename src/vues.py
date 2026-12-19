"""Vues conditionnelles de l'application Streamlit."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

from matplotlib.figure import Figure
import pandas as pd
import streamlit as st

from config import (
    APP_CONFIG,
    DATA_DIR,
    DB_PATH,
    METADATA_PATH,
    MODEL_PATH,
    NB_COURSES_RECENTES,
)
from database import connexion
from src.entrainement import entrainer_modele
from src.import_csv import importer_csv
from src.import_pmu import importer_quintes, telecharger_quintes
from src.meteo_ecmwf import synchroniser_meteo
from src.scoring import LIBELLES_COMPOSANTES
from src.ui import afficher_cartes_selection, titre_section
from src.vue_paris import afficher_resume_paris


OR = "#d7b568"
BLEU = "#6da7d9"
VERT = "#62c4a2"
ROUGE = "#ef8585"
TEXTE = "#e7edf6"
MUTED = "#97a8bf"
GRILLE = "#24364e"


def _pourcentage(valeur: Any) -> str:
    return "—" if pd.isna(valeur) else f"{float(valeur):.1%}"


def _nombre(valeur: Any, decimales: int = 1) -> str:
    return "—" if pd.isna(valeur) else f"{float(valeur):.{decimales}f}"


def _preparer_figure(
    largeur: float = 7,
    hauteur: float = 4.8,
) -> tuple[Any, Any]:
    fig = Figure(figsize=(largeur, hauteur))
    ax = fig.subplots()
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.title.set_color(TEXTE)
    for bordure in ax.spines.values():
        bordure.set_visible(False)
    return fig, ax


def afficher_resume_course(course: pd.Series) -> None:
    titre_section(
        "Course active",
        str(course.get("libelle") or course["hippodrome"]),
        (
            f"{course['hippodrome']} · {course['discipline']} · "
            f"{int(course['distance'])} m"
        ),
    )
    colonnes = st.columns(4)
    date_course = pd.to_datetime(course["date_course"])
    heure = "—"
    if pd.notna(course.get("heure_depart")):
        instant = pd.to_datetime(course["heure_depart"])
        heure = instant.strftime("%H:%M")
    colonnes[0].metric("Date & départ", f"{date_course:%d/%m/%Y} · {heure}")
    colonnes[1].metric(
        "Distance",
        f"{int(course['distance'])} m",
        str(course.get("type_depart") or "Départ non renseigné"),
    )
    colonnes[2].metric(
        "Partants",
        str(int(course["nombre_partants"])),
        str(course.get("categorie") or course["discipline"]),
    )
    piste = course.get("etat_piste") or course.get("type_piste") or "—"
    corde = str(course.get("corde") or "Corde non renseignée")
    colonnes[3].metric("Piste", str(piste), corde)


def afficher_vue_ensemble(
    course: pd.Series,
    classement: pd.DataFrame,
    resume: dict[str, Any],
) -> None:
    afficher_resume_course(course)

    if resume.get("modele_sans_cote"):
        st.info(
            "Les cotes ne sont publiées que pour "
            f"{float(resume.get('couverture_cote', 0)):.0%} des partants : ce "
            "pronostic utilise le modèle entraîné sans les cotes. Revenez plus "
            "près du départ pour un pronostic qui en tient compte."
        )

    if pd.notna(course.get("temperature_c")):
        st.caption(
            f"Conditions {course.get('type_prevision') or 'météo'} · ECMWF IFS"
        )
        meteo = st.columns(5)
        meteo[0].metric(
            "Température",
            f"{_nombre(course['temperature_c'])} °C",
        )
        meteo[1].metric(
            "Humidité",
            f"{_nombre(course['humidite_pct'], 0)} %",
        )
        meteo[2].metric(
            "Pluie 6 h",
            f"{_nombre(course['precipitation_6h_mm'])} mm",
        )
        meteo[3].metric(
            "Pluie 24 h",
            f"{_nombre(course['precipitation_24h_mm'])} mm",
        )
        meteo[4].metric("Vent", f"{_nombre(course['vent_kmh'])} km/h")

    titre_section(
        "Pronostic",
        "Sélection par classement",
        (
            "Ordre issu de CatBoostRanker et du score secondaire ; "
            "les probabilités Top 5 et victoire restent estimées séparément."
        ),
    )
    afficher_cartes_selection(classement, resume)

    tableau, graphique = st.columns([1.55, 1], gap="large")
    with tableau:
        titre_section(
            "Classement",
            "Tous les partants",
            "Les barres restent numériques et peuvent être triées.",
        )
        donnees = classement[
            [
                "rang_predit",
                "numero",
                "nom_cheval",
                "nom_jockey",
                "cote_avant_course",
                "score_final",
                "probabilite_top5",
                "probabilite_victoire",
                "niveau_confiance",
                "selection",
            ]
        ].copy()
        donnees["probabilite_top5"] *= 100
        donnees["probabilite_victoire"] *= 100
        donnees["score_final"] *= 100
        donnees = donnees.rename(
            columns={
                "rang_predit": "Rang",
                "numero": "N°",
                "nom_cheval": "Cheval",
                "nom_jockey": "Jockey / driver",
                "cote_avant_course": "Cote",
                "score_final": "Score final",
                "probabilite_top5": "Top 5",
                "probabilite_victoire": "Victoire",
                "niveau_confiance": "Confiance",
                "selection": "Sélection",
            }
        )
        st.dataframe(
            donnees,
            width="stretch",
            hide_index=True,
            height=min(665, 38 * len(donnees) + 45),
            column_config={
                "Rang": st.column_config.NumberColumn(format="%d"),
                "N°": st.column_config.NumberColumn(format="%d"),
                "Cote": st.column_config.NumberColumn(format="%.1f"),
                "Score final": st.column_config.ProgressColumn(
                    format="%.1f %%",
                    min_value=0,
                    max_value=100,
                ),
                "Top 5": st.column_config.ProgressColumn(
                    format="%.1f %%",
                    min_value=0,
                    max_value=100,
                ),
                "Victoire": st.column_config.ProgressColumn(
                    format="%.1f %%",
                    min_value=0,
                    max_value=100,
                ),
            },
        )
    with graphique:
        titre_section(
            "Comparatif",
            "Score final de classement",
            "Or : sélection Quinté · Bleu : autres partants.",
        )
        donnees_graphique = classement.sort_values("score_final")
        couleurs = [
            OR if valeur == "Quinté" else BLEU
            for valeur in donnees_graphique["selection"]
        ]
        fig, ax = _preparer_figure(7, 6.2)
        barres = ax.barh(
            donnees_graphique["nom_cheval"],
            donnees_graphique["score_final"] * 100,
            color=couleurs,
            alpha=0.92,
        )
        ax.set_xlabel("Score final (%)")
        ax.set_xlim(0, 100)
        ax.grid(axis="x", color=GRILLE, linewidth=.7, alpha=.75)
        ax.bar_label(
            barres,
            fmt="%.1f %%",
            padding=4,
            color=MUTED,
            fontsize=8,
        )
        fig.tight_layout()
        st.pyplot(fig, clear_figure=True, width="stretch")


def afficher_forme_recente(
    historique: pd.DataFrame,
    cheval_initial: str | None = None,
) -> None:
    titre_section(
        "Historique",
        "Forme récente",
        (
            f"Lecture des {NB_COURSES_RECENTES} dernières sorties disponibles, "
            "sans utiliser le résultat de la course active."
        ),
    )
    chevaux = sorted(historique["nom_cheval"].dropna().unique())
    if not chevaux:
        st.info("Aucun cheval disponible.")
        return
    index_initial = (
        chevaux.index(cheval_initial)
        if cheval_initial in chevaux
        else 0
    )
    cheval = st.selectbox(
        "Cheval à explorer",
        chevaux,
        index=index_initial,
        key="cheval_forme",
    )
    forme = (
        historique.loc[
            historique["nom_cheval"].eq(cheval)
            & historique["course_terminee"].eq(1)
        ]
        .sort_values("date_course")
        .tail(NB_COURSES_RECENTES)
        .copy()
    )
    if forme.empty:
        st.info("Aucun résultat antérieur pour ce cheval.")
        return

    forme["rang_affiche"] = forme["classement_final"].fillna(
        forme["nombre_partants"] + 1
    )
    graphique, tableau = st.columns([1.05, 1], gap="large")
    with graphique:
        fig, ax = _preparer_figure(7, 4.7)
        ax.plot(
            forme["date_course"],
            forme["rang_affiche"],
            marker="o",
            markersize=7,
            linewidth=2.4,
            color=OR,
            markerfacecolor="#0d1b2d",
            markeredgewidth=2,
        )
        ax.invert_yaxis()
        ax.set_ylabel("Classement · 1 = meilleur")
        ax.set_title(str(cheval), loc="left", fontsize=15, fontweight="bold")
        ax.grid(color=GRILLE, linewidth=.7, alpha=.75)
        fig.autofmt_xdate()
        fig.tight_layout()
        st.pyplot(fig, clear_figure=True, width="stretch")
    with tableau:
        detail = forme[
            [
                "date_course",
                "hippodrome",
                "discipline",
                "distance",
                "classement_final",
                "disqualifie",
                "cote_avant_course",
            ]
        ].copy()
        detail["date_course"] = detail["date_course"].dt.strftime("%d/%m/%Y")
        detail["disqualifie"] = detail["disqualifie"].map(
            {0: "Non", 1: "Oui"}
        )
        detail = detail.rename(
            columns={
                "date_course": "Date",
                "hippodrome": "Hippodrome",
                "discipline": "Discipline",
                "distance": "Distance (m)",
                "classement_final": "Rang",
                "disqualifie": "Disqualifié",
                "cote_avant_course": "Cote",
            }
        )
        st.dataframe(detail, width="stretch", hide_index=True)


def afficher_modele() -> None:
    metriques = (
        json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        if METADATA_PATH.exists()
        else {}
    )
    titre_section(
        "Transparence",
        "Performance du modèle",
        (
            "Validation chronologique : apprentissage sur les courses anciennes, "
            "test sur les plus récentes."
        ),
    )
    with st.container(horizontal=True):
        st.metric("Moteur", metriques.get("moteur", "—"), border=True)
        st.metric(
            "Exactitude Top 5",
            _pourcentage(metriques.get("accuracy")),
            border=True,
        )
        st.metric(
            "Rappel Top 5",
            _pourcentage(metriques.get("recall")),
            border=True,
        )
        st.metric(
            "AUC Top 5",
            _nombre(metriques.get("roc_auc"), 3),
            border=True,
        )
        st.metric(
            "AUC victoire",
            _nombre(metriques.get("roc_auc_victoire"), 3),
            border=True,
        )
    st.warning(
        metriques.get(
            "avertissement",
            "Ces scores ne garantissent aucune performance future ni aucun gain.",
        )
    )

    backtest = metriques.get("backtest_test") or {}
    horizons = backtest.get("horizons") or {}
    if horizons:
        titre_section(
            "Backtest",
            "Chevaux réellement trouvés",
            (
                "Mesure sur les courses les plus récentes, exclues à la fois de "
                "l’apprentissage et de l’optimisation des coefficients."
            ),
        )
        with st.container(horizontal=True):
            st.metric(
                "Courses testées",
                str(backtest.get("nombre_courses", 0)),
                border=True,
            )
            for horizon in ("5", "7", "8"):
                if horizon in horizons:
                    st.metric(
                        f"Vrais Top 5 dans le Top {horizon}",
                        f"{float(horizons[horizon]['moyenne']):.2f} / 5",
                        border=True,
                    )

        comparaisons = [
            ("Score optimisé", backtest),
            ("Ranker seul", metriques.get("backtest_ranker_seul") or {}),
            (
                "Coefficients par défaut",
                metriques.get("backtest_coefficients_defaut") or {},
            ),
            ("Marché seul", metriques.get("backtest_marche_seul") or {}),
            ("Modèle sans cote", metriques.get("backtest_sans_cote") or {}),
        ]
        lignes_comparaison = []
        for libelle, resultat in comparaisons:
            resultats_horizons = resultat.get("horizons") or {}
            if not resultats_horizons:
                continue
            lignes_comparaison.append(
                {
                    "Méthode": libelle,
                    "Top 5": float(resultats_horizons["5"]["moyenne"]),
                    "Top 7": float(resultats_horizons["7"]["moyenne"]),
                    "Top 8": float(resultats_horizons["8"]["moyenne"]),
                }
            )
        if lignes_comparaison:
            st.dataframe(
                pd.DataFrame(lignes_comparaison),
                width="stretch",
                hide_index=True,
                column_config={
                    horizon: st.column_config.NumberColumn(format="%.2f / 5")
                    for horizon in ("Top 5", "Top 7", "Top 8")
                },
            )

        distribution = horizons.get("5", {}).get("distribution", {})
        if distribution:
            repartition = pd.DataFrame(
                [
                    {
                        "Chevaux trouvés": f"{nombre} / 5",
                        "Courses": int(valeurs["nombre"]),
                        "Taux": float(valeurs["taux"]),
                    }
                    for nombre, valeurs in distribution.items()
                ]
            )
            graphique, tableau_backtest = st.columns([1.15, 1], gap="large")
            with graphique:
                st.bar_chart(
                    repartition,
                    x="Chevaux trouvés",
                    y="Taux",
                    color="#d7b568",
                    y_label="Part des courses",
                )
            with tableau_backtest:
                st.dataframe(
                    repartition,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Taux": st.column_config.ProgressColumn(
                            format="percent",
                            min_value=0,
                            max_value=1,
                        )
                    },
                )

        validation = (metriques.get("validation_glissante") or {})
        synthese = validation.get("synthese") or {}
        if synthese:
            titre_section(
                "Validation glissante",
                "Le modèle bat-il les cotes ?",
                (
                    "Le modèle est réentraîné puis testé sur plusieurs périodes "
                    "successives. Plus fiable qu’un seul backtest d’une vingtaine "
                    "de courses."
                ),
            )
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Méthode": methode,
                            "Courses": int(valeurs["nombre_courses"]),
                            "Top 5": float(valeurs["horizons"]["5"]),
                            "Top 7": float(valeurs["horizons"]["7"]),
                            "Top 8": float(valeurs["horizons"]["8"]),
                        }
                        for methode, valeurs in synthese.items()
                    ]
                ),
                width="stretch",
                hide_index=True,
                column_config={
                    horizon: st.column_config.NumberColumn(format="%.2f / 5")
                    for horizon in ("Top 5", "Top 7", "Top 8")
                },
            )
            plis = validation.get("plis") or []
            if plis:
                st.dataframe(
                    pd.DataFrame(plis).rename(
                        columns={
                            "debut_test": "Début",
                            "fin_test": "Fin",
                            "nombre_courses": "Courses",
                            "modele_top5": "Modèle Top 5",
                            "marche_top5": "Marché Top 5",
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                )

        titre_section(
            "Paris",
            "Tiercé, Quarté+ et Quinté+",
            (
                "Ordre, désordre et bonus qu’aurait obtenus chaque méthode sur "
                "les courses du backtest."
            ),
        )
        afficher_resume_paris(
            {
                libelle: resultat.get("paris") or {}
                for libelle, resultat in comparaisons
            }
        )

        coefficients = metriques.get("coefficients_optimises") or {}
        if coefficients:
            tableau_coefficients = pd.DataFrame(
                [
                    {
                        "Facteur": LIBELLES_COMPOSANTES.get(nom, nom),
                        "Poids optimisé": float(valeur),
                    }
                    for nom, valeur in coefficients.items()
                ]
            ).sort_values("Poids optimisé", ascending=False)
            st.dataframe(
                tableau_coefficients,
                width="stretch",
                hide_index=True,
                column_config={
                    "Poids optimisé": st.column_config.ProgressColumn(
                        format="percent",
                        min_value=0,
                        max_value=max(
                            0.01,
                            float(tableau_coefficients["Poids optimisé"].max()),
                        ),
                    )
                },
            )

    importances = (
        metriques.get("importance_features_classement")
        or metriques.get("importance_features_top5")
        or []
    )
    if importances:
        titre_section(
            "Apprentissage",
            "Facteurs les plus influents",
            "Importance globale apprise par le moteur de classement CatBoost.",
        )
        gauche, droite = st.columns([1.1, 1], gap="large")
        top = pd.DataFrame(importances).head(15)
        with gauche:
            graphique = top.sort_values("importance")
            fig, ax = _preparer_figure(7, 5.4)
            ax.barh(
                graphique["feature"],
                graphique["importance"],
                color=OR,
                alpha=.9,
            )
            ax.set_xlabel("Importance globale")
            ax.grid(axis="x", color=GRILLE, linewidth=.7, alpha=.75)
            fig.tight_layout()
            st.pyplot(fig, clear_figure=True, width="stretch")
        with droite:
            tableau = top.rename(
                columns={"feature": "Variable", "importance": "Importance"}
            )
            st.dataframe(
                tableau,
                width="stretch",
                hide_index=True,
                column_config={
                    "Importance": st.column_config.ProgressColumn(
                        format="%.2f",
                        min_value=0,
                        max_value=float(tableau["Importance"].max()),
                    )
                },
            )

    if st.button("Réentraîner le modèle", type="primary"):
        with st.spinner(
            "Entraînement du Ranker, optimisation des coefficients et backtest…"
        ):
            nouvelles_metriques = entrainer_modele()
        st.cache_data.clear()
        st.success(
            f"Modèle {nouvelles_metriques['moteur']} réentraîné avec succès."
        )
        st.rerun()


def _statistiques_base() -> dict[str, int]:
    with connexion(DB_PATH) as conn:
        return {
            "Courses PMU": int(
                conn.execute("SELECT COUNT(*) FROM courses").fetchone()[0]
            ),
            "Participations": int(
                conn.execute(
                    "SELECT COUNT(*) FROM participations"
                ).fetchone()[0]
            ),
            "Instantanés bruts": int(
                conn.execute(
                    "SELECT COUNT(*) FROM ingestion_payloads"
                ).fetchone()[0]
            ),
            "Cotes horodatées": int(
                conn.execute(
                    "SELECT COUNT(*) FROM cotes_snapshots"
                ).fetchone()[0]
            ),
        }


def afficher_donnees() -> None:
    synchronisation = APP_CONFIG["synchronisation"]
    titre_section(
        "Sources",
        "Données & synchronisation",
        "PMU, cotes horodatées et météo ECMWF ; aucune course codée en dur.",
    )
    statistiques = _statistiques_base()
    colonnes_statistiques = st.columns(len(statistiques))
    for colonne, (libelle, valeur) in zip(
        colonnes_statistiques,
        statistiques.items(),
    ):
        colonne.metric(libelle, f"{valeur:,}".replace(",", " "))

    if message := st.session_state.pop("message_synchronisation", None):
        st.success(message)

    st.subheader("Actualiser les sources")
    st.write(
        "Télécharge les Quinté+ français, met à jour les partants, conserve "
        "les versions de cotes et enrichit les courses avec ECMWF."
    )
    periode, modele = st.columns(2)
    with periode:
        jours_synchronisation = st.number_input(
            "Période à vérifier (jours)",
            min_value=1,
            max_value=int(
                synchronisation["jours_interface_maximum"]
            ),
            value=int(
                synchronisation["jours_interface_par_defaut"]
            ),
            step=1,
        )
    with modele:
        reentrainer = st.checkbox(
            "Réentraîner après la synchronisation",
            value=True,
        )

    if st.button("Synchroniser maintenant", type="primary"):
        try:
            with st.spinner("Actualisation PMU et ECMWF…"):
                courses_pmu = telecharger_quintes(
                    date_fin=date.today(),
                    jours=int(jours_synchronisation),
                    jours_futurs=int(synchronisation["jours_futurs"]),
                )
                if not courses_pmu:
                    raise ValueError(
                        "Aucun Quinté+ français trouvé sur la période demandée."
                    )
                resultat_pmu = importer_quintes(
                    courses_pmu,
                    db_path=DB_PATH,
                    remplacer=False,
                )
                resultat_meteo = synchroniser_meteo(
                    db_path=DB_PATH,
                    jours_historique=int(
                        synchronisation["jours_historique"]
                    ),
                    jours_futurs=int(synchronisation["jours_futurs"]),
                    force=True,
                )
        except Exception as erreur:
            st.error(f"Synchronisation interrompue : {erreur}")
        else:
            modele_reentraine = False
            if reentrainer:
                try:
                    with st.spinner("Réentraînement du modèle…"):
                        entrainer_modele()
                    modele_reentraine = True
                except Exception as erreur:
                    st.warning(
                        "Les données sont synchronisées, mais le modèle n'a "
                        f"pas pu être réentraîné : {erreur}"
                    )
            message = (
                f"{resultat_pmu['courses']} courses et "
                f"{resultat_pmu['participations']} participations traitées · "
                f"{resultat_pmu['cotes_snapshots']} nouvelles cotes · "
                f"{resultat_meteo['courses']} météos mises à jour."
            )
            if modele_reentraine:
                message += " Modèle réentraîné."
            st.session_state["message_synchronisation"] = message
            st.cache_data.clear()
            st.rerun()

    st.divider()
    st.subheader("Importer des données normalisées")
    st.write(
        "Import optionnel de deux CSV conformes au schéma décrit dans le README."
    )
    fichier_courses = st.file_uploader("CSV des courses", type=["csv"])
    fichier_participations = st.file_uploader(
        "CSV des participations",
        type=["csv"],
    )
    if st.button(
        "Importer et réentraîner",
        disabled=not (fichier_courses and fichier_participations),
    ):
        dossier_import = DATA_DIR / "imports"
        dossier_import.mkdir(parents=True, exist_ok=True)
        chemin_courses = dossier_import / "courses_importees.csv"
        chemin_participations = dossier_import / "participations_importees.csv"
        chemin_courses.write_bytes(fichier_courses.getvalue())
        chemin_participations.write_bytes(fichier_participations.getvalue())
        try:
            resultat = importer_csv(
                Path(chemin_courses),
                Path(chemin_participations),
            )
            entrainer_modele()
        except Exception as erreur:
            st.error(f"Import interrompu : {erreur}")
        else:
            st.cache_data.clear()
            st.success(
                f"{resultat['courses']} courses et "
                f"{resultat['participations']} participations traitées."
            )
            st.rerun()

    st.caption(
        f"Base locale : {DB_PATH.name} · Modèle : {MODEL_PATH.name}"
    )
