"""Vue Streamlit expliquant les calculs et la prédiction d'un partant."""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any

import joblib
from matplotlib.figure import Figure
import pandas as pd
import streamlit as st

from config import DB_PATH, MODEL_CONFIG, MODEL_PATH
from database import connexion
from src.explications import contributions_locales, tableau_calculs
from src.features import QUALITY_COLUMNS, construire_features
from src.prediction import paquet_pour_explication
from src.scoring import (
    COMPOSANTES_SCORE,
    LIBELLES_COMPOSANTES,
    normaliser_coefficients,
)
from src.ui import titre_section


OR = "#d7b568"
VERT = "#62c4a2"
ROUGE = "#ef8585"
MUTED = "#97a8bf"
GRILLE = "#24364e"


@st.cache_data(show_spinner=False)
def _features_course(code_course: str, version_base: int) -> pd.DataFrame:
    del version_base
    donnees = construire_features(DB_PATH)
    return donnees.loc[donnees["code_source"].eq(code_course)].copy()


@st.cache_resource(show_spinner=False)
def _paquet_modele(
    chemin: str,
    version_modele: int,
) -> dict[str, Any]:
    del version_modele
    return joblib.load(Path(chemin))


def _pourcentage(valeur: Any) -> str:
    return "—" if pd.isna(valeur) else f"{float(valeur):.1%}"


def _fraicheur_sources(ligne: pd.Series) -> dict[str, str]:
    with connexion(DB_PATH) as conn:
        cote = conn.execute(
            """
            SELECT MAX(date_collecte)
            FROM cotes_snapshots
            WHERE participation_id = ?
            """,
            (int(ligne["participation_id"]),),
        ).fetchone()[0]
        pmu = conn.execute(
            """
            SELECT MAX(date_collecte)
            FROM ingestion_payloads
            WHERE code_source = ?
            """,
            (str(ligne["code_source"]),),
        ).fetchone()[0]
        meteo = conn.execute(
            """
            SELECT date_collecte
            FROM meteo_courses
            WHERE course_id = ?
            """,
            (int(ligne["course_id"]),),
        ).fetchone()
    return {
        "Programme PMU": str(pmu or "—"),
        "Cotes": str(cote or "—"),
        "Météo ECMWF": str(meteo[0] if meteo else "—"),
    }


def _graphique_contributions(contributions: pd.DataFrame) -> None:
    top = contributions.head(15).sort_values("contribution_logit")
    couleurs = [
        VERT if valeur > 0 else ROUGE
        for valeur in top["contribution_logit"]
    ]
    fig = Figure(figsize=(8, 6))
    ax = fig.subplots()
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    barres = ax.barh(
        top["nom"],
        top["contribution_logit"],
        color=couleurs,
        alpha=.9,
    )
    ax.axvline(0, color=OR, linewidth=1)
    ax.grid(axis="x", color=GRILLE, linewidth=.7, alpha=.75)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_xlabel("Contribution au score logit", color=MUTED)
    for bordure in ax.spines.values():
        bordure.set_visible(False)
    ax.bar_label(
        barres,
        fmt="%+.3f",
        padding=3,
        color=MUTED,
        fontsize=8,
    )
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True, width="stretch")


def _afficher_decomposition(
    ligne: pd.Series,
    paquet: dict[str, Any],
) -> None:
    titre_section(
        "Explicabilité locale",
        "Pourquoi cette probabilité ?",
        (
            "Les contributions SHAP décomposent exactement le score CatBoost "
            "du cheval sélectionné. Elles décrivent le modèle, pas une causalité."
        ),
    )
    cible_affichee = st.radio(
        "Probabilité à expliquer",
        ["Top 5", "Victoire"],
        horizontal=True,
        key="cible_explication",
    )
    cible = "top5" if cible_affichee == "Top 5" else "victoire"
    try:
        contributions, resume = contributions_locales(
            ligne,
            paquet,
            cible=cible,
        )
    except (NotImplementedError, ValueError) as erreur:
        st.info(str(erreur))
        return

    metriques = st.columns(4)
    metriques[0].metric("Biais du modèle", f"{resume['biais_logit']:+.4f}")
    metriques[1].metric(
        "Σ contributions",
        f"{resume['somme_contributions']:+.4f}",
    )
    metriques[2].metric("Score logit F(x)", f"{resume['logit']:+.4f}")
    metriques[3].metric(
        f"Probabilité {cible_affichee} brute",
        f"{resume['probabilite_modele']:.1%}",
        help=(
            "Probabilité donnée par CatBoost pour ce cheval seul. Celle affichée "
            "dans le classement est remise à l'échelle de la course (somme des "
            "victoires = 100 %, somme des Top 5 = 5)."
        ),
    )
    st.markdown(
        '<div class="pq-formula">'
        f"F(x) = {resume['biais_logit']:+.6f} "
        f"{resume['somme_contributions']:+.6f} "
        f"= {resume['logit']:+.6f}<br>"
        "P = 1 / (1 + exp(−F(x))) "
        f"= {resume['probabilite_reconstituee']:.6%}"
        "</div>",
        unsafe_allow_html=True,
    )
    if resume["ecart"] < 1e-9:
        st.success(
            "Contrôle réussi : la somme SHAP reconstitue exactement "
            "la probabilité du modèle."
        )
    else:
        st.warning(
            "Écart numérique de reconstruction : "
            f"{resume['ecart']:.3g}."
        )

    graphique, tableau = st.columns([1.15, 1], gap="large")
    with graphique:
        _graphique_contributions(contributions)
    with tableau:
        affichage = contributions.head(15)[
            [
                "nom",
                "valeur",
                "contribution_logit",
                "effet",
            ]
        ].rename(
            columns={
                "nom": "Facteur",
                "valeur": "Valeur",
                "contribution_logit": "Contribution",
                "effet": "Effet",
            }
        )
        st.dataframe(
            affichage,
            width="stretch",
            hide_index=True,
            column_config={
                "Contribution": st.column_config.NumberColumn(
                    format="%+.4f"
                )
            },
        )


def _afficher_catalogue(
    ligne: pd.Series,
    paquet: dict[str, Any],
) -> None:
    titre_section(
        "Moteur de features",
        "Tous les calculs, valeur par valeur",
        (
            "La valeur affichée est celle réellement transmise au modèle. "
            "Les formules utilisent les horizons du fichier de configuration."
        ),
    )
    calculs = tableau_calculs(
        ligne,
        features_actives=paquet["feature_columns"],
    )
    categories = sorted(calculs["categorie"].unique())
    filtres = st.columns([1.2, 1, 1, 1.4])
    with filtres[0]:
        categorie = st.selectbox(
            "Famille",
            ["Toutes", *categories],
            key="filtre_categorie_calcul",
        )
    with filtres[1]:
        actives_uniquement = st.checkbox(
            "Actives uniquement",
            value=True,
            key="filtre_actives_calcul",
        )
    with filtres[2]:
        disponibles_uniquement = st.checkbox(
            "Disponibles uniquement",
            value=False,
            key="filtre_disponibles_calcul",
        )
    with filtres[3]:
        recherche = st.text_input(
            "Rechercher un indicateur",
            placeholder="Ex. distance, cote, météo…",
            key="recherche_calcul",
        )

    filtres_calculs = calculs.copy()
    if categorie != "Toutes":
        filtres_calculs = filtres_calculs.loc[
            filtres_calculs["categorie"].eq(categorie)
        ]
    if actives_uniquement:
        filtres_calculs = filtres_calculs.loc[filtres_calculs["active"]]
    if disponibles_uniquement:
        filtres_calculs = filtres_calculs.loc[
            filtres_calculs["disponible"]
        ]
    if recherche.strip():
        motif = recherche.strip()
        correspond = (
            filtres_calculs["nom"].str.contains(
                motif,
                case=False,
                regex=False,
            )
            | filtres_calculs["feature"].str.contains(
                motif,
                case=False,
                regex=False,
            )
            | filtres_calculs["categorie"].str.contains(
                motif,
                case=False,
                regex=False,
            )
        )
        filtres_calculs = filtres_calculs.loc[correspond]

    actifs = int(calculs["active"].sum())
    disponibles = int(
        calculs.loc[calculs["active"], "disponible"].sum()
    )
    synthese = st.columns(3)
    synthese[0].metric("Calculs documentés", str(len(calculs)))
    synthese[1].metric("Variables actives", str(actifs))
    synthese[2].metric(
        "Variables actives renseignées",
        f"{disponibles} / {actifs}",
    )

    if filtres_calculs.empty:
        st.info("Aucun calcul ne correspond aux filtres.")
        return

    options = filtres_calculs["feature"].tolist()
    libelles = dict(
        zip(filtres_calculs["feature"], filtres_calculs["nom"])
    )
    feature_ouverte = st.selectbox(
        "Calcul à expliquer pas à pas",
        options,
        format_func=libelles.get,
        key="calcul_ouvert",
    )
    detail = filtres_calculs.loc[
        filtres_calculs["feature"].eq(feature_ouverte)
    ].iloc[0]
    gauche, droite = st.columns([1, 1.5], gap="large")
    with gauche:
        st.metric(
            str(detail["nom"]),
            str(detail["valeur_affichee"]),
        )
        st.caption(
            f"{detail['categorie']} · "
            f"{'Active dans le modèle' if detail['active'] else 'Calculée mais écartée'}"
        )
        st.write(str(detail["interpretation"]))
    with droite:
        st.markdown(
            '<div class="pq-formula">'
            + escape(str(detail["formule"]))
            + "<br><br>"
            + escape(str(detail["calcul_avec_valeurs"]))
            + "</div>",
            unsafe_allow_html=True,
        )
        st.caption(f"Source : {detail['source']}")

    tableau = filtres_calculs[
        [
            "categorie",
            "nom",
            "valeur_affichee",
            "calcul_avec_valeurs",
            "formule",
            "source",
            "active",
            "disponible",
        ]
    ].copy()
    tableau["active"] = tableau["active"].map(
        {True: "Active", False: "Écartée"}
    )
    tableau["disponible"] = tableau["disponible"].map(
        {True: "Disponible", False: "Manquante"}
    )
    tableau = tableau.rename(
        columns={
            "categorie": "Famille",
            "nom": "Indicateur",
            "valeur_affichee": "Valeur",
            "calcul_avec_valeurs": "Application numérique",
            "formule": "Formule",
            "source": "Source",
            "active": "Modèle",
            "disponible": "Donnée",
        }
    )
    st.dataframe(
        tableau,
        width="stretch",
        hide_index=True,
        height=620,
    )
    st.download_button(
        "Télécharger le détail en CSV",
        data=tableau.to_csv(index=False, sep=";").encode("utf-8-sig"),
        file_name=(
            f"calculs_{str(ligne['nom_cheval']).replace(' ', '_')}_"
            f"{ligne['code_source']}.csv"
        ),
        mime="text/csv",
    )


def _afficher_qualite_et_confiance(
    ligne: pd.Series,
    classement_cheval: pd.Series,
) -> None:
    titre_section(
        "Contrôle",
        "Confiance & fraîcheur des sources",
        "La confiance combine la probabilité Top 5 et la complétude du dossier.",
    )
    probabilite = float(classement_cheval["probabilite_top5"])
    couverture = float(ligne["taux_donnees_disponibles"])
    score = probabilite * couverture
    colonnes = st.columns(4)
    colonnes[0].metric("Probabilité Top 5", f"{probabilite:.1%}")
    colonnes[1].metric("Couverture", f"{couverture:.1%}")
    colonnes[2].metric("Score de confiance", f"{score:.1%}")
    colonnes[3].metric(
        "Niveau relatif",
        str(classement_cheval["niveau_confiance"]),
    )
    libelles = " · ".join(
        MODEL_CONFIG["selection"]["libelles_confiance"]
    )
    st.markdown(
        '<div class="pq-formula">'
        f"score_confiance = P(Top 5) × couverture = "
        f"{probabilite:.4f} × {couverture:.4f} = {score:.4f}<br>"
        f"niveau = quantile relatif dans le peloton ({escape(libelles)})"
        "</div>",
        unsafe_allow_html=True,
    )

    absentes = [
        colonne
        for colonne in QUALITY_COLUMNS
        if pd.isna(ligne.get(colonne))
    ]
    fraicheur = _fraicheur_sources(ligne)
    gauche, droite = st.columns(2, gap="large")
    with gauche:
        st.subheader("Champs qualité manquants")
        if absentes:
            st.write(", ".join(absentes))
        else:
            st.success("Tous les champs qualité contrôlés sont présents.")
    with droite:
        st.subheader("Dernières collectes")
        for source, date_collecte in fraicheur.items():
            st.write(f"**{source}** · {date_collecte}")


def _afficher_score_secondaire(
    classement_cheval: pd.Series,
    coefficients: dict[str, float],
) -> None:
    titre_section(
        "Classement final",
        "Décomposition du score secondaire",
        (
            "Chaque composante est calculée après CatBoost puis combinée avec "
            "les coefficients actifs ; les variables internes du modèle restent intactes."
        ),
    )
    poids = normaliser_coefficients(coefficients)
    lignes = []
    for nom in COMPOSANTES_SCORE:
        score = float(classement_cheval[f"score_{nom}"])
        contribution = score * poids[nom]
        lignes.append(
            {
                "Facteur": LIBELLES_COMPOSANTES[nom],
                "Score": score,
                "Coefficient normalisé": poids[nom],
                "Contribution": contribution,
            }
        )
    detail = pd.DataFrame(lignes).sort_values(
        "Contribution",
        ascending=False,
    )
    st.dataframe(
        detail,
        width="stretch",
        hide_index=True,
        column_config={
            "Score": st.column_config.ProgressColumn(
                format="percent",
                min_value=0,
                max_value=1,
            ),
            "Coefficient normalisé": st.column_config.ProgressColumn(
                format="percent",
                min_value=0,
                max_value=max(0.01, max(poids.values())),
            ),
            "Contribution": st.column_config.NumberColumn(format="%.4f"),
        },
    )
    st.caption(
        "Somme des contributions = "
        f"{detail['Contribution'].sum():.4f} · "
        f"score final affiché = {float(classement_cheval['score_final']):.4f}"
    )


def afficher_calculs_detailles(
    code_course: str,
    course: pd.Series,
    classement: pd.DataFrame,
    version_base: int,
    version_modele: int,
    coefficients: dict[str, float],
    modele_sans_cote: bool = False,
) -> None:
    """Affiche les valeurs exactes, formules et contributions d'un cheval."""
    titre_section(
        "Transparence",
        "Vue détaillée des calculs",
        (
            "Choisissez un partant pour suivre ses données, ses transformations "
            "et la construction exacte de son classement et de ses probabilités."
        ),
    )
    donnees_course = _features_course(code_course, version_base)
    paquet = paquet_pour_explication(
        _paquet_modele(str(MODEL_PATH), version_modele),
        modele_sans_cote,
    )
    if modele_sans_cote:
        st.info(
            "Peu de cotes sont publiées pour cette course : le pronostic utilise "
            "le modèle entraîné sans les variables de cote."
        )
    if donnees_course.empty:
        st.info("Les features de cette course ne sont pas disponibles.")
        return

    ordre_chevaux = classement["nom_cheval"].tolist()
    libelles = {
        ligne.nom_cheval: (
            f"N°{int(ligne.numero)} · {ligne.nom_cheval} · "
            f"rang modèle {int(ligne.rang_predit)}"
        )
        for ligne in classement.itertuples()
    }
    cheval = st.selectbox(
        "Partant à expliquer",
        ordre_chevaux,
        format_func=libelles.get,
        key="cheval_calculs",
    )
    ligne = donnees_course.loc[
        donnees_course["nom_cheval"].eq(cheval)
    ].iloc[0]
    classement_cheval = classement.loc[
        classement["nom_cheval"].eq(cheval)
    ].iloc[0]

    resultat = st.columns(5)
    resultat[0].metric("Rang prédit", f"#{int(classement_cheval['rang_predit'])}")
    resultat[1].metric("N°", str(int(classement_cheval["numero"])))
    resultat[2].metric(
        "Probabilité Top 5",
        _pourcentage(classement_cheval["probabilite_top5"]),
    )
    resultat[3].metric(
        "Probabilité victoire",
        _pourcentage(classement_cheval["probabilite_victoire"]),
    )
    resultat[4].metric(
        "Score final",
        _pourcentage(classement_cheval["score_final"]),
    )
    st.caption(
        f"{course['hippodrome']} · {course['discipline']} · "
        f"{int(course['distance'])} m · {code_course}"
    )

    _afficher_score_secondaire(classement_cheval, coefficients)
    _afficher_decomposition(ligne, paquet)
    _afficher_catalogue(ligne, paquet)
    _afficher_qualite_et_confiance(ligne, classement_cheval)
