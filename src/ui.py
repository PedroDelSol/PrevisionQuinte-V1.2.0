"""Composants visuels réutilisables de l'interface Streamlit."""

from __future__ import annotations

import base64
from functools import lru_cache
from html import escape
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st


CSS_PREMIUM = """
<style>
:root {
    --pq-bg: #07111f;
    --pq-surface: rgba(15, 28, 47, 0.88);
    --pq-surface-strong: #101c2e;
    --pq-border: rgba(154, 177, 211, 0.16);
    --pq-border-gold: rgba(215, 181, 104, 0.38);
    --pq-text: #f3f6fb;
    --pq-muted: #97a8bf;
    --pq-gold: #d7b568;
    --pq-gold-soft: #f0d999;
    --pq-blue: #6da7d9;
    --pq-green: #62c4a2;
    --pq-red: #ef8585;
}

#MainMenu, footer { visibility: hidden; }
[data-testid="stHeader"] {
    background: rgba(7, 17, 31, 0.72);
    backdrop-filter: blur(16px);
}
[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(circle at 8% 0%, rgba(44, 87, 126, 0.22), transparent 34rem),
        radial-gradient(circle at 92% 8%, rgba(215, 181, 104, 0.10), transparent 30rem),
        linear-gradient(180deg, #07111f 0%, #091524 55%, #07111f 100%);
}
[data-testid="stMainBlockContainer"] {
    max-width: 1480px;
    padding-top: 2.2rem;
    padding-bottom: 4rem;
}
[data-testid="stSidebar"] {
    border-right: 1px solid var(--pq-border);
    background:
        linear-gradient(180deg, rgba(13, 27, 45, .98), rgba(8, 19, 33, .99));
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #aebdd0;
}

html, body, [class*="css"] {
    font-family: Inter, "Segoe UI", system-ui, sans-serif;
}
h1, h2, h3 {
    letter-spacing: -0.025em;
}
h2 { margin-top: 0.25rem !important; }
p { line-height: 1.62; }

.pq-hero {
    position: relative;
    overflow: hidden;
    margin: 0 0 1.25rem;
    padding: clamp(1.6rem, 4vw, 3.25rem);
    border: 1px solid var(--pq-border-gold);
    border-radius: 28px;
    background:
        linear-gradient(118deg, rgba(17, 36, 59, 0.98), rgba(8, 22, 38, 0.96)),
        var(--pq-surface-strong);
    box-shadow: 0 24px 80px rgba(0, 0, 0, 0.30);
}
.pq-hero::before {
    content: "";
    position: absolute;
    width: 25rem;
    height: 25rem;
    right: -7rem;
    top: -13rem;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(215, 181, 104, 0.22), transparent 68%);
}
.pq-hero::after {
    content: "5";
    position: absolute;
    right: clamp(1rem, 5vw, 5rem);
    bottom: -4.7rem;
    color: rgba(215, 181, 104, 0.055);
    font: 800 clamp(10rem, 22vw, 18rem)/1 Georgia, serif;
}
.pq-kicker {
    display: inline-flex;
    align-items: center;
    gap: .55rem;
    color: var(--pq-gold-soft);
    font-size: .73rem;
    font-weight: 800;
    letter-spacing: .16em;
    text-transform: uppercase;
}
.pq-kicker-dot {
    width: .48rem;
    height: .48rem;
    border-radius: 999px;
    background: var(--pq-green);
    box-shadow: 0 0 0 .35rem rgba(98, 196, 162, .10);
}
.pq-hero h1 {
    position: relative;
    z-index: 1;
    max-width: 850px;
    margin: .8rem 0 .6rem;
    color: var(--pq-text);
    font-size: clamp(2.25rem, 5vw, 4.5rem);
    line-height: .98;
    font-weight: 780;
}
.pq-hero h1 span { color: var(--pq-gold); }
.pq-hero p {
    position: relative;
    z-index: 1;
    max-width: 760px;
    margin: 0;
    color: #b7c5d8;
    font-size: clamp(.98rem, 1.6vw, 1.15rem);
}
.pq-hero-mascotte {
    position: absolute;
    z-index: 1;
    right: clamp(.5rem, 3vw, 2.5rem);
    bottom: -.4rem;
    width: clamp(9rem, 20vw, 15.5rem);
    height: auto;
    filter: drop-shadow(0 14px 26px rgba(0, 0, 0, .35));
    transform-origin: 70% 100%;
    animation: pq-hennir 4.5s ease-in-out infinite;
    pointer-events: none;
}
@keyframes pq-hennir {
    0%, 100% { transform: rotate(0deg); }
    45% { transform: rotate(-3deg); }
    55% { transform: rotate(2deg); }
}
@media (min-width: 901px) {
    .pq-hero { padding-right: clamp(12rem, 22vw, 18rem); }
}
.pq-hero-meta {
    position: relative;
    z-index: 1;
    display: flex;
    flex-wrap: wrap;
    gap: .65rem;
    margin-top: 1.4rem;
}
.pq-pill {
    padding: .48rem .72rem;
    border: 1px solid var(--pq-border);
    border-radius: 999px;
    background: rgba(255, 255, 255, .035);
    color: #c8d3e2;
    font-size: .78rem;
}

.pq-status {
    display: flex;
    align-items: flex-start;
    gap: .7rem;
    margin: .2rem 0 1.2rem;
    padding: .8rem 1rem;
    border: 1px solid rgba(98, 196, 162, .24);
    border-radius: 14px;
    background: rgba(98, 196, 162, .075);
    color: #bde6d7;
    font-size: .84rem;
}
.pq-status.is-error {
    border-color: rgba(239, 133, 133, .28);
    background: rgba(239, 133, 133, .08);
    color: #f2b5b5;
}

.pq-section-title {
    margin: 1.1rem 0 .7rem;
}
.pq-section-title small {
    color: var(--pq-gold);
    font-size: .7rem;
    font-weight: 800;
    letter-spacing: .14em;
    text-transform: uppercase;
}
.pq-section-title h2 {
    margin: .28rem 0 .2rem !important;
    color: var(--pq-text);
    font-size: clamp(1.55rem, 2.8vw, 2.15rem);
}
.pq-section-title p {
    max-width: 850px;
    margin: 0;
    color: var(--pq-muted);
    font-size: .92rem;
}

.pq-card-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: .85rem;
    margin: .85rem 0 1.2rem;
}
.pq-card {
    min-height: 112px;
    padding: 1rem 1.05rem;
    border: 1px solid var(--pq-border);
    border-radius: 18px;
    background: linear-gradient(145deg, rgba(17, 32, 53, .96), rgba(12, 25, 42, .96));
    box-shadow: 0 12px 30px rgba(0, 0, 0, .16);
}
.pq-card.is-gold {
    border-color: var(--pq-border-gold);
    background: linear-gradient(145deg, rgba(61, 50, 28, .70), rgba(20, 29, 40, .98));
}
.pq-card-label {
    margin-bottom: .55rem;
    color: var(--pq-muted);
    font-size: .68rem;
    font-weight: 750;
    letter-spacing: .11em;
    text-transform: uppercase;
}
.pq-card-value {
    color: var(--pq-text);
    font-size: clamp(1.08rem, 2vw, 1.45rem);
    font-weight: 730;
    line-height: 1.15;
}
.pq-card-sub {
    margin-top: .42rem;
    color: var(--pq-muted);
    font-size: .76rem;
}
.pq-rank {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 2rem;
    height: 2rem;
    margin-right: .55rem;
    border: 1px solid var(--pq-border-gold);
    border-radius: 50%;
    background: rgba(215, 181, 104, .1);
    color: var(--pq-gold-soft);
    font-size: .78rem;
}

[data-testid="stMetric"] {
    padding: 1rem 1.05rem;
    border: 1px solid var(--pq-border);
    border-radius: 16px;
    background: var(--pq-surface);
    box-shadow: 0 10px 28px rgba(0, 0, 0, .13);
}
[data-testid="stMetricLabel"] { color: var(--pq-muted); }
[data-testid="stMetricValue"] { color: var(--pq-text); }

.stTabs [data-baseweb="tab-list"] {
    gap: .35rem;
    margin: .8rem 0 1.15rem;
    padding: .32rem;
    border: 1px solid var(--pq-border);
    border-radius: 15px;
    background: rgba(12, 25, 42, .78);
}
.stTabs [data-baseweb="tab"] {
    min-height: 2.75rem;
    padding: .55rem 1rem;
    border-radius: 11px;
    color: #9fb0c6;
    font-weight: 650;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(215, 181, 104, .20), rgba(215, 181, 104, .08));
    color: var(--pq-gold-soft) !important;
}
.stTabs [data-baseweb="tab-highlight"] { display: none; }
[data-testid="stRadio"] [role="radiogroup"] {
    display: flex;
    flex-wrap: wrap;
    gap: .35rem;
    margin: .8rem 0 1.15rem;
    padding: .32rem;
    border: 1px solid var(--pq-border);
    border-radius: 15px;
    background: rgba(12, 25, 42, .78);
}
[data-testid="stRadio"] [role="radiogroup"] label {
    padding: .55rem .9rem;
    border-radius: 11px;
    color: #9fb0c6;
}
[data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(135deg, rgba(215, 181, 104, .20), rgba(215, 181, 104, .08));
    color: var(--pq-gold-soft);
}
[data-testid="stRadio"] [role="radiogroup"] label > div:first-child {
    display: none;
}

.stButton > button, .stDownloadButton > button {
    border: 1px solid rgba(215, 181, 104, .46);
    border-radius: 12px;
    background: linear-gradient(135deg, #d7b568, #b78b39);
    color: #0a1421;
    font-weight: 760;
    box-shadow: 0 9px 24px rgba(184, 139, 57, .18);
    transition: transform .18s ease, box-shadow .18s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    border-color: #f0d999;
    color: #07111f;
    transform: translateY(-1px);
    box-shadow: 0 13px 30px rgba(184, 139, 57, .25);
}
[data-testid="stSelectbox"] > div > div,
[data-testid="stNumberInput"] > div > div,
[data-testid="stFileUploaderDropzone"] {
    border-color: var(--pq-border) !important;
    border-radius: 13px !important;
    background: rgba(15, 28, 47, .76) !important;
}
[data-testid="stDataFrame"] {
    overflow: hidden;
    border: 1px solid var(--pq-border);
    border-radius: 16px;
    background: rgba(12, 24, 40, .7);
}
[data-testid="stExpander"] {
    overflow: hidden;
    border: 1px solid var(--pq-border);
    border-radius: 14px;
    background: rgba(15, 28, 47, .62);
}
[data-testid="stAlert"] {
    border-radius: 14px;
    border-color: var(--pq-border);
}
hr { border-color: var(--pq-border) !important; }

.pq-formula {
    margin: .45rem 0;
    padding: .85rem 1rem;
    border-left: 3px solid var(--pq-gold);
    border-radius: 0 12px 12px 0;
    background: rgba(215, 181, 104, .065);
    color: #dfe7f2;
    font-family: "Cascadia Code", Consolas, monospace;
    font-size: .84rem;
}
.pq-note {
    color: var(--pq-muted);
    font-size: .82rem;
}

@media (max-width: 900px) {
    [data-testid="stMainBlockContainer"] { padding: 1rem .9rem 3rem; }
    .pq-hero { border-radius: 20px; }
    .pq-card-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .stTabs [data-baseweb="tab"] { padding: .5rem .65rem; font-size: .8rem; }
}
@media (max-width: 900px) {
    .pq-hero-mascotte { opacity: .9; width: 8.5rem; bottom: auto; top: .6rem; }
    .pq-hero h1, .pq-hero p { padding-right: 6.5rem; }
}
@media (max-width: 560px) {
    .pq-hero-mascotte { width: 6rem; }
    .pq-hero h1, .pq-hero p { padding-right: 4.5rem; }
    .pq-card-grid { grid-template-columns: 1fr; }
    .pq-hero-meta { display: none; }
    .pq-hero h1 { font-size: 2.35rem; }
}
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        scroll-behavior: auto !important;
        transition: none !important;
        animation: none !important;
    }
}
</style>
"""


def injecter_style() -> None:
    st.markdown(CSS_PREMIUM, unsafe_allow_html=True)


DOSSIER_ASSETS = Path(__file__).resolve().parent.parent / "assets"
ICONE_APPLICATION = DOSSIER_ASSETS / "cheval_icone.png"


@lru_cache(maxsize=1)
def _mascotte_data_uri() -> str:
    """Cheval cartoon de l'en-tête, intégré en data URI (aucun fichier servi)."""
    chemin = DOSSIER_ASSETS / "cheval.svg"
    if not chemin.exists():
        return ""
    contenu = base64.b64encode(chemin.read_bytes()).decode("ascii")
    return f"data:image/svg+xml;base64,{contenu}"


def afficher_entete(
) -> None:
    mascotte = _mascotte_data_uri()
    image = (
        f'<img class="pq-hero-mascotte" src="{mascotte}" '
        'alt="Cheval cartoon hilare, yeux qui louchent et bave aux lèvres">'
        if mascotte
        else ""
    )
    st.markdown(
        """
        <section class="pq-hero">
          __MASCOTTE__
          <div class="pq-kicker">
            <span class="pq-kicker-dot"></span>
            Données hippiques qui pique
          </div>
          <h1>HUUHUUHUUHUU <span> CHEVAL!!!</span></h1>
          <p>
            Une lecture probabiliste du prochain Quinté+, enrichie par
            l'historique des partants, le marché et la météo ECMWF.
          </p>
          <div class="pq-hero-meta">
            <span class="pq-pill">PMU dynamique</span>
            <span class="pq-pill">ECMWF IFS</span>
            <span class="pq-pill">CatBoost · Top 5 + Victoire</span>
            <span class="pq-pill">Historique anti-fuite</span>
          </div>
        </section>
        """.replace("__MASCOTTE__", image),
        unsafe_allow_html=True,
    )


def afficher_statut(
    message_statut: str | None = None,
    erreur_statut: str | None = None,
) -> None:
    if message_statut:
        st.markdown(
            '<div class="pq-status"><span>●</span><span>'
            + escape(message_statut)
            + "</span></div>",
            unsafe_allow_html=True,
        )
    elif erreur_statut:
        st.markdown(
            '<div class="pq-status is-error"><span>●</span><span>'
            + escape(erreur_statut)
            + "</span></div>",
            unsafe_allow_html=True,
        )


def titre_section(kicker: str, titre: str, description: str = "") -> None:
    contenu_description = (
        f"<p>{escape(description)}</p>" if description else ""
    )
    st.markdown(
        '<div class="pq-section-title">'
        f"<small>{escape(kicker)}</small>"
        f"<h2>{escape(titre)}</h2>"
        f"{contenu_description}"
        "</div>",
        unsafe_allow_html=True,
    )


def _valeur_pourcentage(valeur: Any) -> str:
    return "—" if pd.isna(valeur) else f"{float(valeur):.1%}"


def afficher_cartes_selection(
    classement: pd.DataFrame,
    resume: dict[str, Any],
) -> None:
    premier = classement.iloc[0]
    cartes = [
        (
            "Base recommandée",
            f'<span class="pq-rank">N°</span>{int(premier["numero"])} · '
            f'{escape(str(premier["nom_cheval"]))}',
            f'Top 5 {_valeur_pourcentage(premier["probabilite_top5"])}',
            True,
        ),
        (
            "Combinaison Quinté",
            " – ".join(map(str, resume["quinte"])),
            "Ordre probabiliste du modèle",
            False,
        ),
        (
            "Chevaux de complément",
            " – ".join(map(str, resume["complements"])),
            "Couverture élargie",
            False,
        ),
        (
            "Moteur prédictif",
            escape(str(resume["moteur"])),
            "Deux probabilités indépendantes",
            False,
        ),
    ]
    html_cartes = []
    for libelle, valeur, sous_titre, doree in cartes:
        classe = "pq-card is-gold" if doree else "pq-card"
        html_cartes.append(
            f'<article class="{classe}">'
            f'<div class="pq-card-label">{escape(libelle)}</div>'
            f'<div class="pq-card-value">{valeur}</div>'
            f'<div class="pq-card-sub">{escape(sous_titre)}</div>'
            "</article>"
        )
    st.markdown(
        '<div class="pq-card-grid">' + "".join(html_cartes) + "</div>",
        unsafe_allow_html=True,
    )
