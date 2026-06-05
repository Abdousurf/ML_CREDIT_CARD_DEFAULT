"""Fonctions utilitaires partagées par les pages du tableau de bord Streamlit."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Rend le package ``src`` importable depuis les pages Streamlit.
RACINE = Path(__file__).resolve().parents[1]
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

from src import config  # noqa: E402


def configurer_page(titre: str, icone: str = "💳") -> None:
    """Applique la configuration de page commune (titre, icône, mise en page)."""
    st.set_page_config(
        page_title=f"{titre} — Défaut de crédit",
        page_icon=icone,
        layout="wide",
        initial_sidebar_state="expanded",
    )


def en_tete_laterale() -> None:
    """Affiche l'en-tête commun de la barre latérale."""
    with st.sidebar:
        st.markdown("### 💳 Défaut de carte de crédit")
        st.caption(f"Version {config.CONFIG['projet']['version']}")
        st.divider()


@st.cache_data(show_spinner=False)
def charger_metriques() -> dict | None:
    """Charge ``reports/metrics.json`` si présent."""
    if config.METRICS_PATH.exists():
        return json.loads(config.METRICS_PATH.read_text(encoding="utf-8"))
    return None


@st.cache_data(show_spinner=False)
def charger_resultats_cv() -> dict | None:
    """Charge ``reports/cv_results.json`` si présent."""
    if config.CV_RESULTS_PATH.exists():
        return json.loads(config.CV_RESULTS_PATH.read_text(encoding="utf-8"))
    return None


@st.cache_data(show_spinner=False)
def charger_donnees_brutes() -> pd.DataFrame | None:
    """Charge le CSV brut si présent (sans le retélécharger)."""
    if config.RAW_CSV.exists():
        return pd.read_csv(config.RAW_CSV)
    return None


@st.cache_data(show_spinner=False)
def charger_versions_modeles() -> list[dict]:
    """Charge les versions du modèle depuis le Model Registry MLflow.

    Renvoie une liste de dictionnaires (version, alias, horodatage, params,
    métriques), triée de la plus récente à la plus ancienne. Liste vide si le
    registry est absent ou ne contient pas encore le modèle.
    """
    from src.tracking.mlflow_utils import lister_versions

    return lister_versions()


@st.cache_data(show_spinner=False)
def charger_markdown(chemin_relatif: str) -> str | None:
    """Lit un fichier Markdown du projet (chemin relatif à la racine).

    Renvoie le contenu texte, ou ``None`` si le fichier est absent.
    """
    chemin = config.ROOT / chemin_relatif
    if chemin.exists():
        return chemin.read_text(encoding="utf-8")
    return None


def chemin_figure(nom: str) -> Path | None:
    """Renvoie le chemin d'une figure si elle existe, sinon ``None``."""
    chemin = config.FIGURES_DIR / nom
    return chemin if chemin.exists() else None


def avertissement_modele_absent() -> bool:
    """Affiche un avertissement si le modèle/métriques sont absents.

    Returns:
        ``True`` si tout est présent, ``False`` sinon.
    """
    if not config.BEST_MODEL_PATH.exists() or charger_metriques() is None:
        st.warning(
            "⚠️ Le modèle n'est pas encore entraîné. Lancez d'abord le pipeline :\n\n"
            "```bash\npython run_pipeline.py\n```"
        )
        return False
    return True
