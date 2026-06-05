"""Page Streamlit — Présentation du projet (README + documentation)."""
from __future__ import annotations

import streamlit as st

from commun import charger_markdown, configurer_page, en_tete_laterale

configurer_page("Présentation du projet", "📖")
en_tete_laterale()

st.title("📖 Présentation du projet")
st.caption(
    "Cette page regroupe le README et la documentation du dépôt, rendus directement "
    "depuis les fichiers Markdown du projet."
)

# Libellé d'onglet → fichier Markdown (relatif à la racine du projet).
DOCUMENTS = {
    "🏠 Présentation": "README.md",
    "🏗️ Architecture": "docs/architecture.md",
    "📚 Dictionnaire des données": "docs/dictionnaire_donnees.md",
    "📘 Guide d'utilisation": "docs/guide_utilisation.md",
    "🧠 Modélisation": "docs/modelisation.md",
}

onglets = st.tabs(list(DOCUMENTS.keys()))
for onglet, (libelle, chemin) in zip(onglets, DOCUMENTS.items()):
    with onglet:
        contenu = charger_markdown(chemin)
        if contenu is not None:
            st.markdown(contenu, unsafe_allow_html=True)
        else:
            st.warning(f"Document introuvable : `{chemin}`")
