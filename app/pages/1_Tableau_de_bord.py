"""Tableau de bord Streamlit — synthèse et navigation vers les sections.

L'application se lance via la page d'entrée « Présentation du projet » :

    streamlit run app/Presentation_du_projet.py

Les sections (exploration, performance, etc.) sont accessibles depuis la barre
latérale et via les liens de la rubrique « Navigation » ci-dessous.
"""
from __future__ import annotations

import streamlit as st

from commun import (
    avertissement_modele_absent,
    charger_metriques,
    charger_resultats_cv,
    configurer_page,
    en_tete_laterale,
)

configurer_page("Tableau de bord")
en_tete_laterale()

# ---- En-tête ----
st.title("💳 Prédiction de défaut de paiement par carte de crédit")
st.markdown(
    """
    Ce tableau de bord présente un projet de **machine learning de bout en bout**
    qui estime la probabilité qu'un client **fasse défaut sur son prochain
    paiement mensuel**, à partir du jeu de données public
    [UCI « Default of Credit Card Clients »](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
    (30 000 clients taïwanais, 2005).
    """
)

st.divider()

# ---- Indicateurs clés ----
metriques = charger_metriques()
cv = charger_resultats_cv()

if avertissement_modele_absent():
    st.subheader("📊 Performance du modèle retenu")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ROC-AUC (test)", f"{metriques['test_roc_auc']:.3f}")
    c2.metric("PR-AUC (test)", f"{metriques['test_pr_auc']:.3f}")
    c3.metric("F1 (au seuil)", f"{metriques['f1_au_seuil']:.3f}")
    c4.metric("Rappel des défauts", f"{metriques['rappel_defaut']:.3f}")

    if cv:
        st.caption(
            f"Modèle sélectionné : **{cv['meilleur_modele']}** "
            f"(ROC-AUC en validation croisée : {cv['meilleure_cv_roc_auc']:.3f})."
        )

st.divider()

# ---- Navigation vers les sections ----
st.subheader("🧭 Navigation")
st.caption("Accédez directement à chaque section de l'application :")
col1, col2 = st.columns(2)
with col1:
    st.page_link("pages/2_Exploration_des_donnees.py",
                 label="Exploration des données", icon="🔍")
    st.page_link("pages/3_Performance_du_modele.py",
                 label="Performance du modèle", icon="📈")
    st.page_link("pages/4_Prediction_interactive.py",
                 label="Prédiction interactive", icon="🎯")
with col2:
    st.page_link("pages/5_Surveillance.py",
                 label="Surveillance (dérive)", icon="📡")
    st.page_link("pages/6_Versions_des_modeles.py",
                 label="Versions des modèles", icon="🗂️")
    st.page_link("Presentation_du_projet.py",
                 label="Présentation du projet", icon="📖")

st.divider()

# ---- Méthodologie résumée ----
with st.expander("ℹ️ Méthodologie en bref"):
    st.markdown(
        """
        - **Sans fuite de données** : toutes les transformations avec état
          (imputation, mise à l'échelle, encodage) vivent dans un `Pipeline`
          scikit-learn ajusté uniquement sur le pli d'entraînement.
        - **Déséquilibre** (~22 % de défauts) traité par pondération des classes
          (`class_weight` / `scale_pos_weight`), sans rééchantillonnage.
        - **Sélection** par validation croisée stratifiée à 5 plis sur la ROC-AUC.
        - **Seuil de décision** choisi pour maximiser le F1 ; ajustable selon le
          coût métier (capturer plus de défauts ⇒ seuil plus bas).
        - **Variables dérivées** : facture/paiement moyens, taux d'utilisation du
          crédit, nombre de mois de retard, retard maximal, ratio paiement/facture.
        """
    )

st.caption("Projet de démonstration — données publiques UCI. Aucun usage réel de crédit.")
