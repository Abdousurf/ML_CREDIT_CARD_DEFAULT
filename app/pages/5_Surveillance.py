"""Page Streamlit — Surveillance de la dérive des données (drift)."""
from __future__ import annotations

import numpy as np
import plotly.express as px
import streamlit as st

from commun import charger_donnees_brutes, configurer_page, en_tete_laterale
from src import config
from src.monitoring.drift_detector import SEUIL_MAJEUR, SEUIL_MODERE, detecter_derive

configurer_page("Surveillance", "📡")
en_tete_laterale()

st.title("📡 Surveillance de la dérive des données")
st.markdown(
    """
    En production, la distribution des nouveaux clients peut s'éloigner de celle
    ayant servi à l'entraînement — c'est la **dérive des données** (*data drift*).
    On la mesure ici avec l'**indice de stabilité de population (PSI)** :

    - **PSI < 0.10** : population stable ;
    - **0.10 – 0.25** : dérive modérée, à surveiller ;
    - **PSI ≥ 0.25** : dérive majeure, ré-entraînement recommandé.
    """
)

df = charger_donnees_brutes()
if df is None:
    st.warning("Données brutes absentes. Lancez `python run_pipeline.py`.")
    st.stop()

st.divider()
st.subheader("Simulation d'un lot de production")
st.caption(
    "Faute de vraies données de production, on simule un lot en perturbant le jeu "
    "de référence. Ajustez l'intensité pour observer l'effet sur le PSI."
)

c1, c2 = st.columns(2)
intensite = c1.slider("Intensité de la dérive simulée", 0.0, 1.0, 0.3, 0.05)
taille = c2.slider("Taille du lot simulé", 500, 5000, 2000, 500)

# Référence = moitié du jeu ; courant = autre moitié perturbée
rng = np.random.default_rng(config.RANDOM_STATE)
reference = df.sample(frac=0.5, random_state=config.RANDOM_STATE)
courant = df.drop(reference.index).sample(
    n=min(taille, len(df) - len(reference)), random_state=config.RANDOM_STATE
).copy()

# Perturbation : décalage proportionnel sur les variables monétaires et l'âge
cols_perturbees = ["LIMIT_BAL", "AGE", "montant_facture_moyen"] if False else \
    ["LIMIT_BAL", "AGE"] + config.BILL_COLS
for col in cols_perturbees:
    if col in courant.columns:
        bruit = 1 + intensite * rng.normal(0.5, 0.3, size=len(courant))
        courant[col] = courant[col] * bruit

# ---- Calcul du PSI ----
colonnes = ["LIMIT_BAL", "AGE"] + config.PAY_COLS + config.BILL_COLS
resultat = detecter_derive(reference, courant, colonnes)

st.divider()
n_majeur = int((resultat["psi"] >= SEUIL_MAJEUR).sum())
n_modere = int(((resultat["psi"] >= SEUIL_MODERE) & (resultat["psi"] < SEUIL_MAJEUR)).sum())
m1, m2, m3 = st.columns(3)
m1.metric("Variables stables", len(resultat) - n_modere - n_majeur)
m2.metric("Dérive modérée", n_modere)
m3.metric("Dérive majeure", n_majeur)

fig = px.bar(
    resultat, x="psi", y="variable", orientation="h", color="niveau",
    color_discrete_map={
        "stable": "#22C55E", "dérive modérée": "#F59E0B", "dérive majeure": "#EF4444",
    },
    title="Indice de stabilité de population (PSI) par variable",
    labels={"psi": "PSI", "variable": "Variable"},
)
fig.add_vline(x=SEUIL_MODERE, line_dash="dash", line_color="gray")
fig.add_vline(x=SEUIL_MAJEUR, line_dash="dash", line_color="red")
fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=500)
st.plotly_chart(fig, use_container_width=True)

with st.expander("Voir le détail des valeurs"):
    st.dataframe(resultat, use_container_width=True)
