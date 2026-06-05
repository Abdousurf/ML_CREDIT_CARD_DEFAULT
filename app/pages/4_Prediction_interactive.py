"""Page Streamlit — Prédiction interactive du risque de défaut."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from commun import avertissement_modele_absent, configurer_page, en_tete_laterale
from src import config
from src.models.predict import scorer, seuil_par_defaut

configurer_page("Prédiction", "🎯")
en_tete_laterale()

st.title("🎯 Prédiction interactive")
st.markdown(
    "Renseignez le profil d'un client pour estimer sa **probabilité de défaut** "
    "sur le prochain paiement mensuel."
)

if not avertissement_modele_absent():
    st.stop()

STATUTS_PAIEMENT = {
    -2: "-2 : aucun crédit utilisé",
    -1: "-1 : payé intégralement",
    0: "0 : paiement minimal / à jour",
    1: "1 : 1 mois de retard",
    2: "2 : 2 mois de retard",
    3: "3 : 3 mois de retard",
    4: "4 : 4 mois de retard",
    5: "5 : 5 mois de retard",
}

with st.form("formulaire_client"):
    st.subheader("Informations personnelles")
    c1, c2, c3, c4 = st.columns(4)
    limit_bal = c1.number_input("Limite de crédit (NT$)", 1000, 1_000_000, 20000, step=1000)
    age = c2.number_input("Âge", 18, 100, 35)
    sexe = c3.selectbox("Sexe", [1, 2], format_func=lambda x: "Homme" if x == 1 else "Femme")
    education = c4.selectbox(
        "Niveau d'études", [1, 2, 3, 4],
        format_func=lambda x: {1: "Master", 2: "Université", 3: "Lycée", 4: "Autres"}[x],
    )
    mariage = st.selectbox(
        "Statut marital", [1, 2, 3],
        format_func=lambda x: {1: "Marié(e)", 2: "Célibataire", 3: "Autres"}[x],
    )

    st.subheader("Statut de remboursement (6 derniers mois)")
    cols = st.columns(6)
    mois = ["Sept. (PAY_0)", "Août", "Juillet", "Juin", "Mai", "Avril"]
    pay_vals = {}
    for col, label, nom in zip(cols, mois, config.PAY_COLS):
        pay_vals[nom] = col.selectbox(
            label, list(STATUTS_PAIEMENT.keys()),
            index=2, format_func=lambda x: STATUTS_PAIEMENT[x], key=nom,
        )

    st.subheader("Montants facturés et payés (NT$)")
    cols_b = st.columns(6)
    bill_vals = {}
    for col, nom in zip(cols_b, config.BILL_COLS):
        bill_vals[nom] = col.number_input(nom, -200000, 1_000_000, 3000, step=500, key=nom)
    cols_p = st.columns(6)
    pay_amt_vals = {}
    for col, nom in zip(cols_p, config.PAY_AMT_COLS):
        pay_amt_vals[nom] = col.number_input(nom, 0, 1_000_000, 2000, step=500, key=nom)

    seuil = st.slider(
        "Seuil de décision", 0.05, 0.95, float(seuil_par_defaut()), 0.01,
        help="Probabilité au-delà de laquelle on prédit un défaut. "
             "Plus bas ⇒ on capture davantage de défauts (plus de fausses alertes).",
    )
    soumis = st.form_submit_button("Estimer le risque", type="primary", use_container_width=True)

if soumis:
    ligne = {
        "LIMIT_BAL": limit_bal, "SEX": sexe, "EDUCATION": education,
        "MARRIAGE": mariage, "AGE": age,
        **pay_vals, **bill_vals, **pay_amt_vals,
    }
    df = pd.DataFrame([ligne])
    resultat = scorer(df, seuil)
    proba = float(resultat["probabilite_defaut"].iloc[0])
    predit = int(resultat["defaut_predit"].iloc[0])

    st.divider()
    col_jauge, col_verdict = st.columns([2, 1])

    with col_jauge:
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=proba * 100,
            number={"suffix": " %"},
            title={"text": "Probabilité de défaut"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#1E293B"},
                "steps": [
                    {"range": [0, 30], "color": "#86EFAC"},
                    {"range": [30, 60], "color": "#FDE047"},
                    {"range": [60, 100], "color": "#FCA5A5"},
                ],
                "threshold": {
                    "line": {"color": "red", "width": 4},
                    "value": seuil * 100,
                },
            },
        ))
        fig.update_layout(height=320, margin=dict(t=60, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with col_verdict:
        st.markdown("### Verdict")
        if predit == 1:
            st.error(f"⚠️ **Défaut probable**\n\nProbabilité : **{proba:.1%}**")
        else:
            st.success(f"✅ **Faible risque**\n\nProbabilité : **{proba:.1%}**")
        niveau = "faible" if proba < 0.30 else ("modéré" if proba < 0.60 else "élevé")
        st.caption(f"Niveau de risque : **{niveau}** (seuil appliqué : {seuil:.2f}).")

    st.info(
        "Ce résultat est fourni à titre illustratif sur des données publiques et "
        "ne constitue pas une décision d'octroi de crédit."
    )
