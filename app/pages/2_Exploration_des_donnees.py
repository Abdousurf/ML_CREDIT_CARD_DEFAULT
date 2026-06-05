"""Page Streamlit — Exploration des données (EDA interactive)."""
from __future__ import annotations

import plotly.express as px
import streamlit as st

from commun import charger_donnees_brutes, configurer_page, en_tete_laterale
from src import config
from src.features.feature_engineering import nettoyer_donnees

configurer_page("Exploration", "🔍")
en_tete_laterale()

st.title("🔍 Exploration des données")

df = charger_donnees_brutes()
if df is None:
    st.warning(
        "Données brutes absentes. Lancez `python -m src.data.data_loader` ou "
        "`python run_pipeline.py`."
    )
    st.stop()

df = nettoyer_donnees(df)

# ---- Indicateurs généraux ----
c1, c2, c3, c4 = st.columns(4)
c1.metric("Clients", f"{len(df):,}".replace(",", " "))
c2.metric("Variables", df.shape[1] - 2)
taux_defaut = df[config.TARGET].mean()
c3.metric("Taux de défaut", f"{taux_defaut:.1%}")
c4.metric("Valeurs manquantes", int(df.isnull().sum().sum()))

st.divider()

# ---- Filtres ----
with st.sidebar:
    st.subheader("Filtres")
    sexe = st.multiselect("Sexe", [1, 2], default=[1, 2],
                          format_func=lambda x: "Homme" if x == 1 else "Femme")
    age_min, age_max = int(df["AGE"].min()), int(df["AGE"].max())
    plage_age = st.slider("Âge", age_min, age_max, (age_min, age_max))

masque = df["SEX"].isin(sexe) & df["AGE"].between(*plage_age)
df_f = df[masque]
st.caption(f"{len(df_f):,} clients après filtrage.".replace(",", " "))

# ---- Onglets de visualisation ----
onglet1, onglet2, onglet3 = st.tabs(
    ["Cible & segments", "Statut de remboursement", "Corrélations"]
)

with onglet1:
    col_a, col_b = st.columns(2)
    with col_a:
        repartition = (
            df_f[config.TARGET].map({0: "Aucun défaut", 1: "Défaut"})
            .value_counts().reset_index()
        )
        repartition.columns = ["Statut", "Effectif"]
        fig = px.pie(
            repartition, names="Statut", values="Effectif", hole=0.45,
            color="Statut",
            color_discrete_map={"Aucun défaut": "#22C55E", "Défaut": "#EF4444"},
            title="Répartition de la cible",
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        df_f = df_f.copy()
        df_f["education_lbl"] = df_f["EDUCATION"].map(
            {1: "Master", 2: "Université", 3: "Lycée", 4: "Autres"}
        )
        taux = df_f.groupby("education_lbl")[config.TARGET].mean().reset_index()
        fig = px.bar(
            taux, x="education_lbl", y=config.TARGET,
            labels={"education_lbl": "Niveau d'études", config.TARGET: "Taux de défaut"},
            title="Taux de défaut par niveau d'études", color=config.TARGET,
            color_continuous_scale="Reds",
        )
        st.plotly_chart(fig, use_container_width=True)

    fig = px.histogram(
        df_f, x="AGE", color=df_f[config.TARGET].map({0: "Aucun défaut", 1: "Défaut"}),
        nbins=30, barmode="overlay", opacity=0.7,
        labels={"color": "Statut", "AGE": "Âge"},
        color_discrete_map={"Aucun défaut": "#22C55E", "Défaut": "#EF4444"},
        title="Distribution de l'âge selon le statut de défaut",
    )
    st.plotly_chart(fig, use_container_width=True)

with onglet2:
    st.markdown(
        "Le **statut de remboursement le plus récent (`PAY_0`)** est le signal le "
        "plus prédictif : un mois de retard fait bondir le taux de défaut."
    )
    taux_pay0 = df_f.groupby("PAY_0")[config.TARGET].mean().reset_index()
    fig = px.bar(
        taux_pay0, x="PAY_0", y=config.TARGET,
        labels={"PAY_0": "Statut de remboursement (PAY_0)", config.TARGET: "Taux de défaut"},
        title="Taux de défaut par statut de remboursement récent",
        color=config.TARGET, color_continuous_scale="Reds",
    )
    st.plotly_chart(fig, use_container_width=True)

    fig = px.box(
        df_f, x=df_f[config.TARGET].map({0: "Aucun défaut", 1: "Défaut"}),
        y="LIMIT_BAL",
        labels={"x": "Statut", "LIMIT_BAL": "Limite de crédit (NT$)"},
        color=df_f[config.TARGET].map({0: "Aucun défaut", 1: "Défaut"}),
        color_discrete_map={"Aucun défaut": "#22C55E", "Défaut": "#EF4444"},
        title="Limite de crédit selon le statut de défaut",
    )
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

with onglet3:
    cols_num = ["LIMIT_BAL", "AGE"] + config.PAY_COLS + [config.TARGET]
    corr = df_f[cols_num].corr()
    fig = px.imshow(
        corr, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1, title="Corrélations (variables clés)",
    )
    st.plotly_chart(fig, use_container_width=True)

    corr_cible = (
        df[["LIMIT_BAL", "AGE"] + config.PAY_COLS + config.BILL_COLS
            + config.PAY_AMT_COLS + [config.TARGET]]
        .corr()[config.TARGET].drop(config.TARGET)
        .sort_values(key=abs, ascending=False).head(10).reset_index()
    )
    corr_cible.columns = ["Variable", "Corrélation"]
    fig = px.bar(
        corr_cible, x="Corrélation", y="Variable", orientation="h",
        title="Top 10 des variables corrélées au défaut",
        color="Corrélation", color_continuous_scale="RdBu_r",
    )
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig, use_container_width=True)
