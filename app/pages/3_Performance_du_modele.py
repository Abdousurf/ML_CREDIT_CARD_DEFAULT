"""Page Streamlit — Performance du modèle."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from commun import (
    avertissement_modele_absent,
    charger_metriques,
    charger_resultats_cv,
    chemin_figure,
    configurer_page,
    en_tete_laterale,
)

configurer_page("Performance", "📈")
en_tete_laterale()

st.title("📈 Performance du modèle")

if not avertissement_modele_absent():
    st.stop()

metriques = charger_metriques()
cv = charger_resultats_cv()

# ---- Indicateurs ----
st.subheader("Indicateurs sur le jeu de test")
c1, c2, c3, c4 = st.columns(4)
c1.metric("ROC-AUC", f"{metriques['test_roc_auc']:.3f}")
c2.metric("PR-AUC", f"{metriques['test_pr_auc']:.3f}")
c3.metric("F1 (au seuil)", f"{metriques['f1_au_seuil']:.3f}")
c4.metric("Exactitude", f"{metriques['exactitude']:.3f}")

c5, c6, c7 = st.columns(3)
c5.metric("Précision (défaut)", f"{metriques['precision_defaut']:.3f}")
c6.metric("Rappel (défaut)", f"{metriques['rappel_defaut']:.3f}")
c7.metric("Seuil opérationnel", f"{metriques['seuil_operationnel']:.3f}")

st.divider()

# ---- Comparaison des modèles candidats ----
if cv:
    st.subheader("Comparaison des modèles candidats (validation croisée)")
    lignes = [
        {
            "Modèle": nom,
            "ROC-AUC (CV)": v["cv_roc_auc_moyenne"],
            "Écart-type": v["cv_roc_auc_ecart_type"],
        }
        for nom, v in cv["candidats"].items()
    ]
    df_cv = pd.DataFrame(lignes).sort_values("ROC-AUC (CV)", ascending=False)
    fig = px.bar(
        df_cv, x="ROC-AUC (CV)", y="Modèle", orientation="h",
        error_x="Écart-type", color="ROC-AUC (CV)", color_continuous_scale="Blues",
        title=f"Modèle retenu : {cv['meilleur_modele']}",
    )
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig, use_container_width=True)

st.divider()

# ---- Figures générées par l'évaluation ----
st.subheader("Courbes d'évaluation")
figures = {
    "Courbe ROC": "06_courbe_roc.png",
    "Courbe précision-rappel": "07_courbe_precision_rappel.png",
    "Matrice de confusion": "08_matrice_confusion.png",
    "Importance des variables": "09_importance_variables.png",
}
colonnes = st.columns(2)
for i, (titre, fichier) in enumerate(figures.items()):
    chemin = chemin_figure(fichier)
    with colonnes[i % 2]:
        st.markdown(f"**{titre}**")
        if chemin:
            st.image(str(chemin), use_container_width=True)
        else:
            st.info("Figure indisponible — lancez `python scripts/evaluate.py`.")

st.divider()

# ---- Matrice de confusion détaillée ----
st.subheader("Matrice de confusion (valeurs)")
cm = metriques["matrice_confusion"]
df_cm = pd.DataFrame(
    cm,
    index=["Réel : aucun défaut", "Réel : défaut"],
    columns=["Prédit : aucun défaut", "Prédit : défaut"],
)
st.dataframe(df_cm, use_container_width=True)
