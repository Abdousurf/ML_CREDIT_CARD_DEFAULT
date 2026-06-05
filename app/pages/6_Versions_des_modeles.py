"""Page Streamlit — Versions des modèles (MLflow Model Registry)."""
from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
import streamlit as st

from commun import charger_versions_modeles, configurer_page, en_tete_laterale

configurer_page("Versions des modèles", "🗂️")
en_tete_laterale()

st.title("🗂️ Versions des modèles")
st.markdown(
    """
    Chaque entraînement enregistre une nouvelle **version** du modèle dans le
    *Model Registry* de MLflow, avec ses **hyperparamètres** et ses **métriques**
    (validation croisée et jeu de test). La version en production est désignée par
    l'alias **`champion`**.
    """
)

if st.button("🔄 Rafraîchir depuis le registry"):
    st.cache_data.clear()

versions = charger_versions_modeles()

if not versions:
    st.warning(
        "Aucune version enregistrée dans le Model Registry. Lancez d'abord "
        "l'entraînement :\n\n```bash\npython run_pipeline.py\n```"
    )
    st.stop()


def _horodatage(ms: int | None) -> str:
    """Convertit un horodatage epoch (ms) en texte lisible (UTC)."""
    if not ms:
        return "—"
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")


# ---- Synthèse ----
champion = next((v for v in versions if "champion" in v["alias"]), versions[0])
c1, c2, c3 = st.columns(3)
c1.metric("Versions enregistrées", len(versions))
c2.metric("Version champion", f"v{champion['version']}")
c3.metric(
    "ROC-AUC (test) champion",
    f"{champion['metriques'].get('test_roc_auc', float('nan')):.3f}"
    if champion["metriques"].get("test_roc_auc") is not None else "—",
)

st.divider()

# ---- Tableau récapitulatif des versions ----
st.subheader("Toutes les versions")
lignes = []
for v in versions:
    m = v["metriques"]
    lignes.append(
        {
            "Version": v["version"],
            "Alias": ", ".join(v["alias"]) or "—",
            "Algorithme": v["params"].get("meilleur_modele", "—"),
            "ROC-AUC (CV)": round(m["meilleure_cv_roc_auc"], 4)
            if m.get("meilleure_cv_roc_auc") is not None else None,
            "ROC-AUC (test)": m.get("test_roc_auc"),
            "PR-AUC (test)": m.get("test_pr_auc"),
            "F1 (au seuil)": m.get("f1_au_seuil"),
            "Créée le (UTC)": _horodatage(v["horodatage_ms"]),
        }
    )
st.dataframe(pd.DataFrame(lignes), use_container_width=True, hide_index=True)

st.divider()

# ---- Détail d'une version ----
st.subheader("Détail d'une version")
choix = st.selectbox(
    "Sélectionner une version",
    options=[v["version"] for v in versions],
    format_func=lambda n: f"v{n}" + (" (champion)" if n == champion["version"] else ""),
)
detail = next(v for v in versions if v["version"] == choix)

col_g, col_d = st.columns(2)
with col_g:
    st.markdown("**Hyperparamètres**")
    if detail["params"]:
        st.dataframe(
            pd.DataFrame(sorted(detail["params"].items()), columns=["Paramètre", "Valeur"]),
            use_container_width=True, hide_index=True,
        )
    else:
        st.info("Aucun paramètre journalisé pour cette version.")
with col_d:
    st.markdown("**Métriques**")
    if detail["metriques"]:
        st.dataframe(
            pd.DataFrame(
                [(k, round(val, 4)) for k, val in sorted(detail["metriques"].items())],
                columns=["Métrique", "Valeur"],
            ),
            use_container_width=True, hide_index=True,
        )
    else:
        st.info("Aucune métrique journalisée pour cette version.")

st.caption(f"Run MLflow source : `{detail['run_id'] or '—'}`")
