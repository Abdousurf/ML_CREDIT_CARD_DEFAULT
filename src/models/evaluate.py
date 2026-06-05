"""Évaluation du meilleur modèle sauvegardé sur le jeu de test.

Écrit ``reports/metrics.json`` ainsi que les figures : courbe ROC, courbe
précision-rappel, matrice de confusion et importance des variables. Le seuil
de décision opérationnel est choisi pour maximiser le score F1.
"""
from __future__ import annotations

import json

import joblib
import matplotlib
import mlflow

matplotlib.use("Agg")  # backend sans interface graphique
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src import config
from src.tracking import mlflow_utils
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _sauvegarder(fig, nom: str) -> None:
    chemin = config.FIGURES_DIR / nom
    fig.savefig(chemin, dpi=110, bbox_inches="tight")
    plt.close(fig)
    logger.info("Figure : %s", chemin.name)


def seuil_f1_optimal(y_true, y_proba) -> float:
    """Renvoie le seuil de décision qui maximise le score F1."""
    prec, rec, thr = precision_recall_curve(y_true, y_proba)
    f1 = (2 * prec * rec) / (prec + rec + 1e-12)
    return float(thr[np.argmax(f1[:-1])])


def evaluer() -> dict:
    """Évalue le modèle sur le test, écrit les métriques et les figures.

    Returns:
        Le dictionnaire des métriques.
    """
    modele = joblib.load(config.BEST_MODEL_PATH)
    test = pd.read_csv(config.TEST_CSV)
    X_test = test.drop(columns=[config.TARGET])
    y_test = test[config.TARGET].values

    y_proba = modele.predict_proba(X_test)[:, 1]

    roc_auc = roc_auc_score(y_test, y_proba)
    pr_auc = average_precision_score(y_test, y_proba)

    seuil = seuil_f1_optimal(y_test, y_proba)
    y_pred = (y_proba >= seuil).astype(int)
    f1 = f1_score(y_test, y_pred)
    rapport = classification_report(
        y_test, y_pred, output_dict=True,
        target_names=["aucun_defaut", "defaut"],
    )
    cm = confusion_matrix(y_test, y_pred)

    metriques = {
        "test_roc_auc": round(float(roc_auc), 4),
        "test_pr_auc": round(float(pr_auc), 4),
        "seuil_operationnel": round(seuil, 4),
        "f1_au_seuil": round(float(f1), 4),
        "precision_defaut": round(rapport["defaut"]["precision"], 4),
        "rappel_defaut": round(rapport["defaut"]["recall"], 4),
        "exactitude": round(rapport["accuracy"], 4),
        "matrice_confusion": cm.tolist(),
    }
    config.METRICS_PATH.write_text(
        json.dumps(metriques, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Métriques :\n%s", json.dumps(metriques, indent=2, ensure_ascii=False))

    # ---- Courbe ROC ----
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"ROC (AUC={roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set_xlabel("Taux de faux positifs")
    ax.set_ylabel("Taux de vrais positifs")
    ax.set_title("Courbe ROC — jeu de test")
    ax.legend()
    _sauvegarder(fig, "06_courbe_roc.png")

    # ---- Courbe précision-rappel ----
    prec, rec, _ = precision_recall_curve(y_test, y_proba)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(rec, prec, label=f"PR (AP={pr_auc:.3f})")
    ax.axhline(y_test.mean(), ls="--", color="gray", label="référence")
    ax.set_xlabel("Rappel")
    ax.set_ylabel("Précision")
    ax.set_title("Courbe précision-rappel — jeu de test")
    ax.legend()
    _sauvegarder(fig, "07_courbe_precision_rappel.png")

    # ---- Matrice de confusion ----
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center",
                color="white" if v > cm.max() / 2 else "black")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["aucun défaut", "défaut"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["aucun défaut", "défaut"])
    ax.set_xlabel("Prédit"); ax.set_ylabel("Réel")
    ax.set_title(f"Matrice de confusion (seuil={seuil:.3f})")
    fig.colorbar(im, shrink=0.7)
    _sauvegarder(fig, "08_matrice_confusion.png")

    # ---- Importance des variables (si disponible) ----
    try:
        clf = modele.named_steps["clf"]
        pre = modele.named_steps["pre"]
        noms = pre.get_feature_names_out()
        importances = getattr(clf, "feature_importances_", None)
        if importances is not None:
            ordre = np.argsort(importances)[::-1][:15]
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.barh([noms[i] for i in ordre][::-1],
                    [importances[i] for i in ordre][::-1])
            ax.set_title("Top 15 des variables les plus importantes")
            _sauvegarder(fig, "09_importance_variables.png")
    except Exception as e:  # noqa: BLE001
        logger.warning("Figure d'importance des variables ignorée : %s", e)

    _journaliser_mlflow(metriques)
    return metriques


def _journaliser_mlflow(metriques: dict) -> None:
    """Rattache les métriques de test (+ artefacts) au run de la version champion.

    Sans modèle enregistré (alias ``champion`` absent), l'étape est ignorée
    silencieusement : l'évaluation reste utilisable hors MLflow.
    """
    client = mlflow_utils.configurer_mlflow()
    run_id = mlflow_utils.run_champion(client)
    if run_id is None:
        logger.warning("Aucune version champion : métriques de test non journalisées dans MLflow.")
        return

    # Clés déjà parlantes (test_roc_auc, f1_au_seuil, ...) : journalisées telles quelles.
    metriques_scalaires = {
        k: v for k, v in metriques.items() if isinstance(v, (int, float))
    }
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics(metriques_scalaires)
        if config.METRICS_PATH.exists():
            mlflow.log_artifact(str(config.METRICS_PATH), artifact_path="evaluation")
        for nom_fig in ("06_courbe_roc.png", "07_courbe_precision_rappel.png",
                        "08_matrice_confusion.png", "09_importance_variables.png"):
            chemin = config.FIGURES_DIR / nom_fig
            if chemin.exists():
                mlflow.log_artifact(str(chemin), artifact_path="figures")
    logger.info("Métriques de test journalisées dans MLflow (run %s).", run_id)


def main() -> int:
    """Point d'entrée CLI : évalue le modèle."""
    evaluer()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
