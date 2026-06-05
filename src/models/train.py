"""Entraînement, validation croisée, sélection et sauvegarde du meilleur modèle.

Chaque candidat est un pipeline scikit-learn complet (préprocesseur + classifieur)
afin que le modèle sauvegardé soit autonome et sans fuite de données. Le
déséquilibre des classes est traité via ``class_weight`` / ``scale_pos_weight``
plutôt que par rééchantillonnage. La métrique de sélection est la ROC-AUC en
validation croisée stratifiée à 5 plis. Les hyperparamètres proviennent de
``config/model_config.yaml``.
"""
from __future__ import annotations

import json

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src import config
from src.data.preprocessor import construire_preprocesseur
from src.tracking import mlflow_utils
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Correspondance entre le type déclaré dans le YAML et la classe scikit-learn.
_TYPES_MODELES = {
    "DummyClassifier": DummyClassifier,
    "LogisticRegression": LogisticRegression,
    "RandomForestClassifier": RandomForestClassifier,
    "XGBClassifier": XGBClassifier,
}


def charger_train() -> tuple[pd.DataFrame, pd.Series]:
    """Charge le jeu d'entraînement (X, y)."""
    df = pd.read_csv(config.TRAIN_CSV)
    X = df.drop(columns=[config.TARGET])
    y = df[config.TARGET]
    return X, y


def modeles_candidats() -> dict[str, Pipeline]:
    """Construit les pipelines candidats à partir de ``model_config.yaml``."""
    mc = config.MODEL_CONFIG
    prop_pos = mc["proportion_positive"]
    # scale_pos_weight ≈ ratio négatifs/positifs (~3.52) pour XGBoost
    spw = (1 - prop_pos) / prop_pos

    pipelines: dict[str, Pipeline] = {}
    for nom, spec in mc["modeles"].items():
        if not spec.get("actif", True):
            continue
        cls = _TYPES_MODELES[spec["type"]]
        params = dict(spec.get("params", {}))

        # Paramètres de reproductibilité / déséquilibre injectés dynamiquement
        if spec["type"] != "DummyClassifier" or "random_state" not in params:
            params.setdefault("random_state", config.RANDOM_STATE)
        if spec["type"] == "XGBClassifier":
            params.setdefault("scale_pos_weight", spw)

        estimateur = cls(**params)
        pipelines[nom] = Pipeline(
            [("pre", construire_preprocesseur()), ("clf", estimateur)]
        )
    return pipelines


def _params_modele(nom: str) -> dict:
    """Hyperparamètres configurés d'un candidat (depuis ``model_config.yaml``)."""
    spec = config.MODEL_CONFIG["modeles"][nom]
    params = {"type": spec["type"]}
    params.update(spec.get("params", {}))
    return params


def entrainer() -> dict:
    """Entraîne tous les candidats, sélectionne et sauvegarde le meilleur.

    Chaque candidat est journalisé dans un run MLflow imbriqué (hyperparamètres +
    métriques de validation croisée). Le meilleur modèle est ré-ajusté sur tout le
    train, sauvegardé en ``.joblib`` et **enregistré dans le Model Registry** (une
    nouvelle version, désignée par l'alias ``champion``).

    Returns:
        Le rapport de validation croisée (dictionnaire).
    """
    X, y = charger_train()
    cv = StratifiedKFold(
        n_splits=config.MODEL_CONFIG["validation_croisee"]["n_splits"],
        shuffle=config.MODEL_CONFIG["validation_croisee"]["shuffle"],
        random_state=config.RANDOM_STATE,
    )
    scoring = config.MODEL_CONFIG["validation_croisee"]["scoring"]

    client = mlflow_utils.configurer_mlflow()
    resultats: dict[str, dict] = {}
    meilleur_nom, meilleur_score, meilleur_pipe = None, -np.inf, None

    with mlflow.start_run(run_name="selection_modeles"):
        mlflow.log_params({
            "cv_n_splits": config.MODEL_CONFIG["validation_croisee"]["n_splits"],
            "cv_scoring": scoring,
            "random_state": config.RANDOM_STATE,
            "n_train": len(X),
        })

        for nom, pipe in modeles_candidats().items():
            with mlflow.start_run(run_name=nom, nested=True):
                scores = cross_val_score(pipe, X, y, cv=cv, scoring=scoring, n_jobs=-1)
                moyenne, ecart = float(scores.mean()), float(scores.std())
                mlflow.log_params(_params_modele(nom))
                mlflow.log_metric("cv_roc_auc_moyenne", moyenne)
                mlflow.log_metric("cv_roc_auc_ecart_type", ecart)
                resultats[nom] = {
                    "cv_roc_auc_moyenne": round(moyenne, 4),
                    "cv_roc_auc_ecart_type": round(ecart, 4),
                }
                logger.info("[CV] %-22s ROC-AUC = %.4f +/- %.4f", nom, moyenne, ecart)
                if nom != "baseline_dummy" and moyenne > meilleur_score:
                    meilleur_nom, meilleur_score, meilleur_pipe = nom, moyenne, pipe

        logger.info("Meilleur modèle : %s (CV ROC-AUC = %.4f)",
                    meilleur_nom, meilleur_score)

        # Ré-ajustement du meilleur modèle sur tout le train, puis sauvegarde.
        meilleur_pipe.fit(X, y)
        joblib.dump(meilleur_pipe, config.BEST_MODEL_PATH)
        logger.info("Modèle sauvegardé : %s", config.BEST_MODEL_PATH)

        # Caractéristiques du meilleur modèle attachées au run parent (= version).
        mlflow.log_param("meilleur_modele", meilleur_nom)
        mlflow.log_params({f"meilleur_{k}": v for k, v in _params_modele(meilleur_nom).items()})
        mlflow.log_metric("meilleure_cv_roc_auc", meilleur_score)

        # Enregistrement dans le Model Registry (nouvelle version + alias champion).
        mlflow.sklearn.log_model(
            meilleur_pipe,
            name="modele",
            registered_model_name=config.MLFLOW_REGISTERED_MODEL,
        )
        version = mlflow_utils.derniere_version(client)
        if version is not None:
            mlflow_utils.definir_champion(client, version)

    rapport = {
        "metrique_selection": "cv_roc_auc_moyenne",
        "meilleur_modele": meilleur_nom,
        "meilleure_cv_roc_auc": round(meilleur_score, 4),
        "candidats": resultats,
    }
    config.CV_RESULTS_PATH.write_text(
        json.dumps(rapport, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Résultats de validation croisée sauvegardés : %s",
                config.CV_RESULTS_PATH)
    return rapport


def main() -> int:
    """Point d'entrée CLI : entraîne et sélectionne le meilleur modèle."""
    entrainer()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
