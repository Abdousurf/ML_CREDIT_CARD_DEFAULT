"""Aides au suivi des expériences et au versionning des modèles via MLflow.

Backend SQLite (``config.MLFLOW_TRACKING_URI``) afin de bénéficier du **Model
Registry** : chaque entraînement enregistre une nouvelle version du modèle, et
l'alias ``champion`` désigne la version courante retenue. Les autres modules
(entraînement, évaluation, page Streamlit) passent par ces fonctions pour garder
une configuration MLflow unique.
"""
from __future__ import annotations

import mlflow
from mlflow import MlflowClient

from src import config
from src.utils.logger import get_logger

logger = get_logger(__name__)

ALIAS_CHAMPION = "champion"


def configurer_mlflow() -> MlflowClient:
    """Configure l'URI de suivi et l'expérience, renvoie un client MLflow."""
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT)
    return MlflowClient(tracking_uri=config.MLFLOW_TRACKING_URI)


def definir_champion(client: MlflowClient, version: str) -> None:
    """Pointe l'alias ``champion`` sur la version donnée du modèle enregistré."""
    client.set_registered_model_alias(
        name=config.MLFLOW_REGISTERED_MODEL, alias=ALIAS_CHAMPION, version=version
    )
    logger.info("Alias '%s' -> version %s de '%s'",
                ALIAS_CHAMPION, version, config.MLFLOW_REGISTERED_MODEL)


def run_champion(client: MlflowClient) -> str | None:
    """Renvoie le ``run_id`` de la version désignée par l'alias ``champion``."""
    try:
        mv = client.get_model_version_by_alias(
            config.MLFLOW_REGISTERED_MODEL, ALIAS_CHAMPION
        )
        return mv.run_id
    except Exception as e:  # noqa: BLE001 — alias/modèle absent
        logger.warning("Alias '%s' introuvable : %s", ALIAS_CHAMPION, e)
        return None


def derniere_version(client: MlflowClient) -> str | None:
    """Renvoie le numéro de la version la plus récente du modèle enregistré."""
    versions = client.search_model_versions(
        f"name='{config.MLFLOW_REGISTERED_MODEL}'"
    )
    if not versions:
        return None
    return max(versions, key=lambda v: int(v.version)).version


def lister_versions() -> list[dict]:
    """Récapitule les versions du modèle enregistré pour affichage.

    Pour chaque version : numéro, alias, horodatage, et les paramètres / métriques
    du run MLflow source. Renvoie une liste triée de la plus récente à la plus
    ancienne. Liste vide si le registry ne contient pas (encore) le modèle.
    """
    client = MlflowClient(tracking_uri=config.MLFLOW_TRACKING_URI)
    try:
        versions = client.search_model_versions(
            f"name='{config.MLFLOW_REGISTERED_MODEL}'"
        )
    except Exception as e:  # noqa: BLE001 — registry absent / modèle jamais enregistré
        logger.warning("Lecture du registry impossible : %s", e)
        return []

    # Les alias sont stockés au niveau du modèle enregistré (non hydratés par la
    # recherche de versions). On les récupère une fois puis on les associe.
    alias_par_version: dict[str, list[str]] = {}
    try:
        modele = client.get_registered_model(config.MLFLOW_REGISTERED_MODEL)
        for al in modele.aliases or {}:
            alias_par_version.setdefault(modele.aliases[al], []).append(al)
    except Exception as e:  # noqa: BLE001
        logger.warning("Lecture des alias impossible : %s", e)

    recap: list[dict] = []
    for v in versions:
        params, metriques = {}, {}
        if v.run_id:
            try:
                run = client.get_run(v.run_id)
                params = dict(run.data.params)
                metriques = dict(run.data.metrics)
            except Exception as e:  # noqa: BLE001 — run purgé/introuvable
                logger.warning("Run %s introuvable : %s", v.run_id, e)
        recap.append(
            {
                "version": int(v.version),
                "alias": alias_par_version.get(v.version, []),
                "horodatage_ms": v.creation_timestamp,
                "run_id": v.run_id,
                "params": params,
                "metriques": metriques,
            }
        )
    return sorted(recap, key=lambda d: d["version"], reverse=True)
