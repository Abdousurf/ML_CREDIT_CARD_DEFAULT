"""Orchestrateur de bout en bout : exécute tout le pipeline ML dans l'ordre.

    python run_pipeline.py

Équivalent à enchaîner :
    téléchargement → EDA → prétraitement/séparation → entraînement → évaluation

Chaque étape est idempotente ; le téléchargement est ignoré si un cache existe.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.data.data_loader import telecharger_donnees  # noqa: E402
from src.data.preprocessor import creer_jeux  # noqa: E402
from src.data.validation import executer_validation  # noqa: E402
from src.models.evaluate import evaluer  # noqa: E402
from src.models.train import entrainer  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402
from src.visualization.eda import executer_eda  # noqa: E402

logger = get_logger("run_pipeline")


def main() -> int:
    etapes = [
        ("Téléchargement des données", lambda: (telecharger_donnees(), 0)[1]),
        ("Validation des données (Great Expectations)", executer_validation),
        ("Analyse exploratoire (EDA)", lambda: (executer_eda(), 0)[1]),
        ("Prétraitement / séparation", lambda: (creer_jeux(), 0)[1]),
        ("Entraînement + sélection", lambda: (entrainer(), 0)[1]),
        ("Évaluation", lambda: (evaluer(), 0)[1]),
    ]
    n = len(etapes)
    for i, (nom, fn) in enumerate(etapes, 1):
        logger.info("=" * 60)
        logger.info("[%d/%d] %s", i, n, nom)
        logger.info("=" * 60)
        rc = fn()
        if rc:
            logger.error("Abandon : l'étape « %s » a renvoyé %s", nom, rc)
            return rc
    logger.info("Pipeline complet terminé avec succès.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
