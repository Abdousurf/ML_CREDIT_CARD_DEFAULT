"""Script de déploiement — empaquette le modèle et ses métadonnées.

Vérifie qu'un modèle entraîné et des métriques existent, contrôle un seuil
minimal de qualité (ROC-AUC), puis crée une archive de release contenant le
modèle, les métriques et les résultats de validation croisée. Cette archive est
prête à être versionnée ou déposée sur un registre d'artefacts.

Usage :
    python scripts/deploy.py --min-roc-auc 0.75
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

logger = get_logger("scripts.deploy")


def main() -> int:
    ap = argparse.ArgumentParser(description="Empaquette le modèle pour déploiement.")
    ap.add_argument("--min-roc-auc", type=float, default=0.75,
                    help="ROC-AUC minimale requise sur le test pour déployer")
    ap.add_argument("--sortie", default="dist", help="Dossier de l'archive de release")
    args = ap.parse_args()

    # 1. Vérifications préalables
    if not config.BEST_MODEL_PATH.exists():
        logger.error("Aucun modèle trouvé : %s. Lancez d'abord l'entraînement.",
                     config.BEST_MODEL_PATH)
        return 1
    if not config.METRICS_PATH.exists():
        logger.error("Aucune métrique trouvée : %s. Lancez d'abord l'évaluation.",
                     config.METRICS_PATH)
        return 1

    metriques = json.loads(config.METRICS_PATH.read_text(encoding="utf-8"))
    roc_auc = metriques.get("test_roc_auc", 0.0)

    # 2. Contrôle qualité
    if roc_auc < args.min_roc_auc:
        logger.error("ROC-AUC=%.4f < seuil minimal %.4f — déploiement refusé.",
                     roc_auc, args.min_roc_auc)
        return 1
    logger.info("Contrôle qualité réussi : ROC-AUC=%.4f ≥ %.4f", roc_auc, args.min_roc_auc)

    # 3. Création de l'archive de release
    dist = config.ROOT / args.sortie
    release = dist / f"modele_v{config.CONFIG['projet']['version']}"
    release.mkdir(parents=True, exist_ok=True)

    shutil.copy2(config.BEST_MODEL_PATH, release / config.BEST_MODEL_PATH.name)
    shutil.copy2(config.METRICS_PATH, release / config.METRICS_PATH.name)
    if config.CV_RESULTS_PATH.exists():
        shutil.copy2(config.CV_RESULTS_PATH, release / config.CV_RESULTS_PATH.name)

    archive = shutil.make_archive(str(release), "zip", root_dir=release)
    logger.info("Archive de release créée : %s", archive)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
