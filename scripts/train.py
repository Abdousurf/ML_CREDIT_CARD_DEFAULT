"""Script d'entraînement — point d'entrée en ligne de commande.

Prépare les données (téléchargement + séparation train/test si nécessaire) puis
entraîne, sélectionne et sauvegarde le meilleur modèle.

Usage :
    python scripts/train.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# Permet d'importer le package ``src`` quel que soit le dossier d'exécution.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.preprocessor import creer_jeux  # noqa: E402
from src.models.train import entrainer  # noqa: E402
from src import config  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

logger = get_logger("scripts.train")


def main() -> int:
    if not (config.TRAIN_CSV.exists() and config.TEST_CSV.exists()):
        logger.info("Jeux train/test absents — création en cours ...")
        creer_jeux()
    logger.info("Démarrage de l'entraînement ...")
    entrainer()
    logger.info("Entraînement terminé.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
