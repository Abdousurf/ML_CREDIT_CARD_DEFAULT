"""Script d'évaluation — point d'entrée en ligne de commande.

Évalue le meilleur modèle sauvegardé sur le jeu de test et produit les métriques
et figures dans ``reports/``.

Usage :
    python scripts/evaluate.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.evaluate import evaluer  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

logger = get_logger("scripts.evaluate")


def main() -> int:
    logger.info("Démarrage de l'évaluation ...")
    evaluer()
    logger.info("Évaluation terminée.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
