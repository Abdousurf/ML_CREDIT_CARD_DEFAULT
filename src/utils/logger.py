"""Utilitaire de journalisation partagé.

Fournit ``get_logger(nom)`` qui renvoie un logger configuré écrivant à la fois
dans la console et dans ``logs/credit_default.log``. Tous les modules du projet
utilisent ce logger pour une trace homogène.
"""
from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

from src import config

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# Garde une trace des loggers déjà configurés pour éviter les handlers en double.
_loggers_configures: set[str] = set()


def get_logger(nom: str = "credit_default") -> logging.Logger:
    """Renvoie un logger configuré (console + fichier rotatif).

    Args:
        nom: nom du logger, généralement ``__name__`` du module appelant.

    Returns:
        Une instance de :class:`logging.Logger` prête à l'emploi.
    """
    logger = logging.getLogger(nom)
    if nom in _loggers_configures:
        return logger

    logger.setLevel(config.LOG_LEVEL)
    formatter = logging.Formatter(_FORMAT, datefmt=_DATE_FORMAT)

    # Handler console
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(console)

    # Handler fichier (rotation à 2 Mo, 3 sauvegardes)
    fichier = config.LOGS_DIR / config.LOG_FILE
    file_handler = RotatingFileHandler(
        fichier, maxBytes=2_000_000, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    logger.propagate = False
    _loggers_configures.add(nom)
    return logger
