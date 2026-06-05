"""Détection de dérive des données (data drift).

Implémente l'indice de stabilité de population (PSI, *Population Stability Index*),
une mesure standard en risque de crédit pour comparer la distribution d'une
variable entre une période de référence (entraînement) et une période courante
(données de production). Interprétation usuelle :

  - PSI < 0.1  : pas de changement significatif ;
  - 0.1 ≤ PSI < 0.25 : changement modéré, à surveiller ;
  - PSI ≥ 0.25 : changement majeur, ré-entraînement recommandé.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)

# Seuils d'interprétation du PSI
SEUIL_MODERE = 0.10
SEUIL_MAJEUR = 0.25


def psi(reference: np.ndarray, courant: np.ndarray, n_bins: int = 10) -> float:
    """Calcule le PSI entre deux échantillons d'une variable continue.

    Args:
        reference: valeurs de référence (ex. jeu d'entraînement).
        courant: valeurs courantes (ex. données de production).
        n_bins: nombre de quantiles pour le découpage.

    Returns:
        La valeur du PSI (float, ≥ 0).
    """
    reference = np.asarray(reference, dtype=float)
    courant = np.asarray(courant, dtype=float)

    # Bornes basées sur les quantiles de la référence
    quantiles = np.linspace(0, 1, n_bins + 1)
    bornes = np.unique(np.quantile(reference, quantiles))
    if len(bornes) < 2:  # variable constante
        return 0.0
    bornes[0], bornes[-1] = -np.inf, np.inf

    ref_pct = np.histogram(reference, bins=bornes)[0] / len(reference)
    cur_pct = np.histogram(courant, bins=bornes)[0] / len(courant)

    # Évite log(0) avec un epsilon
    eps = 1e-6
    ref_pct = np.clip(ref_pct, eps, None)
    cur_pct = np.clip(cur_pct, eps, None)

    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def interpreter(valeur_psi: float) -> str:
    """Traduit une valeur de PSI en niveau de dérive lisible."""
    if valeur_psi < SEUIL_MODERE:
        return "stable"
    if valeur_psi < SEUIL_MAJEUR:
        return "dérive modérée"
    return "dérive majeure"


def detecter_derive(
    reference: pd.DataFrame, courant: pd.DataFrame, colonnes: list[str] | None = None
) -> pd.DataFrame:
    """Calcule le PSI de chaque colonne numérique entre deux jeux de données.

    Args:
        reference: DataFrame de référence.
        courant: DataFrame courant.
        colonnes: colonnes à analyser ; par défaut toutes les numériques communes.

    Returns:
        Un DataFrame trié par PSI décroissant avec colonnes ``variable``,
        ``psi`` et ``niveau``.
    """
    if colonnes is None:
        colonnes = [
            c for c in reference.select_dtypes("number").columns
            if c in courant.columns
        ]

    lignes = []
    for col in colonnes:
        valeur = psi(reference[col].dropna().values, courant[col].dropna().values)
        lignes.append(
            {"variable": col, "psi": round(valeur, 4), "niveau": interpreter(valeur)}
        )

    resultat = pd.DataFrame(lignes).sort_values("psi", ascending=False)
    n_alertes = (resultat["psi"] >= SEUIL_MODERE).sum()
    logger.info("Détection de dérive : %d/%d variables au-dessus du seuil modéré",
                n_alertes, len(resultat))
    return resultat.reset_index(drop=True)
