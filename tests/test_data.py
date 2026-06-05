"""Tests des transformations de données et de l'ingénierie de caractéristiques."""
from __future__ import annotations

import numpy as np

from src.features.feature_engineering import (
    CARACTERISTIQUES_DERIVEES,
    ajouter_caracteristiques,
    nettoyer_donnees,
    preparer,
)


def test_nettoyage_replie_categories_non_documentees(df_brut_factice):
    """EDUCATION 0/5/6 → 4 et MARRIAGE 0 → 3."""
    propre = nettoyer_donnees(df_brut_factice)
    assert set(propre["EDUCATION"].unique()).issubset({1, 2, 3, 4})
    assert set(propre["MARRIAGE"].unique()).issubset({1, 2, 3})


def test_nettoyage_sans_effet_de_bord(df_brut_factice):
    """La fonction ne modifie pas le DataFrame d'origine (sans état)."""
    avant = df_brut_factice.copy()
    nettoyer_donnees(df_brut_factice)
    assert df_brut_factice.equals(avant)


def test_ajout_caracteristiques_cree_les_colonnes(df_brut_factice):
    """Toutes les variables dérivées attendues sont présentes."""
    enrichi = ajouter_caracteristiques(df_brut_factice)
    for col in CARACTERISTIQUES_DERIVEES:
        assert col in enrichi.columns


def test_pas_de_valeurs_infinies(df_brut_factice):
    """Les ratios infinis sont remplacés par NaN (gérés ensuite par imputation)."""
    enrichi = preparer(df_brut_factice)
    valeurs = enrichi[CARACTERISTIQUES_DERIVEES].to_numpy(dtype=float)
    assert not np.isinf(valeurs).any()


def test_nb_mois_retard_coherent(df_brut_factice):
    """Le nombre de mois de retard est compris entre 0 et 6."""
    enrichi = ajouter_caracteristiques(df_brut_factice)
    assert enrichi["nb_mois_retard"].between(0, 6).all()
