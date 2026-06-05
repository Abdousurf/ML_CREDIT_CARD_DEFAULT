"""Ingénierie des caractéristiques (feature engineering).

Transformations SANS état, appliquées ligne par ligne — donc sans fuite de
données (« data leakage ») et sûres à appliquer avant la séparation train/test :

  - ``nettoyer_donnees`` : replie les codes de catégories non documentés ;
  - ``ajouter_caracteristiques`` : crée les variables dérivées (taux
    d'utilisation, moyennes, signaux de retard de paiement, etc.).

Les transformations AVEC état (imputation, mise à l'échelle, encodage one-hot)
vivent dans :mod:`src.data.preprocessor` à l'intérieur du pipeline scikit-learn.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config

# Caractéristiques numériques créées ici — ajoutées aux colonnes du préprocesseur.
CARACTERISTIQUES_DERIVEES = [
    "montant_facture_moyen",
    "montant_paye_moyen",
    "montant_paye_total",
    "taux_utilisation_credit",
    "nb_mois_retard",
    "retard_max",
    "ratio_paiement_facture",
]


def nettoyer_donnees(df: pd.DataFrame) -> pd.DataFrame:
    """Replie les codes de catégories non documentés dans « autres ». Sans état.

    - ``EDUCATION`` : les codes 0, 5, 6 → 4 (autres) ;
    - ``MARRIAGE`` : le code 0 → 3 (autres).
    """
    df = df.copy()
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    return df


def ajouter_caracteristiques(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute les caractéristiques numériques dérivées. Sans état / ligne à ligne.

    Les ratios peuvent produire des valeurs infinies ou NaN (division par zéro) ;
    elles sont remplacées par NaN et seront imputées dans le pipeline.
    """
    df = df.copy()
    facture = df[config.BILL_COLS]
    montant_paye = df[config.PAY_AMT_COLS]
    statut_paiement = df[config.PAY_COLS]

    df["montant_facture_moyen"] = facture.mean(axis=1)
    df["montant_paye_moyen"] = montant_paye.mean(axis=1)
    df["montant_paye_total"] = montant_paye.sum(axis=1)

    # Taux d'utilisation : facture moyenne rapportée à la limite de crédit
    df["taux_utilisation_credit"] = (
        df["montant_facture_moyen"] / df["LIMIT_BAL"].replace(0, np.nan)
    )

    # Signaux de défaillance issus du statut de remboursement (>0 = mois de retard)
    df["nb_mois_retard"] = (statut_paiement > 0).sum(axis=1)
    df["retard_max"] = statut_paiement.max(axis=1)

    # Part de la facture effectivement remboursée
    facture_totale = facture.sum(axis=1).replace(0, np.nan)
    df["ratio_paiement_facture"] = montant_paye.sum(axis=1) / facture_totale

    df = df.replace([np.inf, -np.inf], np.nan)
    return df


def preparer(df: pd.DataFrame) -> pd.DataFrame:
    """Pipeline sans état complet : nettoyage + création de caractéristiques."""
    return ajouter_caracteristiques(nettoyer_donnees(df))


def colonnes_caracteristiques() -> tuple[list[str], list[str]]:
    """Renvoie le couple ``(colonnes_numeriques, colonnes_categorielles)``."""
    numeriques = config.NUMERIC_COLS + CARACTERISTIQUES_DERIVEES
    categorielles = config.CATEGORICAL_COLS
    return numeriques, categorielles
