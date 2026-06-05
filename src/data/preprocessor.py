"""Prétraitement avec état et séparation train/test.

Ce module fournit :

  - ``construire_preprocesseur`` : un ``ColumnTransformer`` scikit-learn (imputation
    + mise à l'échelle des numériques, encodage one-hot des catégorielles). Il est
    ajusté uniquement sur les données d'entraînement, à l'intérieur du pipeline du
    modèle, garantissant l'absence de fuite de données ;
  - ``creer_jeux`` : applique les transformations sans état, réalise la séparation
    stratifiée train/test et écrit les CSV traités.
"""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config
from src.data.data_loader import charger_donnees_brutes
from src.features.feature_engineering import colonnes_caracteristiques, preparer
from src.utils.logger import get_logger

logger = get_logger(__name__)


def construire_preprocesseur() -> ColumnTransformer:
    """Construit le préprocesseur avec état (ajusté sur le train uniquement)."""
    numeriques, categorielles = colonnes_caracteristiques()

    pipe_numerique = Pipeline(
        steps=[
            ("imputation", SimpleImputer(strategy="median")),
            ("mise_a_l_echelle", StandardScaler()),
        ]
    )
    pipe_categorielle = Pipeline(
        steps=[
            ("imputation", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", pipe_numerique, numeriques),
            ("cat", pipe_categorielle, categorielles),
        ]
    )


def creer_jeux() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Charge les données brutes, prépare les variables, sépare et sauvegarde.

    Returns:
        Le couple ``(train, test)`` sous forme de DataFrames.
    """
    df = charger_donnees_brutes()
    if config.ID_COL in df.columns:
        df = df.drop(columns=[config.ID_COL])
    df = preparer(df)

    X = df.drop(columns=[config.TARGET])
    y = df[config.TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.TEST_SIZE,
        stratify=y,
        random_state=config.RANDOM_STATE,
    )

    train = X_train.copy()
    train[config.TARGET] = y_train.values
    test = X_test.copy()
    test[config.TARGET] = y_test.values

    train.to_csv(config.TRAIN_CSV, index=False)
    test.to_csv(config.TEST_CSV, index=False)
    logger.info("Jeu d'entraînement sauvegardé : %s (forme=%s)",
                config.TRAIN_CSV, train.shape)
    logger.info("Jeu de test sauvegardé : %s (forme=%s)",
                config.TEST_CSV, test.shape)
    logger.info("Proportion de défauts — train : %.4f | test : %.4f",
                y_train.mean(), y_test.mean())
    return train, test


def main() -> int:
    """Point d'entrée CLI : crée les jeux train/test."""
    creer_jeux()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
