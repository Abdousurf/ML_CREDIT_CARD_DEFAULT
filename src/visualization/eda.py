"""Analyse exploratoire des données (EDA).

Génère des statistiques descriptives et des figures dans ``reports/figures/``,
et écrit un résumé textuel dans ``reports/eda_summary.txt``. Pure analyse — aucun
risque de fuite de données puisque l'on ne fait que décrire le jeu complet (la
séparation train/test a lieu dans :mod:`src.data.preprocessor`).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # backend sans interface graphique
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src import config
from src.data.data_loader import charger_donnees_brutes
from src.utils.logger import get_logger

logger = get_logger(__name__)
sns.set_theme(style="whitegrid")


def _sauvegarder(fig, nom: str) -> None:
    chemin = config.FIGURES_DIR / nom
    fig.savefig(chemin, dpi=110, bbox_inches="tight")
    plt.close(fig)
    logger.info("Figure : %s", chemin.name)


def executer_eda() -> str:
    """Réalise l'EDA, produit les figures et renvoie le résumé textuel."""
    df = charger_donnees_brutes()
    lignes: list[str] = []

    def journaliser(msg: str = "") -> None:
        logger.info(msg) if msg else None
        lignes.append(msg)

    journaliser("=== Défaut de carte de crédit — Résumé de l'EDA ===")
    journaliser(f"Forme : {df.shape}")
    journaliser(f"Valeurs manquantes (total) : {df.isnull().sum().sum()}")
    journaliser(f"Lignes dupliquées : {df.duplicated().sum()}")
    journaliser("")

    # Équilibre de la cible
    bal = df[config.TARGET].value_counts(normalize=True).sort_index()
    journaliser("Équilibre de la cible (default_payment_next_month) :")
    journaliser(f"  0 (aucun défaut) : {bal.get(0, 0):.4f}")
    journaliser(f"  1 (défaut)       : {bal.get(1, 0):.4f}")
    journaliser("")

    # Particularités des variables catégorielles
    for col in config.CATEGORICAL_COLS:
        journaliser(f"Effectifs {col} : {df[col].value_counts().sort_index().to_dict()}")
    journaliser("")

    # Taux de défaut par segment
    for col in ["SEX", "EDUCATION", "MARRIAGE", "PAY_0"]:
        taux = df.groupby(col)[config.TARGET].mean().round(3)
        journaliser(f"Taux de défaut par {col} : {taux.to_dict()}")
    journaliser("")

    # ---- Figures ----
    # 1. Distribution de la cible
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.countplot(x=config.TARGET, data=df, ax=ax)
    ax.set_title("Distribution de la cible")
    ax.set_xticklabels(["Aucun défaut (0)", "Défaut (1)"])
    _sauvegarder(fig, "01_distribution_cible.png")

    # 2. Limite de crédit selon la cible
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.boxplot(x=config.TARGET, y="LIMIT_BAL", data=df, ax=ax)
    ax.set_title("Limite de crédit selon le statut de défaut")
    _sauvegarder(fig, "02_limite_credit_par_cible.png")

    # 3. Taux de défaut par statut de remboursement récent (PAY_0)
    fig, ax = plt.subplots(figsize=(7, 4))
    df.groupby("PAY_0")[config.TARGET].mean().plot(kind="bar", ax=ax)
    ax.set_title("Taux de défaut par statut de remboursement récent (PAY_0)")
    ax.set_ylabel("Taux de défaut")
    _sauvegarder(fig, "03_taux_defaut_par_pay0.png")

    # 4. Distribution de l'âge selon la cible
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(data=df, x="AGE", hue=config.TARGET, bins=30, kde=True, ax=ax)
    ax.set_title("Distribution de l'âge selon le statut de défaut")
    _sauvegarder(fig, "04_age_par_cible.png")

    # 5. Carte de corrélation (numérique)
    fig, ax = plt.subplots(figsize=(12, 10))
    corr = df.drop(columns=[config.ID_COL], errors="ignore").corr()
    sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax, cbar_kws={"shrink": 0.6})
    ax.set_title("Carte de corrélation")
    _sauvegarder(fig, "05_carte_correlation.png")

    # Principales corrélations avec la cible
    corr_cible = corr[config.TARGET].drop(config.TARGET).sort_values(
        key=abs, ascending=False
    )
    journaliser("Top 10 des variables corrélées à la cible :")
    journaliser(corr_cible.head(10).round(3).to_string())

    resume = "\n".join(lignes)
    (config.REPORTS_DIR / "eda_summary.txt").write_text(resume, encoding="utf-8")
    logger.info("Résumé EDA sauvegardé : %s", config.REPORTS_DIR / "eda_summary.txt")
    return resume


def main() -> int:
    """Point d'entrée CLI : exécute l'EDA."""
    executer_eda()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
