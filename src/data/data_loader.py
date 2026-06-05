"""Acquisition et chargement des données.

Récupère le jeu de données UCI « Default of Credit Card Clients » (id=350).
Essaie d'abord le paquet ``ucimlrepo`` (récupération reproductible via l'API),
puis bascule sur l'URL Excel publique en cas d'échec. Les noms de colonnes sont
standardisés et un CSV propre est écrit dans ``data/raw/``.
"""
from __future__ import annotations

import pandas as pd

from src import config
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _standardiser_colonnes(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise les noms de colonnes entre les deux sources possibles."""
    renommage = {
        "default payment next month": config.TARGET,
        "default.payment.next.month": config.TARGET,
        "Y": config.TARGET,
        "PAY_1": "PAY_0",  # certaines sources renomment PAY_0
    }
    df = df.rename(columns=renommage)
    df.columns = [c.strip() for c in df.columns]
    return df


def _recuperer_via_ucimlrepo() -> pd.DataFrame:
    """Récupère les données via l'API ``ucimlrepo`` (id=350)."""
    from ucimlrepo import fetch_ucirepo

    ds = fetch_ucirepo(id=config.UCI_DATASET_ID)
    df = pd.concat([ds.data.features, ds.data.targets], axis=1)
    df = _standardiser_colonnes(df)
    if config.TARGET not in df.columns:
        df = df.rename(columns={df.columns[-1]: config.TARGET})
    df.insert(0, config.ID_COL, range(1, len(df) + 1))
    return df


def _recuperer_via_excel() -> pd.DataFrame:
    """Récupère les données depuis le fichier Excel hébergé par UCI."""
    url = (
        "https://archive.ics.uci.edu/ml/machine-learning-databases/00350/"
        "default%20of%20credit%20card%20clients.xls"
    )
    df = pd.read_excel(url, header=1)
    df = df.rename(columns={"default payment next month": config.TARGET})
    df = _standardiser_colonnes(df)
    return df


def telecharger_donnees(forcer: bool = False) -> pd.DataFrame:
    """Télécharge et met en cache le jeu de données brut.

    Args:
        forcer: si ``True``, re-télécharge même si un cache existe.

    Returns:
        Le DataFrame brut.

    Raises:
        RuntimeError: si toutes les méthodes de récupération échouent.
    """
    if config.RAW_CSV.exists() and not forcer:
        logger.info("Données brutes déjà présentes : %s", config.RAW_CSV)
        return pd.read_csv(config.RAW_CSV)

    df = None
    for nom, fn in (("ucimlrepo", _recuperer_via_ucimlrepo),
                    ("excel", _recuperer_via_excel)):
        try:
            logger.info("Tentative de récupération via %s ...", nom)
            df = fn()
            logger.info("Succès via %s : forme=%s", nom, df.shape)
            break
        except Exception as e:  # noqa: BLE001
            logger.warning("Échec de la récupération via %s : %s", nom, e)

    if df is None:
        raise RuntimeError("Toutes les méthodes de récupération ont échoué.")

    df.to_csv(config.RAW_CSV, index=False)
    logger.info("Données sauvegardées : %s (forme=%s)", config.RAW_CSV, df.shape)
    return df


def charger_donnees_brutes() -> pd.DataFrame:
    """Charge le CSV brut, en le téléchargeant au besoin."""
    if not config.RAW_CSV.exists():
        return telecharger_donnees()
    return pd.read_csv(config.RAW_CSV)


def main() -> int:
    """Point d'entrée CLI : télécharge les données brutes."""
    df = telecharger_donnees()
    repartition = df[config.TARGET].value_counts(normalize=True)
    logger.info("Répartition de la cible :\n%s", repartition)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
