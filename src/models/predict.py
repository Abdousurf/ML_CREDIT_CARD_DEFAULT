"""Inférence : scoring de nouveaux clients avec le modèle sauvegardé.

Les appelants fournissent des lignes au format BRUT (les 23 variables d'origine).
Le même nettoyage et la même ingénierie de caractéristiques que pour
l'entraînement sont appliqués, puis le pipeline persistant gère l'imputation, la
mise à l'échelle et l'encodage — aucun prétraitement manuel n'est nécessaire.

Usage :
    python -m src.models.predict --input clients.csv --output predictions.csv
    python -m src.models.predict --demo
"""
from __future__ import annotations

import argparse
import json
from functools import lru_cache

import joblib
import pandas as pd

from src import config
from src.features.feature_engineering import preparer
from src.utils.logger import get_logger

logger = get_logger(__name__)

VARIABLES_BRUTES = (
    ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"]
    + config.PAY_COLS
    + config.BILL_COLS
    + config.PAY_AMT_COLS
)


@lru_cache(maxsize=1)
def charger_modele():
    """Charge (et met en cache) le pipeline du modèle sauvegardé."""
    return joblib.load(config.BEST_MODEL_PATH)


def seuil_par_defaut() -> float:
    """Récupère le seuil opérationnel depuis ``metrics.json`` (sinon 0.5)."""
    try:
        return json.loads(config.METRICS_PATH.read_text(encoding="utf-8"))[
            "seuil_operationnel"
        ]
    except Exception:  # noqa: BLE001
        return 0.5


def scorer(df_brut: pd.DataFrame, seuil: float | None = None) -> pd.DataFrame:
    """Renvoie un tableau avec la probabilité de défaut et l'étiquette prédite.

    Args:
        df_brut: DataFrame contenant les variables brutes.
        seuil: seuil de décision ; par défaut, le seuil F1-optimal sauvegardé.

    Returns:
        Un DataFrame avec ``probabilite_defaut`` et ``defaut_predit``.
    """
    modele = charger_modele()
    if seuil is None:
        seuil = seuil_par_defaut()

    variables = preparer(df_brut.copy())
    manquantes = [c for c in VARIABLES_BRUTES if c not in variables.columns]
    if manquantes:
        raise ValueError(f"Colonnes requises manquantes : {manquantes}")

    proba = modele.predict_proba(variables)[:, 1]
    resultat = pd.DataFrame(
        {
            "probabilite_defaut": proba.round(4),
            "defaut_predit": (proba >= seuil).astype(int),
        }
    )
    if config.ID_COL in df_brut.columns:
        resultat.insert(0, config.ID_COL, df_brut[config.ID_COL].values)
    return resultat


def main() -> int:
    """Point d'entrée CLI pour scorer un fichier ou une démonstration."""
    ap = argparse.ArgumentParser(description="Scoring du risque de défaut.")
    ap.add_argument("--input", help="CSV de clients bruts à scorer")
    ap.add_argument("--output", default="predictions.csv", help="Fichier de sortie")
    ap.add_argument("--threshold", type=float, default=None,
                    help="Seuil de décision (défaut : F1-optimal de metrics.json)")
    ap.add_argument("--demo", action="store_true",
                    help="Score 10 lignes échantillonnées du jeu brut")
    args = ap.parse_args()

    if args.demo:
        df = pd.read_csv(config.RAW_CSV).sample(10, random_state=0)
        resultat = scorer(df, args.threshold)
        if config.TARGET in df.columns:
            resultat["reel"] = df[config.TARGET].values
        logger.info("Résultats de la démonstration :\n%s",
                    resultat.to_string(index=False))
        return 0

    if not args.input:
        ap.error("fournir --input <csv> ou --demo")

    df = pd.read_csv(args.input)
    resultat = scorer(df, args.threshold)
    resultat.to_csv(args.output, index=False)
    logger.info("Sauvegardé : %s (%d lignes scorées)", args.output, len(resultat))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
