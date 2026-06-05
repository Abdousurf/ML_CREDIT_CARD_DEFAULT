"""Validation des données brutes avec Great Expectations.

Définit une suite d'attentes (*expectation suite*) sur le jeu brut
``data/raw/credit_card_default.csv`` afin de détecter, **avant** tout
prétraitement, les anomalies de schéma ou de cohérence métier : colonnes
manquantes, âge aberrant, limite de crédit négative, cible hors {0, 1}, etc.

Les bornes proviennent de ``config/config.yaml`` (section ``validation``). Le
module expose trois usages :

  - ``valider_donnees_brutes(df)`` → :class:`ResultatValidation` (cœur réutilisable) ;
  - ``executer_validation()`` → code retour 0/1 (intégration ``run_pipeline.py``) ;
  - ``main()`` → point d'entrée CLI.

Pour Airflow, appeler ``valider_donnees_brutes`` et lever une exception si
``resultat.succes`` est faux (voir le DAG).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import great_expectations as gx
import pandas as pd
from great_expectations import expectations as gxe

from src import config
from src.data.data_loader import charger_donnees_brutes
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Colonnes dont la présence est exigée dans le jeu brut.
_COLONNES_REQUISES = (
    [config.TARGET, "AGE", "LIMIT_BAL"]
    + config.PAY_COLS
    + config.BILL_COLS
    + config.PAY_AMT_COLS
    + config.CATEGORICAL_COLS
)


@dataclass
class ResultatValidation:
    """Résultat synthétique d'une validation Great Expectations."""

    succes: bool
    nb_attentes: int
    echecs: list[dict] = field(default_factory=list)


def construire_suite() -> gx.ExpectationSuite:
    """Construit la suite d'attentes appliquée aux données brutes."""
    suite = gx.ExpectationSuite(name="donnees_brutes_credit")

    # 1. Schéma : les colonnes attendues doivent être présentes.
    for colonne in _COLONNES_REQUISES:
        suite.add_expectation(gxe.ExpectColumnToExist(column=colonne))

    # 2. Cible binaire non nulle, valeurs dans l'ensemble autorisé.
    suite.add_expectation(
        gxe.ExpectColumnValuesToNotBeNull(column=config.TARGET)
    )
    suite.add_expectation(
        gxe.ExpectColumnValuesToBeInSet(
            column=config.TARGET, value_set=list(config.VALEURS_CIBLE)
        )
    )

    # 3. Cohérence métier : âge et limite de crédit dans des bornes plausibles.
    suite.add_expectation(
        gxe.ExpectColumnValuesToBeBetween(
            column="AGE", min_value=config.AGE_MIN, max_value=config.AGE_MAX
        )
    )
    suite.add_expectation(
        gxe.ExpectColumnValuesToBeBetween(
            column="LIMIT_BAL", min_value=config.LIMITE_CREDIT_MIN
        )
    )

    # 4. Le jeu ne doit pas être vide.
    suite.add_expectation(
        gxe.ExpectTableRowCountToBeBetween(min_value=1)
    )
    return suite


def valider_donnees_brutes(df: pd.DataFrame | None = None) -> ResultatValidation:
    """Valide un DataFrame brut contre la suite d'attentes.

    Args:
        df: DataFrame à valider. Si ``None``, charge le CSV brut du projet.

    Returns:
        Un :class:`ResultatValidation` (succès global + liste des attentes échouées).
    """
    if df is None:
        df = charger_donnees_brutes()

    contexte = gx.get_context(mode="ephemeral")
    source = contexte.data_sources.add_pandas("source_pandas")
    actif = source.add_dataframe_asset("donnees_brutes")
    definition_lot = actif.add_batch_definition_whole_dataframe("lot_complet")
    lot = definition_lot.get_batch(batch_parameters={"dataframe": df})

    suite = construire_suite()
    resultats = lot.validate(suite)

    echecs = [
        {
            "attente": r.expectation_config.type,
            "colonne": r.expectation_config.kwargs.get("column"),
            "exemples_invalides": (r.result or {}).get("partial_unexpected_list"),
        }
        for r in resultats.results
        if not r.success
    ]

    res = ResultatValidation(
        succes=bool(resultats.success),
        nb_attentes=len(resultats.results),
        echecs=echecs,
    )

    if res.succes:
        logger.info("Validation GE réussie : %d attentes satisfaites.", res.nb_attentes)
    else:
        logger.error("Validation GE échouée : %d/%d attentes en échec.",
                     len(echecs), res.nb_attentes)
        for e in echecs:
            logger.error("  - %s (colonne=%s) ; exemples=%s",
                         e["attente"], e["colonne"], e["exemples_invalides"])
    return res


def executer_validation() -> int:
    """Valide les données brutes et renvoie un code retour (0 = OK, 1 = échec)."""
    return 0 if valider_donnees_brutes().succes else 1


def main() -> int:
    """Point d'entrée CLI : valide le jeu brut du projet."""
    return executer_validation()


if __name__ == "__main__":
    raise SystemExit(main())
