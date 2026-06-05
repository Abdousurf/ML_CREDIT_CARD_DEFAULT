"""DAG Airflow — pipeline de prédiction de défaut de carte de crédit.

Orchestre les mêmes étapes que ``run_pipeline.py``, une tâche par étape :

    télécharger → valider (Great Expectations) → EDA → prétraiter → entraîner → évaluer

Conçu pour tourner **en conteneur** (Airflow n'a pas de support Windows natif).
Le dépôt du projet est monté dans le conteneur et ajouté au ``sys.path`` ; les
imports lourds (sklearn, mlflow, great_expectations) sont **paresseux** — réalisés
à l'intérieur des tâches — afin que le *parsing* du DAG ne dépende que d'Airflow.
"""
from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

from airflow.decorators import dag, task

# Le dépôt est monté ici dans le conteneur Airflow (voir docker-compose.yml).
RACINE_PROJET = "/opt/airflow/project"
if RACINE_PROJET not in sys.path:
    sys.path.insert(0, RACINE_PROJET)

ARGS_DEFAUT = {
    "owner": "data-team",
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
}


@dag(
    dag_id="credit_default_pipeline",
    description="Pipeline ML de bout en bout : ingestion → validation → entraînement → évaluation",
    default_args=ARGS_DEFAUT,
    schedule="@weekly",
    start_date=datetime(2025, 1, 1),
    catchup=False,
    tags=["ml", "credit-default"],
)
def credit_default_pipeline():
    """Définition du DAG (TaskFlow API)."""

    @task()
    def telecharger() -> None:
        from src.data.data_loader import telecharger_donnees
        telecharger_donnees()

    @task()
    def valider() -> None:
        # Lève une exception si la validation échoue → l'exécution s'arrête ici.
        from src.data.validation import valider_donnees_brutes
        resultat = valider_donnees_brutes()
        if not resultat.succes:
            raise ValueError(
                f"Validation Great Expectations échouée : {len(resultat.echecs)} "
                f"attente(s) en échec sur {resultat.nb_attentes}."
            )

    @task()
    def analyser() -> None:
        from src.visualization.eda import executer_eda
        executer_eda()

    @task()
    def pretraiter() -> None:
        from src.data.preprocessor import creer_jeux
        creer_jeux()

    @task()
    def entrainer_modele() -> None:
        from src.models.train import entrainer
        entrainer()

    @task()
    def evaluer_modele() -> None:
        from src.models.evaluate import evaluer
        evaluer()

    # Enchaînement linéaire des étapes.
    telecharger() >> valider() >> analyser() >> pretraiter() >> entrainer_modele() >> evaluer_modele()


credit_default_pipeline()

# Aide au diagnostic local : `python dags/credit_default_pipeline.py` n'exécute pas
# le pipeline mais permet de vérifier que le fichier est importable.
if __name__ == "__main__":
    print(f"DAG défini. Racine projet attendue dans le conteneur : {RACINE_PROJET}")
    print(f"(répertoire courant : {Path.cwd()})")
