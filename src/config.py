"""Configuration centrale du projet.

Charge les fichiers ``config/config.yaml`` et ``config/model_config.yaml`` et
expose les chemins, groupes de colonnes et constantes sous forme d'objets Python
prêts à l'emploi. Tout le reste du code importe depuis ce module afin de garder
une source de vérité unique.
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml

# ---- Racine du projet --------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "config"


def _charger_yaml(nom: str) -> dict:
    """Charge un fichier YAML du dossier ``config/``."""
    chemin = CONFIG_DIR / nom
    with chemin.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---- Chargement des configurations ------------------------------------------
CONFIG = _charger_yaml("config.yaml")
MODEL_CONFIG = _charger_yaml("model_config.yaml")

# ---- Chemins absolus ---------------------------------------------------------
_chemins = CONFIG["chemins"]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
EXTERNAL_DIR = DATA_DIR / "external"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = ROOT / _chemins["figures"]
LOGS_DIR = ROOT / CONFIG["logs"]["dossier"]

RAW_CSV = ROOT / _chemins["donnees_brutes"]
TRAIN_CSV = ROOT / _chemins["donnees_train"]
TEST_CSV = ROOT / _chemins["donnees_test"]
BEST_MODEL_PATH = ROOT / _chemins["modele"]
METRICS_PATH = ROOT / _chemins["metriques"]
CV_RESULTS_PATH = ROOT / _chemins["resultats_cv"]

# Création des dossiers nécessaires (idempotent)
for _d in (RAW_DIR, PROCESSED_DIR, EXTERNAL_DIR, MODELS_DIR, FIGURES_DIR, LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---- Constantes du jeu de données -------------------------------------------
_donnees = CONFIG["donnees"]
UCI_DATASET_ID: int = _donnees["uci_dataset_id"]
TARGET: str = _donnees["cible"]
ID_COL: str = _donnees["colonne_id"]
TEST_SIZE: float = _donnees["test_size"]
RANDOM_STATE: int = _donnees["random_state"]

# ---- Groupes de colonnes -----------------------------------------------------
PAY_COLS: list[str] = _donnees["colonnes_paiement"]
BILL_COLS: list[str] = _donnees["colonnes_facture"]
PAY_AMT_COLS: list[str] = _donnees["colonnes_montant_paye"]
CATEGORICAL_COLS: list[str] = _donnees["colonnes_categorielles"]
NUMERIC_COLS: list[str] = (
    _donnees["colonnes_numeriques_base"] + PAY_COLS + BILL_COLS + PAY_AMT_COLS
)

# ---- Suivi & versionning des modèles (MLflow) -------------------------------
_mlflow = CONFIG["mlflow"]
# L'URI SQLite est résolue par rapport à la racine pour rester stable quel que
# soit le répertoire de travail (CLI, Streamlit, conteneur).
_uri = _mlflow["uri_suivi"]
if _uri.startswith("sqlite:///") and not _uri.startswith("sqlite:////"):
    _db = _uri.replace("sqlite:///", "", 1)
    _uri_calcule = f"sqlite:///{(ROOT / _db).as_posix()}"
else:
    _uri_calcule = _uri
# La variable d'environnement prime (utile en conteneur pour partager/persister
# le registry sur un volume monté). Sinon, URI calculée depuis le YAML.
MLFLOW_TRACKING_URI: str = os.environ.get("MLFLOW_TRACKING_URI", _uri_calcule)
MLFLOW_EXPERIMENT: str = _mlflow["experience"]
MLFLOW_REGISTERED_MODEL: str = _mlflow["modele_enregistre"]

# ---- Validation des données (Great Expectations) ----------------------------
_validation = CONFIG["validation"]
AGE_MIN: int = _validation["age_min"]
AGE_MAX: int = _validation["age_max"]
LIMITE_CREDIT_MIN: float = _validation["limite_credit_min"]
VALEURS_CIBLE: list[int] = _validation["valeurs_cible"]

# ---- Configuration de la journalisation -------------------------------------
LOG_LEVEL: str = CONFIG["logs"]["niveau"]
LOG_FILE: str = CONFIG["logs"]["fichier"]
