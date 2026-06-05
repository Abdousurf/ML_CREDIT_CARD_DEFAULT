"""Tests de l'API FastAPI de scoring.

Les tests qui nécessitent un modèle entraîné sont ignorés automatiquement si le
fichier ``models/best_model.joblib`` est absent.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.main import app
from src import config

client = TestClient(app)


def _client_exemple() -> dict:
    """Profil de client valide pour les requêtes de test."""
    base = {
        "LIMIT_BAL": 20000, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 1, "AGE": 35,
    }
    for col in config.PAY_COLS:
        base[col] = 0
    for col in config.BILL_COLS:
        base[col] = 3000
    for col in config.PAY_AMT_COLS:
        base[col] = 2000
    return base


def test_racine():
    """Le point d'entrée racine répond."""
    r = client.get("/")
    assert r.status_code == 200
    assert "documentation" in r.json()


def test_sante():
    """Le point de contrôle de santé renvoie un statut ok."""
    r = client.get("/health")
    assert r.status_code == 200
    corps = r.json()
    assert corps["statut"] == "ok"
    assert "modele_charge" in corps


def test_validation_entree_invalide():
    """Une requête mal formée renvoie une erreur de validation 422."""
    r = client.post("/predict", json={"LIMIT_BAL": 20000})  # champs manquants
    assert r.status_code == 422


@pytest.mark.skipif(
    not config.BEST_MODEL_PATH.exists(), reason="Modèle non entraîné"
)
def test_prediction_unique():
    """Le scoring d'un client renvoie une probabilité valide."""
    r = client.post("/predict", json=_client_exemple())
    assert r.status_code == 200
    corps = r.json()
    assert 0.0 <= corps["probabilite_defaut"] <= 1.0
    assert corps["defaut_predit"] in (0, 1)
    assert corps["niveau_risque"] in ("faible", "modéré", "élevé")


@pytest.mark.skipif(
    not config.BEST_MODEL_PATH.exists(), reason="Modèle non entraîné"
)
def test_prediction_lot():
    """Le scoring d'un lot renvoie autant de prédictions que de clients."""
    lot = [_client_exemple(), _client_exemple()]
    r = client.post("/predict/batch", json=lot)
    assert r.status_code == 200
    assert r.json()["nombre"] == 2
