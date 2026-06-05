"""Tests de la validation des données (Great Expectations) et du suivi MLflow."""
from __future__ import annotations

from src import config
from src.data.validation import valider_donnees_brutes
from src.tracking import mlflow_utils


def test_validation_reussit_sur_donnees_valides(df_brut_factice):
    """Un jeu synthétique bien formé satisfait toutes les attentes."""
    resultat = valider_donnees_brutes(df_brut_factice)
    assert resultat.succes
    assert resultat.echecs == []


def test_validation_detecte_age_aberrant(df_brut_factice):
    """Un âge hors bornes fait échouer la validation."""
    df = df_brut_factice.copy()
    df.loc[0, "AGE"] = 999
    resultat = valider_donnees_brutes(df)
    assert not resultat.succes
    assert any(e["colonne"] == "AGE" for e in resultat.echecs)


def test_validation_detecte_cible_hors_ensemble(df_brut_factice):
    """Une valeur de cible hors {0, 1} fait échouer la validation."""
    df = df_brut_factice.copy()
    df.loc[0, config.TARGET] = 5
    resultat = valider_donnees_brutes(df)
    assert not resultat.succes
    assert any(e["colonne"] == config.TARGET for e in resultat.echecs)


def test_validation_detecte_colonne_manquante(df_brut_factice):
    """Une colonne requise absente fait échouer la validation."""
    df = df_brut_factice.drop(columns=["LIMIT_BAL"])
    resultat = valider_donnees_brutes(df)
    assert not resultat.succes


def test_lister_versions_registry_vide(monkeypatch, tmp_path):
    """Sur un registry vide, ``lister_versions`` renvoie une liste vide sans erreur."""
    monkeypatch.setattr(
        config, "MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'vide.db').as_posix()}"
    )
    assert mlflow_utils.lister_versions() == []
