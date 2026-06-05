"""Tests du préprocesseur, des modèles candidats et de la détection de dérive."""
from __future__ import annotations

import numpy as np
from sklearn.pipeline import Pipeline

from src.data.preprocessor import construire_preprocesseur
from src.models.train import modeles_candidats
from src.monitoring.drift_detector import detecter_derive, interpreter, psi


def test_preprocesseur_est_un_column_transformer():
    """Le préprocesseur expose bien les transformateurs numériques et catégoriels."""
    pre = construire_preprocesseur()
    noms = [t[0] for t in pre.transformers]
    assert "num" in noms and "cat" in noms


def test_modeles_candidats_sont_des_pipelines():
    """Chaque candidat est un pipeline (préprocesseur + classifieur)."""
    candidats = modeles_candidats()
    assert len(candidats) >= 2
    for pipe in candidats.values():
        assert isinstance(pipe, Pipeline)
        assert "pre" in pipe.named_steps and "clf" in pipe.named_steps


def test_psi_nul_pour_distributions_identiques():
    """Le PSI est ~0 lorsque les deux échantillons sont identiques."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=1000)
    assert psi(x, x) < 1e-6


def test_psi_augmente_avec_le_decalage():
    """Un décalage de distribution augmente le PSI."""
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 2000)
    decale = rng.normal(2, 1, 2000)
    assert psi(ref, decale) > 0.25


def test_interpreter_seuils():
    """L'interprétation textuelle respecte les seuils standards."""
    assert interpreter(0.05) == "stable"
    assert interpreter(0.15) == "dérive modérée"
    assert interpreter(0.40) == "dérive majeure"


def test_detecter_derive_renvoie_colonnes_attendues(df_brut_factice):
    """La détection de dérive renvoie un tableau bien formé."""
    res = detecter_derive(df_brut_factice, df_brut_factice, ["LIMIT_BAL", "AGE"])
    assert list(res.columns) == ["variable", "psi", "niveau"]
    assert len(res) == 2
