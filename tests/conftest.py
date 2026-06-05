"""Configuration partagée des tests (fixtures et chemin d'import)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Rend le package ``src`` importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402


@pytest.fixture
def df_brut_factice() -> pd.DataFrame:
    """Petit DataFrame brut synthétique au format du jeu UCI."""
    rng = np.random.default_rng(0)
    n = 50
    data = {
        "LIMIT_BAL": rng.integers(10000, 500000, n),
        "SEX": rng.integers(1, 3, n),
        "EDUCATION": rng.integers(0, 7, n),  # inclut des codes non documentés
        "MARRIAGE": rng.integers(0, 4, n),  # inclut le code 0
        "AGE": rng.integers(21, 70, n),
    }
    for col in config.PAY_COLS:
        data[col] = rng.integers(-2, 4, n)
    for col in config.BILL_COLS:
        data[col] = rng.integers(-1000, 100000, n)
    for col in config.PAY_AMT_COLS:
        data[col] = rng.integers(0, 50000, n)
    data[config.TARGET] = rng.integers(0, 2, n)
    return pd.DataFrame(data)
