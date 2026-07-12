"""Shared fixtures for the test suite."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data_loader import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET_COLUMN  # noqa: E402


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Small synthetic dataset mimicking the heart disease schema.

    Includes missing values in `ca` and `thal` (as in the real data) so
    imputation paths are exercised. 60 rows, balanced target.
    """
    rng = np.random.default_rng(0)
    n = 60
    df = pd.DataFrame(
        {
            "age": rng.integers(29, 78, n),
            "trestbps": rng.integers(94, 200, n),
            "chol": rng.integers(126, 400, n),
            "thalach": rng.integers(71, 202, n),
            "oldpeak": rng.uniform(0, 6, n).round(1),
            "sex": rng.integers(0, 2, n),
            "cp": rng.integers(1, 5, n),
            "fbs": rng.integers(0, 2, n),
            "restecg": rng.integers(0, 3, n),
            "exang": rng.integers(0, 2, n),
            "slope": rng.integers(1, 4, n),
            "ca": rng.integers(0, 4, n).astype(float),
            "thal": rng.choice([3.0, 6.0, 7.0], n),
            TARGET_COLUMN: np.tile([0, 1], n // 2),
        }
    )
    df.loc[3, "ca"] = np.nan
    df.loc[7, "thal"] = np.nan
    return df


@pytest.fixture
def sample_patient() -> dict:
    """One valid raw patient record (all 13 features)."""
    return {
        "age": 63, "sex": 1, "cp": 1, "trestbps": 145, "chol": 233,
        "fbs": 1, "restecg": 2, "thalach": 150, "exang": 0,
        "oldpeak": 2.3, "slope": 3, "ca": 0, "thal": 6,
    }


@pytest.fixture
def feature_columns() -> list[str]:
    return NUMERIC_FEATURES + CATEGORICAL_FEATURES
