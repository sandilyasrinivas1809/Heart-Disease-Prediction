"""Download the UCI Heart Disease dataset and save it locally as CSV.

Usage:
    python src/data_loader.py

The raw CSV is written to data/raw/heart_disease.csv with the original
multi-class target column `num` (0 = no disease, 1-4 = disease severity).
Downstream code binarizes this into a `target` column (0/1).
"""

from pathlib import Path

import pandas as pd

UCI_DATASET_ID = 45  # Heart Disease (Cleveland)
RAW_DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "heart_disease.csv"

# Column groups used across EDA, preprocessing and training
NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL_FEATURES = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
TARGET_COLUMN = "target"


def download_dataset(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Fetch the dataset from the UCI repository and persist it as CSV."""
    # imported lazily so the serving container doesn't need ucimlrepo
    from ucimlrepo import fetch_ucirepo

    heart_disease = fetch_ucirepo(id=UCI_DATASET_ID)
    df = pd.concat([heart_disease.data.features, heart_disease.data.targets], axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def load_dataset(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the dataset from disk, downloading it first if necessary.

    Returns the dataframe with the original `num` target replaced by a
    binary `target` column (1 = heart disease present).
    """
    if path.exists():
        df = pd.read_csv(path)
    else:
        df = download_dataset(path)
    df[TARGET_COLUMN] = (df["num"] > 0).astype(int)
    return df.drop(columns=["num"])


if __name__ == "__main__":
    data = download_dataset()
    print(f"Saved {data.shape[0]} rows x {data.shape[1]} columns to {RAW_DATA_PATH}")
