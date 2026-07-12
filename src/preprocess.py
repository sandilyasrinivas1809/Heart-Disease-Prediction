"""Reusable preprocessing pipeline for the Heart Disease dataset.

Numeric features are median-imputed and standard-scaled; categorical
features are mode-imputed and one-hot encoded. The pipeline is built with
sklearn transformers so the exact same steps can be applied at inference
time (see assignment task 4: reproducibility).
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data_loader import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET_COLUMN

RANDOM_STATE = 42
TEST_SIZE = 0.2


def build_preprocessor() -> ColumnTransformer:
    """Create the ColumnTransformer handling imputation, scaling and encoding."""
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET_COLUMN]
    return X, y


def train_test_split_stratified(df: pd.DataFrame):
    """Stratified train/test split keeping the class balance in both sets."""
    X, y = split_features_target(df)
    return train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
