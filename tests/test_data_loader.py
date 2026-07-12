"""Tests for data acquisition and loading."""

from data_loader import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    load_dataset,
)


def test_load_dataset_shape():
    df = load_dataset()
    assert len(df) == 303
    assert df.shape[1] == 14  # 13 features + binary target


def test_target_is_binary():
    df = load_dataset()
    assert TARGET_COLUMN in df.columns
    assert "num" not in df.columns  # original 0-4 target must be replaced
    assert set(df[TARGET_COLUMN].unique()) == {0, 1}


def test_expected_feature_columns_present():
    df = load_dataset()
    for col in NUMERIC_FEATURES + CATEGORICAL_FEATURES:
        assert col in df.columns, f"missing feature column: {col}"


def test_no_duplicate_rows():
    df = load_dataset()
    assert not df.duplicated().any()
