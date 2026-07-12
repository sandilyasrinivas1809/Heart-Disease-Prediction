"""Tests for the preprocessing pipeline and data splitting."""

import numpy as np
import pytest

from preprocess import (
    TEST_SIZE,
    build_preprocessor,
    split_features_target,
    train_test_split_stratified,
)


def test_transform_produces_no_nans(sample_df):
    """Missing ca/thal values must be imputed, not propagated."""
    X, y = split_features_target(sample_df)
    assert X.isna().any().any()  # fixture really contains NaNs
    transformed = build_preprocessor().fit_transform(X)
    transformed = np.asarray(
        transformed.todense() if hasattr(transformed, "todense") else transformed
    )
    assert not np.isnan(transformed).any()


def test_transform_preserves_row_count(sample_df):
    X, _ = split_features_target(sample_df)
    transformed = build_preprocessor().fit_transform(X)
    assert transformed.shape[0] == len(X)


def test_numeric_features_are_scaled(sample_df):
    """First columns of the output are the standardized numeric features."""
    X, _ = split_features_target(sample_df)
    transformed = build_preprocessor().fit_transform(X)
    numeric_block = np.asarray(
        transformed.todense() if hasattr(transformed, "todense") else transformed
    )[:, :5]
    assert np.allclose(numeric_block.mean(axis=0), 0, atol=1e-8)
    assert np.allclose(numeric_block.std(axis=0), 1, atol=1e-8)


def test_unseen_category_does_not_crash(sample_df):
    """handle_unknown='ignore' must tolerate categories absent in training."""
    X, _ = split_features_target(sample_df)
    preprocessor = build_preprocessor().fit(X)
    X_new = X.head(1).copy()
    X_new["restecg"] = 99  # never seen during fit
    transformed = preprocessor.transform(X_new)
    assert transformed.shape[0] == 1


def test_split_sizes_and_disjointness(sample_df):
    X_train, X_test, y_train, y_test = train_test_split_stratified(sample_df)
    assert len(X_train) + len(X_test) == len(sample_df)
    assert len(X_test) == pytest.approx(TEST_SIZE * len(sample_df), abs=1)
    assert set(X_train.index).isdisjoint(X_test.index)


def test_split_is_stratified(sample_df):
    _, _, y_train, y_test = train_test_split_stratified(sample_df)
    overall_rate = sample_df["target"].mean()
    assert y_train.mean() == pytest.approx(overall_rate, abs=0.05)
    assert y_test.mean() == pytest.approx(overall_rate, abs=0.05)
