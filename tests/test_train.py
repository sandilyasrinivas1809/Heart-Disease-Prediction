"""Smoke tests for the training code (tiny grid, synthetic data)."""

from sklearn.linear_model import LogisticRegression

from preprocess import split_features_target
from train import MODEL_CONFIGS, tune_model


def test_model_configs_are_well_formed():
    for name, config in MODEL_CONFIGS.items():
        assert "estimator" in config and "param_grid" in config
        for param in config["param_grid"]:
            assert param.startswith("model__"), f"{name}: {param} won't reach the estimator"


def test_tune_model_returns_fitted_search(sample_df):
    X, y = split_features_target(sample_df)
    config = {
        "estimator": LogisticRegression(max_iter=500),
        "param_grid": {"model__C": [0.1, 1]},
    }
    search = tune_model("smoke_test", config, X, y)
    assert 0.0 < search.best_score_ <= 1.0
    assert search.best_params_["model__C"] in (0.1, 1)
    # the refit best_estimator_ must accept raw records end to end
    proba = search.best_estimator_.predict_proba(X.head(3))
    assert proba.shape == (3, 2)
