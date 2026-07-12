"""Train and evaluate heart disease classifiers.

Trains Logistic Regression and Random Forest inside the shared
preprocessing pipeline, tunes each with GridSearchCV (5-fold stratified CV),
evaluates on a held-out test set, and saves the best pipeline to models/.

Every model gets its own MLflow run logging parameters, CV and test
metrics, evaluation plots, the grid-search results, and the fitted
pipeline. The best model is registered in the MLflow Model Registry.
Inspect runs with:
    mlflow ui --backend-store-uri sqlite:///mlflow.db

Usage:
    python src/train.py
"""

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from data_loader import load_dataset
from preprocess import RANDOM_STATE, build_preprocessor, train_test_split_stratified

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

# SQLite backend so the MLflow Model Registry (model versioning) works locally
MLFLOW_TRACKING_URI = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
MLFLOW_EXPERIMENT = "heart-disease-prediction"
REGISTERED_MODEL_NAME = "heart-disease-classifier"

MODEL_CONFIGS = {
    "logistic_regression": {
        "estimator": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "param_grid": {
            "model__C": [0.01, 0.1, 1, 10, 100],
            "model__penalty": ["l1", "l2"],
            "model__solver": ["liblinear"],
        },
    },
    "random_forest": {
        "estimator": RandomForestClassifier(random_state=RANDOM_STATE),
        "param_grid": {
            "model__n_estimators": [100, 200, 400],
            "model__max_depth": [None, 4, 6, 10],
            "model__min_samples_leaf": [1, 2, 4],
        },
    },
}


def tune_model(name: str, config: dict, X_train, y_train) -> GridSearchCV:
    """Grid-search a model wrapped in the preprocessing pipeline."""
    pipeline = Pipeline(
        [
            ("preprocessor", build_preprocessor()),
            ("model", config["estimator"]),
        ]
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(
        pipeline,
        config["param_grid"],
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)
    print(f"[{name}] best CV ROC-AUC: {search.best_score_:.4f}")
    print(f"[{name}] best params: {search.best_params_}")
    return search


def evaluate_model(name: str, pipeline: Pipeline, X_test, y_test) -> dict:
    """Compute test-set metrics and save confusion matrix + ROC curve plots."""
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=["No disease", "Disease"], ax=axes[0], colorbar=False
    )
    axes[0].set_title(f"Confusion matrix — {name}")
    RocCurveDisplay.from_predictions(y_test, y_proba, ax=axes[1])
    axes[1].plot([0, 1], [0, 1], linestyle="--", color="grey")
    axes[1].set_title(f"ROC curve — {name}")
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"evaluation_{name}.png", dpi=150)
    plt.close(fig)

    return metrics


def log_run(name: str, search: GridSearchCV, metrics: dict, X_train) -> str:
    """Log one model's parameters, metrics, plots and pipeline to MLflow."""
    mlflow.log_param("model_type", name)
    mlflow.log_params(
        {k.removeprefix("model__"): v for k, v in search.best_params_.items()}
    )
    mlflow.log_params(
        {"cv_folds": 5, "cv_scoring": "roc_auc", "test_size": 0.2, "random_state": RANDOM_STATE}
    )
    mlflow.log_metric("cv_roc_auc", search.best_score_)
    mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})

    # evaluation plots (confusion matrix + ROC) and full grid-search table
    mlflow.log_artifact(str(FIGURES_DIR / f"evaluation_{name}.png"))
    cv_results_path = MODELS_DIR / f"cv_results_{name}.csv"
    pd.DataFrame(search.cv_results_).to_csv(cv_results_path, index=False)
    mlflow.log_artifact(str(cv_results_path))

    model_info = mlflow.sklearn.log_model(
        search.best_estimator_,
        name="model",
        input_example=X_train.head(3),
        serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
    )
    return model_info.model_uri


def main():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    df = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split_stratified(df)
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    results = {}
    searches = {}
    run_ids = {}
    for name, config in MODEL_CONFIGS.items():
        with mlflow.start_run(run_name=name) as run:
            search = tune_model(name, config, X_train, y_train)
            metrics = evaluate_model(name, search.best_estimator_, X_test, y_test)
            log_run(name, search, metrics, X_train)
            results[name] = {
                "cv_roc_auc": search.best_score_,
                "best_params": search.best_params_,
                "test_metrics": metrics,
                "mlflow_run_id": run.info.run_id,
            }
            searches[name] = search
            run_ids[name] = run.info.run_id

    comparison = pd.DataFrame(
        {name: res["test_metrics"] for name, res in results.items()}
    ).T
    print("\nTest-set comparison:")
    print(comparison.round(4).to_string())

    best_name = comparison["roc_auc"].idxmax()
    best_pipeline = searches[best_name].best_estimator_
    model_path = MODELS_DIR / "heart_disease_pipeline.joblib"
    joblib.dump(best_pipeline, model_path)

    # register the winning run's model so versions are tracked in the registry
    version = mlflow.register_model(
        f"runs:/{run_ids[best_name]}/model", REGISTERED_MODEL_NAME
    )
    mlflow.MlflowClient().set_tag(run_ids[best_name], "selected", "true")

    results["selected_model"] = best_name
    results["registered_model"] = {
        "name": REGISTERED_MODEL_NAME,
        "version": version.version,
    }
    with open(MODELS_DIR / "training_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\nSelected model: {best_name} (saved to {model_path})")
    print(f"Registered as '{REGISTERED_MODEL_NAME}' version {version.version}")


if __name__ == "__main__":
    main()
