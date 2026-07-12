"""Inference module for the heart disease classifier.

Loads the persisted pipeline (preprocessing + model in one artifact, so
raw patient records can be passed straight in) and returns predictions
with confidence scores. This module is the single entry point the serving
API will use.

Usage:
    python src/predict.py --file sample.json
    python src/predict.py '{"age": 63, "sex": 1, "cp": 1, ...}'
"""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from data_loader import CATEGORICAL_FEATURES, NUMERIC_FEATURES

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "heart_disease_pipeline.joblib"
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_pipeline(path: Path = MODEL_PATH):
    if not path.exists():
        raise FileNotFoundError(
            f"No trained model at {path}. Run `python src/train.py` first."
        )
    return joblib.load(path)


def predict(records, pipeline=None) -> list[dict]:
    """Predict heart disease risk for one or more patient records.

    Accepts a dict (single patient), a list of dicts, or a DataFrame with
    the 13 raw feature columns. Returns one dict per record with the
    predicted label and the probability of disease.
    """
    if pipeline is None:
        pipeline = load_pipeline()
    if isinstance(records, dict):
        records = [records]
    df = pd.DataFrame(records)

    missing = set(FEATURE_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required features: {sorted(missing)}")
    df = df[FEATURE_COLUMNS]

    labels = pipeline.predict(df)
    probabilities = pipeline.predict_proba(df)[:, 1]
    return [
        {
            "prediction": int(label),
            "label": "disease" if label == 1 else "no disease",
            "probability_disease": round(float(proba), 4),
        }
        for label, proba in zip(labels, probabilities)
    ]


def main():
    parser = argparse.ArgumentParser(description="Predict heart disease risk from JSON input")
    parser.add_argument("json_input", nargs="?", help="Patient record as a JSON string")
    parser.add_argument("--file", help="Path to a JSON file with one record or a list of records")
    args = parser.parse_args()

    if args.file:
        records = json.loads(Path(args.file).read_text())
    elif args.json_input:
        records = json.loads(args.json_input)
    else:
        parser.error("Provide a JSON string or --file path")

    print(json.dumps(predict(records), indent=2))


if __name__ == "__main__":
    main()
