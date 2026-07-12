"""Tests for the inference module (uses the committed trained pipeline)."""

import pytest

from predict import load_pipeline, predict


@pytest.fixture(scope="module")
def pipeline():
    return load_pipeline()


def test_single_record_prediction(pipeline, sample_patient):
    results = predict(sample_patient, pipeline=pipeline)
    assert len(results) == 1
    result = results[0]
    assert result["prediction"] in (0, 1)
    assert result["label"] in ("disease", "no disease")
    assert 0.0 <= result["probability_disease"] <= 1.0


def test_batch_prediction(pipeline, sample_patient):
    results = predict([sample_patient, sample_patient], pipeline=pipeline)
    assert len(results) == 2
    assert results[0] == results[1]  # identical inputs, identical outputs


def test_missing_feature_raises(pipeline, sample_patient):
    incomplete = {k: v for k, v in sample_patient.items() if k != "thal"}
    with pytest.raises(ValueError, match="thal"):
        predict(incomplete, pipeline=pipeline)


def test_extra_columns_are_ignored(pipeline, sample_patient):
    record = {**sample_patient, "patient_id": "abc-123"}
    results = predict(record, pipeline=pipeline)
    assert results[0]["prediction"] in (0, 1)
