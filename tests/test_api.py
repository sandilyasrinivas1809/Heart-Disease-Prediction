"""Tests for the FastAPI serving layer."""

import pytest
from fastapi.testclient import TestClient

from api import app


@pytest.fixture(scope="module")
def client():
    # context manager runs the lifespan handler, which loads the model
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_predict_valid_record(client, sample_patient):
    response = client.post("/predict", json=sample_patient)
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in (0, 1)
    assert body["label"] in ("disease", "no disease")
    assert 0.0 <= body["probability_disease"] <= 1.0


def test_predict_missing_field_is_rejected(client, sample_patient):
    incomplete = {k: v for k, v in sample_patient.items() if k != "age"}
    response = client.post("/predict", json=incomplete)
    assert response.status_code == 422


def test_predict_invalid_category_is_rejected(client, sample_patient):
    response = client.post("/predict", json={**sample_patient, "thal": 5})
    assert response.status_code == 422


def test_predict_out_of_range_value_is_rejected(client, sample_patient):
    response = client.post("/predict", json={**sample_patient, "age": -3})
    assert response.status_code == 422


def test_metrics_endpoint_exposes_request_and_prediction_counters(client, sample_patient):
    client.post("/predict", json=sample_patient)
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "api_requests_total" in response.text
    assert "api_request_duration_seconds" in response.text
    assert "model_predictions_total" in response.text
