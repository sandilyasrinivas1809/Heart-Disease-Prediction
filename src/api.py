"""FastAPI serving layer for the heart disease classifier.

Exposes:
    GET  /         — service info
    GET  /health   — liveness/readiness probe (used by Docker/Kubernetes)
    POST /predict  — JSON patient record in, prediction + confidence out
    GET  /metrics  — Prometheus metrics (request counts/latency, prediction distribution)

Run locally:
    uvicorn api:app --app-dir src --reload
Interactive docs at http://127.0.0.1:8000/docs
"""

import logging
import time
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from predict import load_pipeline, predict

REQUEST_COUNT = Counter(
    "api_requests_total", "Total API requests", ["method", "path", "status"]
)
REQUEST_LATENCY = Histogram(
    "api_request_duration_seconds", "API request latency in seconds", ["method", "path"]
)
PREDICTION_COUNT = Counter(
    "model_predictions_total",
    "Predictions served, by predicted label (watch for distribution drift)",
    ["label"],
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("heart-disease-api")


class PatientRecord(BaseModel):
    """Raw patient features as described in the UCI dataset."""

    age: float = Field(ge=1, le=120, description="Age in years")
    sex: Literal[0, 1] = Field(description="1 = male, 0 = female")
    cp: Literal[1, 2, 3, 4] = Field(description="Chest pain type (4 = asymptomatic)")
    trestbps: float = Field(gt=0, description="Resting blood pressure (mm Hg)")
    chol: float = Field(gt=0, description="Serum cholesterol (mg/dl)")
    fbs: Literal[0, 1] = Field(description="Fasting blood sugar > 120 mg/dl")
    restecg: Literal[0, 1, 2] = Field(description="Resting ECG result")
    thalach: float = Field(gt=0, description="Maximum heart rate achieved")
    exang: Literal[0, 1] = Field(description="Exercise-induced angina")
    oldpeak: float = Field(ge=0, description="ST depression induced by exercise")
    slope: Literal[1, 2, 3] = Field(description="Slope of peak exercise ST segment")
    ca: Literal[0, 1, 2, 3] = Field(description="Major vessels coloured by fluoroscopy")
    thal: Literal[3, 6, 7] = Field(description="3 = normal, 6 = fixed defect, 7 = reversible defect")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "age": 63, "sex": 1, "cp": 1, "trestbps": 145, "chol": 233,
                    "fbs": 1, "restecg": 2, "thalach": 150, "exang": 0,
                    "oldpeak": 2.3, "slope": 3, "ca": 0, "thal": 6,
                }
            ]
        }
    }


class PredictionResponse(BaseModel):
    prediction: int = Field(description="0 = no disease, 1 = disease")
    label: str
    probability_disease: float = Field(ge=0, le=1, description="Model confidence for class 1")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.pipeline = load_pipeline()
    logger.info("Model pipeline loaded")
    yield


app = FastAPI(
    title="Heart Disease Prediction API",
    description="Predicts heart disease risk from patient health data (UCI Heart Disease model)",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    duration = time.perf_counter() - start
    logger.info(
        "%s %s -> %d (%.1f ms)",
        request.method, request.url.path, response.status_code, duration * 1000,
    )
    REQUEST_COUNT.labels(
        method=request.method, path=request.url.path, status=response.status_code
    ).inc()
    REQUEST_LATENCY.labels(method=request.method, path=request.url.path).observe(duration)
    return response


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/")
def root():
    return {"service": "heart-disease-prediction", "docs": "/docs", "health": "/health"}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": hasattr(app.state, "pipeline")}


@app.post("/predict", response_model=PredictionResponse)
def predict_endpoint(record: PatientRecord) -> PredictionResponse:
    result = predict(record.model_dump(), pipeline=app.state.pipeline)[0]
    logger.info(
        "prediction=%d probability=%.4f", result["prediction"], result["probability_disease"]
    )
    PREDICTION_COUNT.labels(label=result["label"]).inc()
    return PredictionResponse(**result)
