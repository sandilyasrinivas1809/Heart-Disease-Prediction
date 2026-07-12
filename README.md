# Heart Disease Prediction

End-to-end MLOps project (BITS AIMLCZG523 — Assignment 01) that builds, tracks, and deploys a machine learning classifier predicting the risk of heart disease from patient health data, using the [Heart Disease UCI dataset](https://archive.ics.uci.edu/dataset/45/heart+disease) (Cleveland, 303 patients, 13 clinical features).

## Project status

| # | Task | Status |
|---|------|--------|
| 1 | Data acquisition & EDA | ✅ Done |
| 2 | Feature engineering & model development | ✅ Done |
| 3 | Experiment tracking (MLflow) | ✅ Done |
| 4 | Model packaging & reproducibility | ✅ Done |
| 5 | CI/CD pipeline & automated testing | ✅ Done |
| 6 | Model containerization (Docker + API) | ✅ Done |
| 7 | Production deployment (Kubernetes) | ✅ Done |
| 8 | Monitoring & logging | ✅ Done |
| 9 | Documentation & reporting | ✅ Report done (screenshots + demo video pending) |

## Project structure

```
├── data/raw/                  # raw dataset CSV (downloaded, not committed)
├── notebooks/
│   └── 01_eda.ipynb           # exploratory data analysis with findings
├── .github/workflows/ci.yml  # CI pipeline: lint → test → train + artifacts
├── tests/                     # pytest unit tests (data, preprocessing, training, inference)
├── src/
│   ├── data_loader.py         # dataset download script + load/binarize helpers
│   ├── preprocess.py          # reusable sklearn preprocessing pipeline
│   ├── train.py               # training, tuning, evaluation + MLflow logging
│   ├── predict.py             # inference module: load pipeline, predict from JSON
│   └── api.py                 # FastAPI serving layer (/predict, /health)
├── models/
│   ├── heart_disease_pipeline.joblib   # best pipeline (preprocessing + model)
│   └── training_results.json           # tuned params, metrics, registry info
├── reports/                   # final report (REPORT.md) + EDA/evaluation figures
├── screenshots/               # report screenshots (see screenshots/README.md)
├── main.py                    # entry point: download data + train models
├── sample_input.json          # example patient record for inference
├── mlflow.db / mlruns/        # local MLflow tracking store (generated, not committed)
├── k8s/                       # Kubernetes manifests (deployment + LoadBalancer service)
├── monitoring/                # Prometheus config + Grafana provisioning/dashboard
├── docker-compose.yml         # API + Prometheus + Grafana monitoring stack
├── Dockerfile                 # serving container (python:3.12-slim + API + model)
├── requirements-api.txt       # minimal serving dependencies for the image
└── requirements.txt           # pinned dependencies (full dev/training stack)
```

## Setup

Requires Python 3.12+.

```bash
git clone https://github.com/sandilyasrinivas1809/Heart-Disease-Prediction.git
cd Heart-Disease-Prediction
python -m venv .venv
.venv\Scripts\activate        # Windows (source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
```

## Usage

Run the full pipeline (download + train + evaluate):

```bash
python main.py
```

Or run the steps individually:

```bash
python src/data_loader.py     # download raw dataset to data/raw/
python src/train.py           # train, tune, evaluate, save best pipeline
```

Explore the data analysis in `notebooks/01_eda.ipynb` (executed outputs are committed).

Run inference on a patient record (raw JSON in, prediction + confidence out):

```bash
python src/predict.py --file sample_input.json
# [{"prediction": 0, "label": "no disease", "probability_disease": 0.1721}]
```

## Experiment tracking (MLflow)

Every training run is tracked in a local MLflow store (SQLite backend so the
Model Registry works). Each model gets its own run logging:

- **Parameters** — tuned hyperparameters, CV folds/scoring, split settings
- **Metrics** — cross-validated ROC-AUC plus test accuracy, precision, recall, F1, ROC-AUC
- **Artifacts** — confusion matrix + ROC curve plot, full grid-search results CSV, and the fitted pipeline (MLflow model format with input example/signature)

The winning model is registered in the Model Registry as
`heart-disease-classifier`, giving versioned models across retraining runs.

Browse the runs:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
# open http://127.0.0.1:5000
```

## Serving API (FastAPI + Docker)

Run the API locally:

```bash
uvicorn api:app --app-dir src --reload
# Swagger UI: http://127.0.0.1:8000/docs
```

Or as a Docker container:

```bash
docker build -t heart-disease-api .
docker run -d -p 8000:8000 --name heart-api heart-disease-api
```

Endpoints:

- `GET /health` — liveness/readiness probe (also wired as the Docker `HEALTHCHECK`)
- `POST /predict` — patient record in, prediction + confidence out:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d @sample_input.json
# {"prediction":0,"label":"no disease","probability_disease":0.1721}
```

Input is validated with Pydantic (types, ranges, and allowed category
levels) — malformed records get a `422` with field-level errors. All
requests are logged with status and latency. The image installs only the
slim serving stack (`requirements-api.txt`), copies the inference code
and the trained pipeline, and runs as a non-root user.

## Kubernetes deployment

Deployed to local Kubernetes (Docker Desktop; the manifests work on any
cluster — for a cloud cluster, push the image to a registry and update
the image reference).

```bash
docker build -t heart-disease-api .   # image must exist in the local cache
kubectl apply -f k8s/
kubectl rollout status deployment/heart-disease-api
```

What the manifests provide:

- **`k8s/deployment.yaml`** — 2 replicas, liveness + readiness probes on
  `/health`, and CPU/memory requests and limits
- **`k8s/service.yaml`** — `type: LoadBalancer` exposing port 80 →
  container port 8000; Docker Desktop binds it to `localhost`

Verify:

```bash
kubectl get pods,svc -l app=heart-disease-api
curl -X POST http://localhost/predict \
  -H "Content-Type: application/json" -d @sample_input.json
```

Self-healing: deleting a pod (`kubectl delete pod <name>`) causes the
ReplicaSet to recreate it immediately while the second replica keeps
serving traffic.

## Monitoring & logging

Every API request is logged (method, path, status, latency) and counted
in Prometheus metrics exposed at `/metrics`:

- `api_requests_total{method,path,status}` — request counts
- `api_request_duration_seconds{method,path}` — latency histogram
- `model_predictions_total{label}` — prediction distribution (a shift in
  this ratio over time is a cheap data-drift signal)

Bring up the full monitoring stack with one command:

```bash
docker compose up -d --build
```

| Service | URL | Notes |
|---|---|---|
| API | http://localhost:8000 | `/docs`, `/metrics` |
| Prometheus | http://localhost:9090 | scrapes the API every 5s |
| Grafana | http://localhost:3000 | login `admin`/`admin` |

Grafana is auto-provisioned with the Prometheus datasource and a
**Heart Disease API Monitoring** dashboard (request rate, p95 latency,
status codes, prediction distribution, total predictions).

## Testing & CI/CD

Run the checks locally:

```bash
ruff check .    # linting
pytest          # 16 unit tests: data loading, preprocessing, training, inference
```

Every push and pull request triggers the GitHub Actions pipeline
(`.github/workflows/ci.yml`):

1. **Lint** — `ruff check` over the whole repo
2. **Unit tests** — `pytest` against the pinned requirements
3. **Train** — runs only if lint and tests pass; downloads the dataset,
   retrains both models, and uploads the trained pipeline, metrics JSON,
   evaluation figures, and the MLflow tracking store as workflow artifacts

Any lint error or failing test fails the pipeline and blocks the train job.

## Model packaging & reproducibility

- The final artifact `models/heart_disease_pipeline.joblib` is the **entire
  pipeline** (imputation → scaling/encoding → model), so raw patient records
  are valid input at inference time — no separate preprocessing step to keep in sync.
- The same pipeline is also saved in **MLflow model format** (with signature
  and input example) under each run and in the registry.
- `src/predict.py` is the single reusable inference entry point (used later by the serving API).
- `requirements.txt` pins exact versions; training is fully deterministic
  (fixed `random_state` for split, CV folds, and models), so a clean-environment
  rerun reproduces the reported metrics.

## Approach

**Data.** The raw UCI target `num` (0–4 disease severity) is binarized into `target` (0 = no disease, 1 = disease present). The dataset has only 6 missing cells (`ca`, `thal`), which are imputed rather than dropped.

**Preprocessing.** A sklearn `ColumnTransformer` handles median imputation + standard scaling for the 5 numeric features and mode imputation + one-hot encoding for the 8 categorical features. It is wrapped in a single `Pipeline` with the model so the exact same transformations apply at inference time.

**Models.** Logistic Regression and Random Forest, each tuned with `GridSearchCV` over 5-fold stratified cross-validation (ROC-AUC scoring), then evaluated on a stratified 20% held-out test set.

## Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** (C=1, L1) | **0.869** | 0.833 | 0.893 | 0.862 | **0.959** |
| Random Forest (max_depth=4) | 0.853 | 0.806 | 0.893 | 0.847 | 0.948 |

The logistic regression pipeline is selected and saved to `models/heart_disease_pipeline.joblib`. Confusion matrices and ROC curves are in `reports/figures/`.

Key EDA findings: near-balanced classes (54/46), strongest predictors are `thal`, `ca`, `oldpeak`, `cp`, `exang`, and `thalach`; classic risk factors `chol` and `trestbps` separate the classes only weakly in this cohort. Full analysis with visualizations in the EDA notebook.
