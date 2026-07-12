# Heart Disease Prediction — End-to-End MLOps Solution

**Machine Learning Operations (MLOps) — AIMLCZG523 — Assignment 01**

**Author:** Sandilya Garimella
**Repository:** <https://github.com/sandilyasrinivas1809/Heart-Disease-Prediction>
**Date:** July 2026

---

## 1. Project Overview

This project builds, tracks, and deploys a machine learning classifier that
predicts the risk of heart disease from patient health data, following
production MLOps practices end to end: reproducible data acquisition,
exploratory data analysis, model development with experiment tracking,
automated testing and CI/CD, containerized serving, Kubernetes deployment,
and live monitoring.

**Dataset:** Heart Disease UCI (Cleveland) — 303 patients, 13 clinical
features (age, sex, chest pain type, blood pressure, cholesterol, ECG
results, exercise measurements, fluoroscopy, thalassemia), fetched
programmatically from the UCI Machine Learning Repository (dataset id 45).
The original target `num` (0–4 disease severity) is binarized into
`target` (0 = no disease, 1 = disease present).

**Final model:** L1-regularized Logistic Regression inside a full
preprocessing pipeline — test ROC-AUC **0.959**, accuracy **0.87**,
recall **0.89**.

## 2. System Architecture

![End-to-end architecture](figures/architecture.png)

The solution has three planes:

- **Data & model development** — a download script pulls the dataset from
  UCI and stores a raw CSV; the EDA notebook documents findings; training
  runs tuned models inside a single sklearn `Pipeline` and logs everything
  to MLflow, producing a versioned, registered model plus a portable
  joblib artifact.
- **CI/CD** — every push and pull request runs lint → unit tests → gated
  model training on GitHub Actions, uploading the trained model, figures,
  and MLflow store as workflow artifacts.
- **Serving & monitoring** — the model is served by a FastAPI container
  deployed on Kubernetes (2 replicas behind a LoadBalancer). Prometheus
  scrapes the API's `/metrics` endpoint and Grafana visualizes traffic,
  latency, and prediction distribution.

## 3. Setup & Installation

Requires Python 3.12+, Docker Desktop (with Kubernetes enabled for
deployment), and Git.

```bash
git clone https://github.com/sandilyasrinivas1809/Heart-Disease-Prediction.git
cd Heart-Disease-Prediction
python -m venv .venv
.venv\Scripts\activate            # Windows; source .venv/bin/activate on Linux/macOS
pip install -r requirements.txt

python src/data_loader.py          # download the dataset
python src/train.py                # train, tune, evaluate, register in MLflow
pytest                             # run the 22-test suite
uvicorn api:app --app-dir src      # serve the API locally
```

All scripts run from a clean environment using only `requirements.txt`
(verified on every CI run, which starts from a bare Ubuntu runner).

## 4. Data Acquisition & Exploratory Data Analysis

### 4.1 Acquisition

`src/data_loader.py` downloads the dataset via the `ucimlrepo` package and
persists it to `data/raw/heart_disease.csv`, making the pipeline
reproducible without committing data to git. `load_dataset()` re-downloads
automatically when the file is absent and applies the target binarization.

### 4.2 Data quality

The dataset contains only 6 missing cells — `ca` (4) and `thal` (2), under
2% of rows. Given the small cohort (303 patients), rows are retained and
values imputed inside the model pipeline (median for numeric, mode for
categorical) so the identical treatment applies at inference time.

![Missing values](figures/missing_values.png)

### 4.3 Class balance

The binary target is near-balanced: 54% no disease vs 46% disease.
Stratified train/test splitting and stratified CV folds are sufficient —
no resampling needed. Accuracy is meaningful, but precision/recall/ROC-AUC
are tracked as well since false negatives are clinically costly.

![Class balance](figures/class_balance.png)

### 4.4 Feature distributions

`age`, `trestbps` and `chol` are roughly normal with mild right skew
(`chol` has one outlier above 500 mg/dl); `thalach` is left-skewed;
`oldpeak` is heavily right-skewed with a spike at zero.

![Numeric histograms](figures/numeric_histograms.png)

### 4.5 Correlations and feature–target relationships

![Correlation heatmap](figures/correlation_heatmap.png)

The strongest associations with the target are `thal` (0.53), `ca` (0.46),
`exang` (0.43), `oldpeak` (0.43), `thalach` (−0.42) and `cp` (0.41).
Inter-feature correlations stay below ~0.6, so multicollinearity is not a
concern. Notably, classic risk factors `chol` and `trestbps` separate the
classes only weakly in this cohort.

![Numeric features by target](figures/numeric_vs_target.png)

Patients with disease are older, reach a clearly lower maximum heart rate,
and show larger exercise-induced ST depression.

![Categorical features by target](figures/categorical_vs_target.png)

Disease rate rises sharply for asymptomatic chest pain (`cp=4`),
exercise-induced angina, flat/down-sloping ST segments, any
fluoroscopy-coloured vessels, and `thal` defects. Males show roughly double
the disease rate of females (55% vs 26%).

## 5. Feature Engineering & Model Development

### 5.1 Preprocessing pipeline

A sklearn `ColumnTransformer` (in `src/preprocess.py`) handles:

| Feature group | Features | Treatment |
|---|---|---|
| Numeric | age, trestbps, chol, thalach, oldpeak | median imputation → standard scaling |
| Categorical | sex, cp, fbs, restecg, exang, slope, ca, thal | mode imputation → one-hot encoding |

Multi-level codes are treated as nominal, not ordinal (e.g. `cp=4`,
asymptomatic, is the riskiest level — an ordinal encoding would mislead a
linear model). The transformer is wrapped in one `Pipeline` with the
estimator, so raw patient records are valid input at both training and
inference time and preprocessing can never drift out of sync with the model.

### 5.2 Model selection and tuning

Two classifiers were trained and tuned with `GridSearchCV` over 5-fold
stratified cross-validation (scoring: ROC-AUC), on an 80/20 stratified
split (242 train / 61 test):

| Model | Grid | Best parameters |
|---|---|---|
| Logistic Regression | C ∈ {0.01…100}, penalty ∈ {l1, l2} | C=1, penalty=l1 (liblinear) |
| Random Forest | n_estimators ∈ {100–400}, max_depth ∈ {None, 4, 6, 10}, min_samples_leaf ∈ {1, 2, 4} | 400 trees, depth 4, leaf 4 |

### 5.3 Results

| Model | CV ROC-AUC | Accuracy | Precision | Recall | F1 | Test ROC-AUC |
|---|---|---|---|---|---|---|
| **Logistic Regression** | **0.907** | **0.869** | **0.833** | 0.893 | **0.862** | **0.959** |
| Random Forest | 0.902 | 0.852 | 0.806 | 0.893 | 0.847 | 0.948 |

![Logistic regression evaluation](figures/evaluation_logistic_regression.png)

![Random forest evaluation](figures/evaluation_random_forest.png)

**Logistic Regression was selected**: it wins on every metric except
recall (tied), and with 303 samples a regularized linear model is less
prone to overfitting than an ensemble — the shallow best-found forest
(depth 4, high leaf minimum) itself indicates the data favours a simple
decision surface. The L1 penalty additionally performs implicit feature
selection. Both models achieve identical recall (0.89), the clinically
critical metric.

## 6. Experiment Tracking (MLflow)

MLflow runs on a local SQLite backend (`mlflow.db`) so the **Model
Registry** is available. Each model gets its own run per training session,
logging:

- **Parameters** — tuned hyperparameters, CV folds/scoring, split settings
- **Metrics** — cross-validated ROC-AUC plus all five test metrics
- **Artifacts** — confusion matrix + ROC plots, the full grid-search
  results CSV, and the fitted pipeline in MLflow model format with a
  signature and input example

The winning run is tagged `selected` and registered as
**`heart-disease-classifier`** (version 1), so retraining produces
traceable model versions. The UI is served with
`mlflow ui --backend-store-uri sqlite:///mlflow.db`.

![MLflow run comparison — metrics side by side](../screenshots/mlflow_runs_metrics.png)

*MLflow run comparison: random forest (left) vs logistic regression (right) across CV and test metrics.*

![MLflow run comparison — parallel coordinates](../screenshots/mlflow_runs_viz.png)

*Parallel-coordinates view of tuned hyperparameters against CV ROC-AUC.*

## 7. Model Packaging & Reproducibility

- The deployable artifact `models/heart_disease_pipeline.joblib` contains
  the **entire pipeline** (imputation → scaling/encoding → model); the same
  model is also stored in MLflow format under each run and in the registry.
- `src/predict.py` is the single reusable inference module (validation +
  prediction + confidence), used by both the CLI and the API.
- `requirements.txt` pins exact versions; `requirements-api.txt` is a
  minimal serving subset for the container.
- Training is deterministic (fixed random seeds for split, CV, and
  models): reruns reproduce the reported metrics exactly, and the identical
  prediction (P(disease) = 0.172 for the bundled `sample_input.json`) was
  confirmed in four environments — local Python, CI runner, Docker
  container, and Kubernetes pod.

## 8. CI/CD Pipeline & Automated Testing

**Unit tests (pytest, 22 tests)** cover the data loader (shape, binary
target, expected columns), the preprocessing pipeline (imputation leaves no
NaNs, scaling, unseen-category tolerance, stratified split properties — on
a synthetic fixture), training (config sanity, grid-search smoke test), the
inference module (single/batch, error on missing features), and the API
(valid predictions plus 422 rejection of malformed input, `/metrics`
content).

**GitHub Actions workflow** (`.github/workflows/ci.yml`), on every push
and PR:

1. **Lint** — `ruff check` with GitHub-annotated output
2. **Unit tests** — `pytest` against pinned requirements
3. **Train** — gated on the first two passing; downloads the dataset,
   retrains both models, and uploads the trained pipeline, metrics JSON,
   evaluation figures, and MLflow tracking store as workflow artifacts

A failing test or lint error fails the run and blocks training, satisfying
the fail-fast production-readiness requirement.

![Successful CI run](../screenshots/ci_pipeline_green.png)

*A green workflow run: lint, unit tests, and the gated train job with uploaded artifacts.*

![Failing CI run](../screenshots/ci_pipeline_red.png)

*Fail-fast demonstration: a failing test fails the run and blocks the train job.*

## 9. Model Containerization

The serving API (`src/api.py`, FastAPI) exposes:

- `POST /predict` — JSON patient record in; prediction, label, and
  disease-probability confidence out
- `GET /health` — liveness/readiness probe (Docker HEALTHCHECK and
  Kubernetes probes)
- `GET /metrics` — Prometheus metrics
- `GET /docs` — interactive Swagger UI

Input is validated with Pydantic: field types, physiological ranges, and
allowed category levels; malformed records receive HTTP 422 with
field-level errors.

The **Dockerfile** builds from `python:3.12-slim`, installs only the
minimal serving dependencies, copies the inference code and trained
pipeline, and runs as a non-root user (final image 673 MB). Verified
locally: image builds, container reports healthy, `/predict` with
`sample_input.json` returns the expected prediction, and malformed input
is rejected.

```bash
docker build -t heart-disease-api .
docker run -d -p 8000:8000 heart-disease-api
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @sample_input.json
# {"prediction":0,"label":"no disease","probability_disease":0.1721}
```

![Docker container prediction](../screenshots/docker_run_predict.png)

*The container running (healthy) and serving a sample prediction.*

![Swagger UI](../screenshots/swagger_ui.png)

*Interactive API documentation at `/docs`.*

## 10. Production Deployment (Kubernetes)

Deployed to local Kubernetes (Docker Desktop, v1.34) using plain manifests
in `k8s/`:

- **`deployment.yaml`** — 2 replicas, liveness/readiness probes on
  `/health`, CPU/memory requests and limits
- **`service.yaml`** — `type: LoadBalancer` exposing port 80 → container
  8000 (bound to `localhost` by Docker Desktop)

Verified: rollout completes with both pods Ready; `POST
http://localhost/predict` through the LoadBalancer returns the same
prediction as local inference; and **self-healing** — deleting a pod
triggers immediate recreation by the ReplicaSet while the second replica
keeps serving (the health endpoint never went down). The manifests are
portable to any cloud cluster (EKS/GKE/AKS) by pushing the image to a
registry and updating the image reference.

![Kubernetes pods and service](../screenshots/k8s_pods_svc.png)

*Two replicas Running behind the LoadBalancer service.*

![Prediction via the LoadBalancer](../screenshots/k8s_predict_curl.png)

*A prediction served through the Kubernetes LoadBalancer on port 80.*

## 11. Monitoring & Logging

Every request is logged with method, path, status, and latency. The
`/metrics` endpoint exposes Prometheus metrics:

| Metric | Purpose |
|---|---|
| `api_requests_total{method,path,status}` | traffic and error rates |
| `api_request_duration_seconds{method,path}` | latency histogram (p95 panel) |
| `model_predictions_total{label}` | prediction distribution — a shift over time is a simple data-drift signal |

`docker compose up -d --build` starts the API together with Prometheus
(5-second scrape) and Grafana, which is auto-provisioned with the
datasource and a **Heart Disease API Monitoring** dashboard: request rate
by endpoint, p95 latency, responses by status code, prediction
distribution, and total predictions served.

![Grafana dashboard](../screenshots/grafana_dashboard.png)

*The provisioned Grafana dashboard under load: request rate, p95 latency, status codes, and prediction distribution.*

![Prometheus targets](../screenshots/prometheus_targets.png)

*Prometheus scraping the API's `/metrics` endpoint (target UP).*

## 12. Repository Structure & Deliverables

```
├── .github/workflows/ci.yml   CI pipeline (lint → test → train + artifacts)
├── data/raw/                  dataset (downloaded by script, not committed)
├── notebooks/01_eda.ipynb     EDA with executed outputs
├── src/                       data_loader, preprocess, train, predict, api
├── tests/                     22 pytest unit tests
├── models/                    trained pipeline + training results
├── k8s/                       deployment + service manifests
├── monitoring/                Prometheus config + Grafana provisioning
├── reports/                   this report + all figures
├── screenshots/               workflow/deployment screenshots
├── Dockerfile, docker-compose.yml, requirements*.txt
└── README.md                  setup, usage, and per-task documentation
```

Development followed a feature-branch workflow: each assignment task was
delivered on its own branch and merged to `main` through a reviewed pull
request with CI passing (PRs #1–#6).

## 13. Conclusion

The project delivers a complete, reproducible MLOps lifecycle around a
clinically motivated classifier. The selected logistic regression model
(test ROC-AUC 0.959, recall 0.89) is modest in size but the surrounding
system is production-shaped: single-artifact preprocessing+model
packaging, versioned experiments, fail-fast CI with artifact retention,
immutable container serving with validated inputs, replicated self-healing
deployment, and drift-aware monitoring. Extending it to a cloud cluster,
scheduled retraining, or a champion/challenger registry flow would require
configuration changes rather than redesign.
