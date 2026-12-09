# Credit Risk MLOps

### An end-to-end MLOps pipeline for real-time credit-risk scoring: one feature definition from training to serving

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Feast](https://img.shields.io/badge/Feast-feature%20store-orange)
![MLflow](https://img.shields.io/badge/MLflow-tracking%20%26%20registry-0194E2)
![FastAPI](https://img.shields.io/badge/FastAPI-serving-009688)
![Docker](https://img.shields.io/badge/Docker-GHCR-2496ED)
[![CI](https://github.com/Hadi2468/credit-risk-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/Hadi2468/credit-risk-mlops/actions/workflows/ci.yml)

A credit-risk model is only as good as the infrastructure around it. This project builds that infrastructure:
**one feature definition** shared by training and serving, **point-in-time correct** training data,
**tracked and versioned** models with a promotion gate, a **low-latency** prediction API,
and **CI / CT / CD** that rebuilds, tests and ships it all from a clean machine.

---

## 🧩 Three problems, three answers

| Problem | What goes wrong | Answer in this repo |
|---|---|---|
| Training-serving skew | the same feature is computed twice, in two codebases, with different results | Feast: features defined once, read by training (offline) and serving (online) |
| "Which model is live?" | model files passed around by hand, no record of data or params | MLflow: every run tracked, API loads `models:/credit_risk@champion` |
| Data leakage | training rows see payments that happened after the loan application | PySpark snapshots + Feast point-in-time join, guarded by a leakage test in CI |

---

## ✨ Highlights

| Capability | Detail |
|---|---|
| Feature engineering | PySpark builds monthly snapshots; each one aggregates only payments **before** its date |
| Feature store | Feast with a file offline store and a SQLite online store, 60-day TTL |
| No skew, verified | offline snapshot and online store return identical values for the same user |
| Point-in-time training set | Feast joins each loan to the latest snapshot at or before its application date |
| Experiment tracking | XGBoost runs logged to MLflow: params, AUC, training data path |
| Promotion gate | `champion` alias moves only if the new version beats the current champion |
| Real-time serving | FastAPI takes only `user_id`; features from Feast, model from MLflow |
| Input safety | Pydantic validation (`422`), unknown users (`404`) |
| Automation | GitHub Actions: CI on every push, CT on demand, CD to a Docker image on every version tag |

---

## 🔀 Architecture

```mermaid
flowchart LR
    A[Synthetic loan data] --> B[PySpark feature snapshots]
    B --> C[(Parquet<br/>Feast offline store)]
    C -->|point-in-time join| D[Training set]
    D --> E[XGBoost + MLflow<br/>tracking, registry, promotion gate]
    E -->|@champion| G[FastAPI /predict]
    C -->|feast materialize| F[(SQLite<br/>Feast online store)]
    F -->|features by user_id| G
```

---

## 🚀 Quickstart

```bash
conda create -n mlops python=3.12 -y
conda activate mlops
pip install -r requirements.txt
```

### 1. Data and features

```bash
python data/generate_data.py
python features/build_features.py
```

### 2. Feature store

```bash
cd feature_repo
feast apply
feast materialize 2026-01-01T00:00:00 2026-11-22T00:00:00
cd ..
```

### 3. Training

```bash
python scripts/build_training_set.py
python training/train.py
```

### 4. REST API

```bash
uvicorn app.main:app
```

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"user_id": 2}'
```

| Endpoint | Method | Returns |
|---|---|---|
| `/health` | GET | status and live model version |
| `/predict` | POST | `default_probability` and `model_version` |

---

## 📊 Results

| Metric | Value |
|---|---|
| Feast online lookup (in-process) | ~0.2 ms |
| `/predict` end-to-end, 200 HTTP requests | p50 6.7 ms, p95 17.4 ms, p99 23.6 ms |
| Model AUC | ~0.62–0.63 (synthetic labels are random draws; first run 0.56 was overfitting, fixed with shallower trees) |
| Leakage caught | a naive "latest snapshot" join leaked future payments into 70% of loans; the data check fails on it |
| Release image build | ~2–3 min uncached → **24 s** with a registry layer cache |

---

## 🔭 Observability

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Every training run with its params and AUC, every registered version, and which one is `@champion`.

---

## 🧪 Testing

```bash
python -m pytest -v
```

Run the pipeline (Quickstart steps 1–3) first: the data checks read its outputs.

### API tests (`tests/test_api.py`)

| Test | Checks |
|---|---|
| `test_health` | `200` |
| `test_predict_known_user` | `200`, probability between 0 and 1, model version present |
| `test_predict_unknown_user` | `404` |
| `test_predict_invalid_user_id` | `422` |

### Data checks (`tests/test_data.py`)

| Check | Catches |
|---|---|
| unique `payment_id` | the same file loaded twice |
| `delay_days >= 0` | bad values |
| every payment has a known user | broken joins |
| 16,000 feature rows, no duplicate (user, date) | a broken PySpark job |
| 14,000 online rows | an empty online store after materialize |
| no training row saw payments after its application date | **data leakage** |

---

## 🔁 CI / CT / CD

| Loop | Workflow | Trigger | Gates | Output |
|---|---|---|---|---|
| **CI** | `ci.yml` | every push to `main` | data checks, API tests | ✅ / ❌ |
| **CT** | `train.yml` | "Run workflow" button (choose `max_depth`, `n_estimators`) | data checks, promotion gate | model + MLflow history as an artifact |
| **CD** | `release.yml` | a version tag, e.g. `v1.0.6` | data checks, promotion gate, API tests | Docker image on GitHub Container Registry (`vX.Y.Z` + `latest`) |

Every workflow rebuilds the pipeline from scratch on a clean runner:

```
generate data → PySpark features → Feast apply + materialize → training set
→ data checks (incl. leakage test) → train + promotion gate → API tests
```

### Run the released image

No Python, no conda, no code needed:

```bash
docker pull ghcr.io/hadi2468/credit-risk-mlops:latest
docker run --rm -p 8000:8000 ghcr.io/hadi2468/credit-risk-mlops:latest
```

Then open `http://127.0.0.1:8000/docs`.

### Build the image locally

```bash
python scripts/export_model.py
docker build -t credit-risk-api:local .
docker run --rm -p 8000:8000 credit-risk-api:local
```

### Docker layer cache

Release builds reuse the 1.3 GB dependency layer from a registry cache (`credit-risk-mlops-cache` package).
A GitHub Actions cache did not work here: it is scoped to a git ref, and every release tag is a new ref.

---

## 🗂️ Project structure

```
credit-risk-mlops/
├── .github/workflows/
│   ├── ci.yml                      CI: every push to main
│   ├── train.yml                   CT: manual training with parameters
│   └── release.yml                 CD: version tag → Docker image on GHCR
├── app/main.py                     FastAPI service
├── data/generate_data.py           synthetic users, payments, loans
├── features/build_features.py      PySpark point-in-time snapshots
├── feature_repo/                   Feast definitions and settings
├── scripts/
│   ├── build_training_set.py       point-in-time join
│   ├── export_model.py             champion model → models/champion for Docker
│   ├── leakage_demo.py             the naive join that leaks future data
│   ├── read_online.py              online lookup check
│   └── benchmark_latency.py        p50 / p95 / p99
├── training/train.py               XGBoost + MLflow + promotion gate
├── tests/
│   ├── test_api.py                 API tests
│   └── test_data.py                data checks
├── Dockerfile                      API image
├── requirements-ci.txt             pinned versions for the workflows
└── requirements-api.txt            pinned versions for the image
```

---

## ⚙️ Configuration

| Setting | Local | Production |
|---|---|---|
| Online store | SQLite | Redis or DynamoDB |
| Offline store | parquet files | warehouse (e.g. Databricks / Delta tables) |
| MLflow backend | `sqlite:///mlflow.db` | managed MLflow server |
| Feature TTL | 60 days | per feature view |
| Model in the API | `models:/credit_risk@champion` | `MODEL_URI` baked into the image |

---

## ⚠️ Disclaimer

Synthetic data, built to demonstrate MLOps infrastructure. Not a real credit model and not for lending decisions.

---

## 🛣️ Roadmap

→ Drift monitoring with Evidently (data and prediction drift on logged requests)
→ Shared MLflow tracking server, so CT runs compare against the real champion
→ Slimmer image (mlflow-skinny or XGBoost-only model loading)

---

## 📚 Data

Fully synthetic: 2,000 users, ~15,000 payments (with missed payments as `NULL`), 2,000 loan applications.
Each user has a hidden risk level that drives payment delays and defaults; it is not saved, so the model must learn it from behavior.

---

## 🧑🏻‍💻 Author

**Hadi Hosseini**  
AI/ML Engineer  
[LinkedIn](https://www.linkedin.com/in/hadi468)
