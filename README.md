<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&height=220&text=MLOps+Pipeline+Dashboard&fontAlign=50&fontAlignY=40&color=timeGradient&customColorList=6,8,12,14,20&fontColor=ffffff&fontSize=36&animation=fadeIn" width="100%" />
</p>

<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=600&size=22&pause=1000&color=9333EA&center=true&vCenter=true&multiline=true&repeat=true&width=700&height=120&lines=End-to-end+MLOps+pipeline+with+experiment+tracking;Train+%E2%80%A2+Register+%E2%80%A2+Serve+%E2%80%A2+Monitor;MLflow+%7C+FastAPI+%7C+Streamlit+%7C+Docker;Production-grade+model+lifecycle+management" alt="Typing SVG" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11+-9333ea?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/MLflow-2.10+-9333ea?style=for-the-badge&logo=mlflow&logoColor=white" />
  <img src="https://img.shields.io/badge/FastAPI-0.109+-9333ea?style=for-the-badge&logo=fastapi&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-1.30+-9333ea?style=for-the-badge&logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/XGBoost-2.0+-9333ea?style=for-the-badge&logo=xgboost&logoColor=white" />
  <img src="https://img.shields.io/badge/Docker-Compose-9333ea?style=for-the-badge&logo=docker&logoColor=white" />
  <img src="https://img.shields.io/badge/scikit--learn-1.4+-9333ea?style=for-the-badge&logo=scikitlearn&logoColor=white" />
</p>

---

## Overview

A **production-grade MLOps pipeline** that covers the complete machine learning lifecycle — from experiment tracking and model registry to serving and automated retraining. Built to mirror real-world ML infrastructure, this project trains multiple classifiers on a synthetic dataset, tracks every experiment in MLflow, registers the best model, and exposes it through a FastAPI endpoint — all visualised in a live Streamlit dashboard.

This is the kind of system data-science teams build to graduate from notebook experiments to reliable, reproducible ML in production.

---

## Features

| Feature | Details |
|---|---|
| **Multi-model training** | Logistic Regression, Random Forest, XGBoost with sklearn pipelines |
| **Experiment tracking** | MLflow logs params, metrics, artifacts, run tags automatically |
| **Model registry** | Register, version, and promote models: Staging → Production |
| **FastAPI serving** | `POST /predict` loads the Production model from registry at startup |
| **Automated retraining** | `POST /retrain` triggers full train → evaluate → promote pipeline |
| **Streamlit dashboard** | Metric charts, registry browser, live prediction tester, retrain UI |
| **Docker Compose** | One-command deployment of all services |
| **Synthetic dataset** | Realistic 5 000-sample credit risk classification dataset |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                       MLOps Pipeline                            │
│                                                                 │
│   data/generate_data.py                                         │
│          │                                                      │
│          ▼                                                      │
│   src/train.py ──────────────────────────────────────────────► │
│   ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐    │
│   │ Logistic Reg │  │ Random Forest│  │     XGBoost      │    │
│   └──────┬───────┘  └──────┬───────┘  └────────┬─────────┘    │
│          │                 │                   │               │
│          └─────────────────┼───────────────────┘               │
│                            ▼                                    │
│                   MLflow Tracking Server                        │
│                   (params, metrics, artifacts)                  │
│                            │                                    │
│                   src/register.py                               │
│                   (best model → Model Registry)                 │
│                            │                                    │
│              Staging ──► Production                             │
│                            │                                    │
│                   src/serve.py (FastAPI)                        │
│                   ┌──────────────────────┐                      │
│                   │  POST /predict       │                      │
│                   │  POST /retrain       │                      │
│                   │  GET  /health        │                      │
│                   │  GET  /model-info    │                      │
│                   └──────────┬───────────┘                      │
│                              │                                  │
│                   dashboard/app.py (Streamlit)                  │
│                   ┌──────────────────────────────────────────┐  │
│                   │  📊 Experiments  🏆 Registry              │  │
│                   │  🔮 Live Predict 🔄 Retrain               │  │
│                   └──────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Service health + loaded model info |
| `GET` | `/model-info` | Current model type, version, stage |
| `POST` | `/predict` | Predict on one or more feature vectors |
| `POST` | `/retrain` | Trigger background retraining pipeline |
| `POST` | `/reload-model` | Hot-reload model from registry |

### `/predict` request body
```json
{
  "features": [
    {
      "age": 0.5,
      "income": -0.2,
      "credit_score": 1.1,
      "num_accounts": 0.0,
      "balance": 0.3,
      "months_active": -0.5,
      "num_transactions": 0.8,
      "avg_transaction": -0.1,
      "num_late_payments": 1.2,
      "debt_ratio": -0.3
    }
  ]
}
```

### `/predict` response
```json
{
  "predictions": [1],
  "probabilities": [0.8342],
  "model_version": "3",
  "model_stage": "Production"
}
```

---

## Quick Start

### Option 1 — Docker Compose (recommended)

```bash
git clone https://github.com/isamkhan1809/mlops-pipeline-dashboard.git
cd mlops-pipeline-dashboard

# Start all services
docker compose up -d

# Train models (separate profile)
docker compose run --rm trainer

# Register best model
docker compose exec api python src/register.py

# Open dashboards
open http://localhost:5000   # MLflow UI
open http://localhost:8000/docs   # FastAPI Swagger
open http://localhost:8501   # Streamlit Dashboard
```

### Option 2 — Local Python

```bash
git clone https://github.com/isamkhan1809/mlops-pipeline-dashboard.git
cd mlops-pipeline-dashboard
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Generate dataset
python data/generate_data.py

# 2. Start MLflow tracking server
mlflow server --backend-store-uri sqlite:///mlflow.db \
              --default-artifact-root ./mlartifacts \
              --port 5000 &

# 3. Train all models
python src/train.py

# 4. Register best model to Production
python src/register.py

# 5. Start API server
uvicorn src.serve:app --port 8000 &

# 6. Start Streamlit dashboard
streamlit run dashboard/app.py
```

---

## Project Structure

```
mlops-pipeline-dashboard/
├── src/
│   ├── train.py              # Train models, log to MLflow
│   ├── evaluate.py           # Metrics computation & run comparison
│   ├── register.py           # Register & promote best model
│   ├── serve.py              # FastAPI model serving
│   ├── retrain.py            # Automated retraining pipeline
│   └── models/
│       ├── logistic_regression.py
│       ├── random_forest.py
│       └── xgboost_model.py
├── dashboard/
│   └── app.py                # Streamlit MLOps dashboard
├── data/
│   └── generate_data.py      # Synthetic dataset generator
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## Configuration

| Environment Variable | Default | Description |
|---|---|---|
| `MLFLOW_TRACKING_URI` | `sqlite:///mlflow.db` | MLflow backend store |
| `MLFLOW_EXPERIMENT_NAME` | `mlops-pipeline-demo` | Experiment name |
| `REGISTERED_MODEL_NAME` | `best_model` | Registry model name |
| `SERVE_PORT` | `8000` | FastAPI server port |
| `API_URL` | `http://localhost:8000` | URL for Streamlit → API calls |

---

## Model Performance (typical results)

| Model | ROC-AUC | F1-Score | Accuracy | Train Time |
|---|---|---|---|---|
| XGBoost | ~0.94 | ~0.82 | ~0.91 | ~3s |
| Random Forest | ~0.93 | ~0.80 | ~0.90 | ~4s |
| Logistic Regression | ~0.88 | ~0.74 | ~0.86 | ~0.5s |

---

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&height=120&section=footer&color=timeGradient&customColorList=6,8,12,14,20&animation=fadeIn" width="100%" />
</p>
