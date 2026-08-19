"""
FastAPI model serving endpoint.
Loads the Production model from MLflow registry and exposes:
  POST /predict     — single or batch prediction
  POST /retrain     — trigger full retraining pipeline
  GET  /health      — health check
  GET  /model-info  — current model metadata
"""

import os
import sys
import threading
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).parent.parent))

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
REGISTERED_MODEL_NAME = os.getenv("REGISTERED_MODEL_NAME", "best_model")
PORT = int(os.getenv("SERVE_PORT", 8000))

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

app = FastAPI(
    title="MLOps Pipeline Model Server",
    description="Serve production ML models from MLflow registry",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model cache
_model = None
_model_version = None
_model_stage = "Production"


def load_production_model():
    global _model, _model_version
    try:
        model_uri = f"models:/{REGISTERED_MODEL_NAME}/{_model_stage}"
        _model = mlflow.sklearn.load_model(model_uri)
        from mlflow.tracking import MlflowClient
        client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
        versions = client.get_latest_versions(REGISTERED_MODEL_NAME, stages=[_model_stage])
        _model_version = versions[0].version if versions else "unknown"
        print(f"Loaded {REGISTERED_MODEL_NAME} v{_model_version} ({_model_stage})")
    except Exception as e:
        print(f"Warning: Could not load model from registry: {e}")
        print("Run 'python src/train.py && python src/register.py' first.")


# Load on startup
load_production_model()


class PredictRequest(BaseModel):
    features: list[dict[str, Any]] = Field(
        ...,
        example=[{
            "age": 0.5, "income": -0.2, "credit_score": 1.1,
            "num_accounts": 0.0, "balance": 0.3,
            "months_active": -0.5, "num_transactions": 0.8,
            "avg_transaction": -0.1, "num_late_payments": 1.2,
            "debt_ratio": -0.3,
        }]
    )


class PredictResponse(BaseModel):
    predictions: list[int]
    probabilities: list[float]
    model_version: str
    model_stage: str


class RetrainRequest(BaseModel):
    models: list[str] = Field(default=["logistic_regression", "random_forest", "xgboost"])
    promote_best: bool = True


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": _model is not None,
        "model_name": REGISTERED_MODEL_NAME,
        "model_version": _model_version,
        "model_stage": _model_stage,
    }


@app.get("/model-info")
def model_info():
    if _model is None:
        raise HTTPException(status_code=503, detail="No model loaded")
    return {
        "model_name": REGISTERED_MODEL_NAME,
        "model_version": _model_version,
        "model_stage": _model_stage,
        "model_type": type(_model).__name__,
        "steps": (
            [s[0] for s in _model.steps]
            if hasattr(_model, "steps")
            else []
        ),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Train and register first.")
    try:
        df = pd.DataFrame(request.features)
        preds = _model.predict(df).tolist()
        probas = (
            _model.predict_proba(df)[:, 1].tolist()
            if hasattr(_model, "predict_proba")
            else preds
        )
        return PredictResponse(
            predictions=preds,
            probabilities=[round(p, 4) for p in probas],
            model_version=str(_model_version),
            model_stage=_model_stage,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


def _run_retrain(models: list[str], promote_best: bool):
    """Background retraining task."""
    from src.train import train_all
    from src.register import get_best_run, register_model, promote_to_production

    try:
        print(f"[Retrain] Starting retraining for: {models}")
        train_all(models=models)
        if promote_best:
            best = get_best_run(
                os.getenv("MLFLOW_EXPERIMENT_NAME", "mlops-pipeline-demo"),
                metric="roc_auc",
            )
            version = register_model(best.info.run_id, REGISTERED_MODEL_NAME, stage="Staging")
            promote_to_production(REGISTERED_MODEL_NAME, version)
            load_production_model()
        print("[Retrain] Complete.")
    except Exception as e:
        print(f"[Retrain] Error: {e}")


@app.post("/retrain")
def retrain(request: RetrainRequest, background_tasks: BackgroundTasks):
    background_tasks.add_task(_run_retrain, request.models, request.promote_best)
    return {
        "status": "retraining started",
        "models": request.models,
        "promote_best": request.promote_best,
    }


@app.post("/reload-model")
def reload_model():
    load_production_model()
    return {
        "status": "model reloaded",
        "model_version": _model_version,
        "model_stage": _model_stage,
    }


if __name__ == "__main__":
    uvicorn.run("src.serve:app", host="0.0.0.0", port=PORT, reload=False)
