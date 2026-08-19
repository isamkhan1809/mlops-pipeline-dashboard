"""
Train multiple ML models and log experiments to MLflow.
Usage:
    python src/train.py                     # train all models
    python src/train.py --model xgboost     # train single model
"""

import argparse
import os
import sys
import time
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd

# Make sure project root is importable
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.generate_data import save_dataset
from src.evaluate import evaluate_model
from src.models import logistic_regression, random_forest, xgboost_model

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "mlops-pipeline-demo")
DATA_DIR = Path(__file__).parent.parent / "data"

MODEL_REGISTRY = {
    "logistic_regression": logistic_regression,
    "random_forest": random_forest,
    "xgboost": xgboost_model,
}


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    train_path = DATA_DIR / "train.csv"
    test_path = DATA_DIR / "test.csv"
    if not train_path.exists() or not test_path.exists():
        print("Generating dataset…")
        save_dataset()
    return pd.read_csv(train_path), pd.read_csv(test_path)


def train_model(model_name: str, train_df: pd.DataFrame, test_df: pd.DataFrame) -> str:
    """Train one model, log to MLflow, return run_id."""
    module = MODEL_REGISTRY[model_name]
    params = module.get_default_params()
    model = module.build_model(params)

    X_train = train_df.drop("target", axis=1)
    y_train = train_df["target"]
    X_test = test_df.drop("target", axis=1)
    y_test = test_df["target"]

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name=f"{model_name}-{int(time.time())}") as run:
        # Tags
        mlflow.set_tags({
            "model_type": model_name,
            "dataset": "synthetic_classification",
            "train_size": len(X_train),
            "test_size": len(X_test),
        })

        # Log hyper-params
        mlflow.log_params(params)

        # Train
        t0 = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - t0
        mlflow.log_metric("train_time_seconds", round(train_time, 3))

        # Evaluate
        metrics = evaluate_model(model, X_test, y_test)
        mlflow.log_metrics(metrics)
        print(f"[{model_name}] metrics: {metrics}")

        # Log model artifact
        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            registered_model_name=model_name,
        )

        run_id = run.info.run_id
        print(f"[{model_name}] Run ID: {run_id}")
        return run_id


def train_all(models: list[str] | None = None):
    train_df, test_df = load_data()
    models = models or list(MODEL_REGISTRY.keys())
    results = {}
    for name in models:
        print(f"\n{'='*50}")
        print(f"Training: {name}")
        print("="*50)
        run_id = train_model(name, train_df, test_df)
        results[name] = run_id
    print("\nAll training runs completed:")
    for name, rid in results.items():
        print(f"  {name}: {rid}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ML models")
    parser.add_argument("--model", choices=list(MODEL_REGISTRY.keys()), help="Train a single model")
    args = parser.parse_args()

    if args.model:
        train_all(models=[args.model])
    else:
        train_all()
