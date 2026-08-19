"""
Automated retraining pipeline.
Can be triggered manually, via cron, or via the /retrain API endpoint.

Usage:
    python src/retrain.py
    python src/retrain.py --models xgboost random_forest --metric f1_score
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.train import train_all
from src.register import get_best_run, register_model, promote_to_production

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "mlops-pipeline-demo")
REGISTERED_MODEL_NAME = os.getenv("REGISTERED_MODEL_NAME", "best_model")


def run_pipeline(
    models: list[str] | None = None,
    metric: str = "roc_auc",
    auto_promote: bool = True,
):
    """Full retrain → evaluate → register → promote pipeline."""
    import mlflow
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    print("=" * 60)
    print("AUTOMATED RETRAINING PIPELINE")
    print("=" * 60)

    # Step 1: Retrain
    print("\n[1/3] Training models…")
    run_ids = train_all(models=models)

    # Step 2: Find best
    print("\n[2/3] Selecting best model…")
    best_run = get_best_run(EXPERIMENT_NAME, metric=metric)
    best_metric = best_run.data.metrics.get(metric, 0)
    best_model_type = best_run.data.tags.get("model_type", "unknown")
    print(f"  Winner: {best_model_type} ({metric}={best_metric:.4f})")

    # Step 3: Register & promote
    if auto_promote:
        print("\n[3/3] Registering and promoting best model…")
        version = register_model(
            best_run.info.run_id,
            REGISTERED_MODEL_NAME,
            stage="Staging",
        )
        promote_to_production(REGISTERED_MODEL_NAME, version)

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print(f"  Best model : {best_model_type}")
    print(f"  {metric}    : {best_metric:.4f}")
    if auto_promote:
        print(f"  Registry   : {REGISTERED_MODEL_NAME} → Production")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Automated retraining pipeline")
    parser.add_argument("--models", nargs="+",
                        choices=["logistic_regression", "random_forest", "xgboost"],
                        help="Models to retrain (default: all)")
    parser.add_argument("--metric", default="roc_auc",
                        choices=["roc_auc", "f1_score", "accuracy", "avg_precision"],
                        help="Metric to select best model")
    parser.add_argument("--no-promote", action="store_true",
                        help="Skip auto-promotion to Production")
    args = parser.parse_args()

    run_pipeline(
        models=args.models,
        metric=args.metric,
        auto_promote=not args.no_promote,
    )
