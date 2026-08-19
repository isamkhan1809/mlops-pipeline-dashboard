"""
Register the best model from MLflow experiments to the Model Registry.
Promotes the best model by ROC-AUC to Staging, then Production.

Usage:
    python src/register.py
    python src/register.py --metric f1_score --stage Production
"""

import argparse
import os
import sys
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

sys.path.insert(0, str(Path(__file__).parent.parent))

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "mlops-pipeline-demo")


def get_best_run(experiment_name: str, metric: str = "roc_auc") -> dict:
    """Find the run with the highest value of `metric`."""
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise ValueError(f"Experiment '{experiment_name}' not found. Run training first.")

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=[f"metrics.{metric} DESC"],
        max_results=1,
    )
    if not runs:
        raise ValueError("No runs found. Run training first.")

    best = runs[0]
    print(f"Best run: {best.info.run_id}")
    print(f"  Model type : {best.data.tags.get('model_type', 'unknown')}")
    print(f"  {metric}    : {best.data.metrics.get(metric, 'N/A')}")
    return best


def register_model(run_id: str, model_name: str, stage: str = "Staging") -> str:
    """Register a run's model artifact to the MLflow Model Registry."""
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)

    model_uri = f"runs:/{run_id}/model"
    mv = mlflow.register_model(model_uri=model_uri, name=model_name)
    version = mv.version
    print(f"Registered {model_name} version {version}")

    # Transition to requested stage
    client.transition_model_version_stage(
        name=model_name,
        version=version,
        stage=stage,
        archive_existing_versions=(stage == "Production"),
    )
    print(f"Transitioned {model_name} v{version} → {stage}")
    return version


def promote_to_production(model_name: str, version: str):
    """Promote a specific version to Production."""
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
    client.transition_model_version_stage(
        name=model_name,
        version=version,
        stage="Production",
        archive_existing_versions=True,
    )
    print(f"Promoted {model_name} v{version} → Production")


def main():
    parser = argparse.ArgumentParser(description="Register best MLflow model")
    parser.add_argument("--metric", default="roc_auc", help="Metric to rank runs by")
    parser.add_argument("--stage", default="Production", choices=["Staging", "Production"])
    parser.add_argument("--model-name", default="best_model", help="Registered model name")
    args = parser.parse_args()

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    best_run = get_best_run(EXPERIMENT_NAME, metric=args.metric)
    model_type = best_run.data.tags.get("model_type", "model")

    # First register to Staging
    version = register_model(best_run.info.run_id, args.model_name, stage="Staging")

    if args.stage == "Production":
        promote_to_production(args.model_name, version)

    print(f"\nDone. {args.model_name} v{version} is now in {args.stage}.")


if __name__ == "__main__":
    main()
