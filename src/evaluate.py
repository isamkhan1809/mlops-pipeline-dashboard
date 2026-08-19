"""
Model evaluation utilities.
Returns a dict of metrics suitable for MLflow logging.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
)


def evaluate_model(model, X_test, y_test) -> dict:
    """
    Evaluate a trained sklearn-compatible model.
    Returns a flat dict of metrics for MLflow.
    """
    y_pred = model.predict(X_test)
    y_proba = (
        model.predict_proba(X_test)[:, 1]
        if hasattr(model, "predict_proba")
        else y_pred.astype(float)
    )

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "f1_score": round(f1_score(y_test, y_pred, average="binary"), 4),
        "precision": round(precision_score(y_test, y_pred, average="binary", zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred, average="binary", zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
        "avg_precision": round(average_precision_score(y_test, y_proba), 4),
    }

    # Confusion matrix breakdown
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    metrics.update({
        "true_positives": int(tp),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
    })

    return metrics


def compare_runs(runs_df: pd.DataFrame, metric: str = "roc_auc") -> pd.DataFrame:
    """
    Given an MLflow runs DataFrame, sort by metric descending.
    Returns sorted DataFrame with key columns.
    """
    cols = ["run_id", "tags.model_type", f"metrics.{metric}",
            "metrics.f1_score", "metrics.accuracy", "metrics.precision",
            "metrics.recall", "status", "start_time"]
    available = [c for c in cols if c in runs_df.columns]
    return runs_df[available].sort_values(f"metrics.{metric}", ascending=False)
