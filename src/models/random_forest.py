"""Random Forest model wrapper."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline


def build_model(params: dict | None = None) -> Pipeline:
    """Return a scikit-learn Pipeline with Random Forest classifier."""
    default_params = {
        "n_estimators": 200,
        "max_depth": 10,
        "min_samples_split": 5,
        "min_samples_leaf": 2,
        "class_weight": "balanced",
        "n_jobs": -1,
        "random_state": 42,
    }
    if params:
        default_params.update(params)

    pipeline = Pipeline(
        steps=[
            ("classifier", RandomForestClassifier(**default_params)),
        ]
    )
    return pipeline


def get_default_params() -> dict:
    return {
        "n_estimators": 200,
        "max_depth": 10,
        "min_samples_split": 5,
        "min_samples_leaf": 2,
    }
