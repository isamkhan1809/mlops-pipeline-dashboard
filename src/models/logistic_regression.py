"""Logistic Regression model wrapper."""

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_model(params: dict | None = None) -> Pipeline:
    """Return a scikit-learn Pipeline with scaling + LogReg."""
    default_params = {
        "C": 1.0,
        "max_iter": 1000,
        "solver": "lbfgs",
        "class_weight": "balanced",
        "random_state": 42,
    }
    if params:
        default_params.update(params)

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(**default_params)),
        ]
    )
    return pipeline


def get_default_params() -> dict:
    return {
        "C": 1.0,
        "max_iter": 1000,
        "solver": "lbfgs",
        "class_weight": "balanced",
    }
