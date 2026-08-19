"""XGBoost model wrapper."""

from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline


def build_model(params: dict | None = None) -> Pipeline:
    """Return a scikit-learn Pipeline with XGBoost classifier."""
    default_params = {
        "n_estimators": 300,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "scale_pos_weight": 2.3,
        "use_label_encoder": False,
        "eval_metric": "logloss",
        "random_state": 42,
        "n_jobs": -1,
    }
    if params:
        default_params.update(params)

    pipeline = Pipeline(
        steps=[
            ("classifier", XGBClassifier(**default_params)),
        ]
    )
    return pipeline


def get_default_params() -> dict:
    return {
        "n_estimators": 300,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
    }
