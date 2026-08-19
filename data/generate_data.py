"""
Synthetic classification dataset generator for MLOps pipeline demo.
Generates a realistic credit risk / churn-style dataset.
"""

import os
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

DATA_DIR = os.path.dirname(os.path.abspath(__file__))


def generate_dataset(
    n_samples: int = 5000,
    n_features: int = 20,
    n_informative: int = 10,
    n_redundant: int = 4,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate synthetic binary classification dataset."""
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        n_redundant=n_redundant,
        n_repeated=0,
        n_classes=2,
        weights=[0.7, 0.3],
        flip_y=0.02,
        random_state=random_state,
    )

    feature_names = (
        ["age", "income", "credit_score", "num_accounts", "balance",
         "months_active", "num_transactions", "avg_transaction", "num_late_payments",
         "debt_ratio"]
        + [f"feature_{i}" for i in range(n_features - 10)]
    )

    df = pd.DataFrame(X, columns=feature_names)
    df["target"] = y

    X_train, X_test, y_train, y_test = train_test_split(
        df.drop("target", axis=1),
        df["target"],
        test_size=0.2,
        random_state=random_state,
        stratify=df["target"],
    )

    train_df = X_train.copy()
    train_df["target"] = y_train.values

    test_df = X_test.copy()
    test_df["target"] = y_test.values

    return train_df, test_df


def save_dataset():
    train_df, test_df = generate_dataset()
    train_path = os.path.join(DATA_DIR, "train.csv")
    test_path = os.path.join(DATA_DIR, "test.csv")
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    print(f"Train set: {len(train_df)} rows → {train_path}")
    print(f"Test  set: {len(test_df)} rows  → {test_path}")
    return train_path, test_path


if __name__ == "__main__":
    save_dataset()
