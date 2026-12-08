"""Fit and save the complete Logistic Regression pipeline."""

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .data import (
    PROJECT_ROOT,
    RANDOM_STATE,
    load_churn_data,
    split_features_target,
    split_train_test,
)
from .features import build_preprocessor

MODEL_PATH = PROJECT_ROOT / "models" / "churn_pipeline.joblib"


def train_pipeline(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """Fit preprocessing and Logistic Regression on the training set."""
    pipeline = Pipeline(
        [
            ("preprocessor", build_preprocessor()),
            ("classifier", LogisticRegression(max_iter=1_000, random_state=RANDOM_STATE)),
        ]
    )
    return pipeline.fit(X_train, y_train)


def main() -> None:
    """Train on the fixed training split and persist the fitted pipeline."""
    X, y = split_features_target(load_churn_data())
    X_train, _, y_train, _ = split_train_test(X, y)
    pipeline = train_pipeline(X_train, y_train)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Fitted pipeline saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
