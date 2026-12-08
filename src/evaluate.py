"""Measure the saved pipeline's performance on the stratified test set."""

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from .data import load_churn_data, split_features_target, split_train_test
from .train import MODEL_PATH


def evaluate_pipeline(
    pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series
) -> dict[str, float]:
    """Compute binary metrics with churn (1) as the positive class."""
    predictions = pipeline.predict(X_test)
    churn_probabilities = pipeline.predict_proba(X_test)[:, 1]

    return {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1-score": f1_score(y_test, predictions, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, churn_probabilities),
    }


def main() -> None:
    """Load the fitted pipeline and print the held-out test metrics."""
    X, y = split_features_target(load_churn_data())
    _, X_test, _, y_test = split_train_test(X, y)
    pipeline = joblib.load(MODEL_PATH)

    print(f"Test set: {len(y_test)} customers")
    for name, score in evaluate_pipeline(pipeline, X_test, y_test).items():
        print(f"{name}: {score:.4f}")


if __name__ == "__main__":
    main()
