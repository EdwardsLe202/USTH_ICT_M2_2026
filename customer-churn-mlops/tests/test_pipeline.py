"""Verify that a saved pipeline can score raw customer records."""

import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np

from src.data import generate_churn_data, split_features_target, split_train_test
from src.train import train_pipeline


class PipelineTest(unittest.TestCase):
    def test_saved_pipeline_accepts_missing_and_unseen_values(self) -> None:
        X, y = split_features_target(generate_churn_data())
        X_train, X_test, y_train, _ = split_train_test(X, y)
        pipeline = train_pipeline(X_train, y_train)

        customer = X_test.iloc[[0]].copy()
        customer["monthly_charges"] = np.nan
        customer["contract"] = "Three year"

        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "pipeline.joblib"
            joblib.dump(pipeline, model_path)
            restored = joblib.load(model_path)
            probabilities = restored.predict_proba(customer)

        self.assertEqual(probabilities.shape, (1, 2))
        np.testing.assert_allclose(probabilities.sum(axis=1), [1.0])
        np.testing.assert_allclose(probabilities, pipeline.predict_proba(customer))
