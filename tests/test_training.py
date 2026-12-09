"""Tests for Phase 2 baseline training, validation selection, and Joblib round-trip."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from src.adapters import create_adapter
from src.data import build_telco_churn_schema
from src.training import (
    BaselineTrainingPipeline,
    CandidateModelSpec,
    prepare_telco_features_and_target,
)


def _make_training_fixture(n_rows: int = 90) -> pd.DataFrame:
    """Create a small, deterministic in-memory fixture strictly for unit tests."""
    rng = np.random.default_rng(7)
    rows = []
    for idx in range(n_rows):
        tenure = int(rng.integers(0, 72))
        monthly = float(np.round(rng.uniform(20.0, 110.0), 2))
        contract = "Month-to-month" if tenure < 24 else "Two year"
        churn_signal = (tenure < 20 and monthly > 65.0) or (idx % 5 == 0)
        rows.append(
            {
                "customerID": f"TEST-{idx:04d}",
                "gender": "Female" if idx % 2 == 0 else "Male",
                "SeniorCitizen": int(idx % 4 == 0),
                "Partner": "Yes" if idx % 2 == 0 else "No",
                "Dependents": "No",
                "tenure": tenure,
                "PhoneService": "Yes",
                "MultipleLines": "No" if idx % 2 == 0 else "Yes",
                "InternetService": "Fiber optic" if monthly > 60 else "DSL",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": contract,
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": monthly,
                "TotalCharges": " " if tenure == 0 else f"{max(tenure, 1) * monthly:.2f}",
                "Churn": "Yes" if churn_signal else "No",
            }
        )
    return pd.DataFrame(rows)


class TestBaselineTrainingPipeline(unittest.TestCase):
    """Verify training comparison, validation-based selection, and adapter loading."""

    def test_baseline_pipeline_trains_compares_selects_and_persists(self) -> None:
        df = _make_training_fixture(90)
        schema = build_telco_churn_schema()
        X, y = prepare_telco_features_and_target(df)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            models_dir = tmp_root / "models"
            experiments_dir = tmp_root / "experiments"
            best_path = models_dir / "baseline_model.joblib"

            pipeline_runner = BaselineTrainingPipeline(
                models_dir=models_dir,
                experiments_dir=experiments_dir,
                best_model_path=best_path,
                random_state=42,
                selection_metric="roc_auc",
                save_all_models=True,
            )
            report = pipeline_runner.run(X=X, y=y, schema=schema)

            self.assertEqual(
                {c.model_name for c in report.candidates},
                {"logistic_regression", "random_forest", "xgboost"},
            )
            self.assertTrue(best_path.exists())
            self.assertTrue((models_dir / "logistic_regression_pipeline.joblib").exists())
            self.assertTrue((models_dir / "random_forest_pipeline.joblib").exists())
            self.assertTrue((models_dir / "xgboost_pipeline.joblib").exists())

            # Verify JSON & CSV reports exist and match report structure.
            json_report = experiments_dir / "baseline_evaluation.json"
            csv_report = experiments_dir / "baseline_evaluation.csv"
            self.assertTrue(json_report.exists())
            self.assertTrue(csv_report.exists())
            parsed = json.loads(json_report.read_text(encoding="utf-8"))
            self.assertEqual(parsed["random_state"], 42)
            self.assertEqual(parsed["selected_model_name"], report.selected_model_name)

            # Verify saved best model includes preprocessing and works via SklearnModelAdapter.
            adapter = create_adapter("sklearn", model_name=report.selected_model_name)
            adapter.load_model(best_path)
            raw_sample = X.iloc[:4].copy()
            raw_sample.iloc[0, raw_sample.columns.get_loc("TotalCharges")] = np.nan
            output = adapter.predict_with_proba(raw_sample)
            self.assertEqual(output.predictions.shape, (4,))
            self.assertIsNotNone(output.probabilities)
            assert output.probabilities is not None
            self.assertEqual(output.probabilities.shape, (4, 2))

    def test_selection_uses_validation_metrics_not_test_metrics(self) -> None:
        df = _make_training_fixture(90)
        schema = build_telco_churn_schema()
        X, y = prepare_telco_features_and_target(df)

        candidates = [
            CandidateModelSpec(
                name="dummy_baseline",
                estimator_class="DummyClassifier",
                estimator_factory=lambda: DummyClassifier(strategy="most_frequent"),
                hyperparameters={"strategy": "most_frequent"},
            ),
            CandidateModelSpec(
                name="logistic_regression",
                estimator_class="LogisticRegression",
                estimator_factory=lambda: LogisticRegression(max_iter=1000, random_state=42),
                hyperparameters={"max_iter": 1000, "random_state": 42},
            ),
        ]

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            runner = BaselineTrainingPipeline(
                models_dir=tmp_root / "models",
                experiments_dir=tmp_root / "experiments",
                random_state=42,
                selection_metric="roc_auc",
            )
            report = runner.run(X=X, y=y, schema=schema, candidates=candidates)

            val_by_name = {
                c.model_name: c.validation_metrics.roc_auc for c in report.candidates
            }
            self.assertAlmostEqual(val_by_name["dummy_baseline"] or 0.0, 0.5)
            self.assertGreater(val_by_name["logistic_regression"] or 0.0, 0.5)
            self.assertEqual(report.selected_model_name, "logistic_regression")


if __name__ == "__main__":
    unittest.main()
