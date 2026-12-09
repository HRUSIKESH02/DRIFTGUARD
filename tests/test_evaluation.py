"""Tests for binary classification evaluation metrics and result persistence."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.evaluation import evaluate_binary_classification, save_evaluation_results


class TestEvaluationMetrics(unittest.TestCase):
    """Verify binary classification metric calculations and JSON/CSV persistence."""

    def test_evaluate_binary_classification_exact_values(self) -> None:
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 1, 0, 1])
        y_proba = np.array(
            [
                [0.9, 0.1],
                [0.4, 0.6],
                [0.6, 0.4],
                [0.1, 0.9],
            ]
        )

        metrics = evaluate_binary_classification(y_true, y_pred, y_proba)
        self.assertAlmostEqual(metrics.accuracy, 0.5)
        self.assertAlmostEqual(metrics.precision, 0.5)
        self.assertAlmostEqual(metrics.recall, 0.5)
        self.assertAlmostEqual(metrics.f1_score, 0.5)
        self.assertIsNotNone(metrics.roc_auc)
        assert metrics.roc_auc is not None
        self.assertAlmostEqual(metrics.roc_auc, 0.75)
        self.assertEqual(metrics.confusion_matrix, [[1, 1], [1, 1]])

    def test_single_class_returns_none_roc_auc(self) -> None:
        metrics = evaluate_binary_classification(
            y_true=[0, 0, 0],
            y_pred=[0, 0, 1],
            y_proba=[0.1, 0.2, 0.8],
        )
        self.assertIsNone(metrics.roc_auc)
        self.assertEqual(metrics.confusion_matrix, [[2, 1], [0, 0]])

    def test_save_evaluation_results_writes_json_and_csv(self) -> None:
        sample_report = {
            "selected_model_name": "logistic_regression",
            "candidates": [
                {
                    "model_name": "logistic_regression",
                    "validation_metrics": {
                        "accuracy": 0.8,
                        "precision": 0.7,
                        "recall": 0.6,
                        "f1_score": 0.646,
                        "roc_auc": 0.85,
                        "confusion_matrix": [[50, 10], [10, 15]],
                        "sample_count": 85,
                    },
                }
            ],
            "test_evaluation": {
                "model_name": "logistic_regression",
                "metrics": {
                    "accuracy": 0.79,
                    "precision": 0.68,
                    "recall": 0.58,
                    "f1_score": 0.626,
                    "roc_auc": 0.84,
                    "confusion_matrix": [[49, 11], [11, 14]],
                    "sample_count": 85,
                },
            },
        }

        with tempfile.TemporaryDirectory() as tmp_dir:
            json_path = Path(tmp_dir) / "eval.json"
            csv_path = Path(tmp_dir) / "eval.csv"
            saved_json, saved_csv = save_evaluation_results(sample_report, json_path, csv_path)

            self.assertTrue(saved_json.exists())
            assert saved_csv is not None
            self.assertTrue(saved_csv.exists())

            loaded = json.loads(saved_json.read_text(encoding="utf-8"))
            self.assertEqual(loaded["selected_model_name"], "logistic_regression")

            with saved_csv.open("r", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["split"], "validation")
            self.assertEqual(rows[1]["split"], "test")


if __name__ == "__main__":
    unittest.main()
