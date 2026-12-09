"""Unit tests for Phase 4 independent monitoring detectors."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, RidgeClassifier

from src.adapters import create_adapter
from src.core import DatasetSchema, FeatureDataType, FeatureSpec, MonitoringResult, SeverityLevel, SignalType
from src.monitoring import (
    DataDriftDetector,
    DataQualityMonitor,
    PredictionDriftDetector,
)


def _make_generic_df(n_rows: int = 120, seed: int = 42) -> pd.DataFrame:
    """Create a dataset-agnostic in-memory DataFrame (no Telco-specific column names)."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "record_id": [f"REC-{i:04d}" for i in range(n_rows)],
            "num_a": rng.normal(loc=50.0, scale=10.0, size=n_rows),
            "num_b": rng.integers(1, 60, size=n_rows),
            "cat_segment": rng.choice(["alpha", "beta", "gamma"], size=n_rows, p=[0.5, 0.3, 0.2]),
            "cat_channel": rng.choice(["web", "mobile"], size=n_rows, p=[0.6, 0.4]),
        }
    )


def _make_generic_schema() -> DatasetSchema:
    return DatasetSchema(
        name="generic_monitoring_fixture",
        features=(
            FeatureSpec(name="record_id", dtype=FeatureDataType.STRING, required=True, nullable=False),
            FeatureSpec(
                name="num_a",
                dtype=FeatureDataType.FLOAT,
                required=True,
                nullable=False,
                min_value=0.0,
                max_value=200.0,
            ),
            FeatureSpec(
                name="num_b",
                dtype=FeatureDataType.INTEGER,
                required=True,
                nullable=True,
                min_value=0,
                coerce_numeric=True,
            ),
            FeatureSpec(
                name="cat_segment",
                dtype=FeatureDataType.CATEGORICAL,
                required=True,
                nullable=False,
                allowed_values=("alpha", "beta", "gamma"),
            ),
            FeatureSpec(
                name="cat_channel",
                dtype=FeatureDataType.CATEGORICAL,
                required=True,
                nullable=False,
                allowed_values=("web", "mobile"),
            ),
        ),
        id_column="record_id",
        target_column=None,
        allow_extra_columns=False,
    )


class TestDataDriftDetector(unittest.TestCase):
    """Tests for numerical (KS) and categorical (Chi-square) data drift checks."""

    def test_no_drift_on_same_distribution(self) -> None:
        ref = _make_generic_df(300, seed=10)
        inc = _make_generic_df(150, seed=11)
        schema = _make_generic_schema()

        detector = DataDriftDetector(
            reference_data=ref,
            schema=schema,
            p_value_threshold=0.05,
            practical_threshold=0.15,
            min_sample_size=30,
        )
        report = detector.detect(inc, batch_id="b-normal")

        self.assertFalse(report.detected)
        self.assertEqual(report.status, "ok")
        self.assertEqual(report.sample_size, 150)
        self.assertEqual(len(report.checks), 4)
        mon_res = report.to_monitoring_result()
        self.assertIsInstance(mon_res, MonitoringResult)
        self.assertEqual(mon_res.signal_type, SignalType.DATA_DRIFT)
        self.assertFalse(mon_res.drift_detected)

    def test_detects_numerical_and_categorical_shifts(self) -> None:
        ref = _make_generic_df(300, seed=1)
        inc = _make_generic_df(120, seed=2)
        rng = np.random.default_rng(99)
        inc["num_a"] = inc["num_a"] + 25.0
        inc["cat_segment"] = rng.choice(["alpha", "beta", "gamma"], size=len(inc), p=[0.05, 0.05, 0.90])

        detector = DataDriftDetector(
            reference_data=ref,
            schema=_make_generic_schema(),
            p_value_threshold=0.05,
            practical_threshold=0.10,
            min_sample_size=30,
        )
        report = detector.detect(inc, batch_id="b-shifted")

        self.assertTrue(report.detected)
        self.assertEqual(report.status, "detected")
        by_name = {chk.signal_name: chk for chk in report.checks}

        self.assertTrue(by_name["num_a"].detected)
        self.assertEqual(by_name["num_a"].statistical_method, "kolmogorov_smirnov_2samp")
        self.assertLess(by_name["num_a"].p_value, 0.05)
        self.assertGreaterEqual(by_name["num_a"].effect_size, 0.10)

        self.assertTrue(by_name["cat_segment"].detected)
        self.assertEqual(by_name["cat_segment"].statistical_method, "chi_square_homogeneity")
        self.assertLess(by_name["cat_segment"].p_value, 0.05)
        self.assertGreaterEqual(by_name["cat_segment"].effect_size, 0.10)
        self.assertFalse(by_name["num_b"].detected)

    def test_separates_statistical_significance_from_practical_importance(self) -> None:
        rng = np.random.default_rng(7)
        ref = pd.DataFrame({"metric": rng.normal(100.0, 10.0, size=5000)})
        # Tiny 0.5 shift -> statistically detectable at N=5000, but practically negligible (KS D << 0.10)
        inc = pd.DataFrame({"metric": rng.normal(100.5, 10.0, size=5000)})

        detector = DataDriftDetector(
            reference_data=ref,
            p_value_threshold=0.05,
            practical_threshold=0.10,
            min_sample_size=30,
            require_practical_significance=True,
        )
        report = detector.detect(inc)
        chk = report.checks[0]

        self.assertTrue(chk.statistically_significant)
        self.assertFalse(chk.practically_significant)
        self.assertEqual(chk.status, "minor_statistical_difference")
        self.assertEqual(chk.severity, SeverityLevel.INFO)
        self.assertFalse(report.detected)

    def test_handles_missing_values_and_insufficient_samples(self) -> None:
        ref = _make_generic_df(150, seed=5)
        inc = _make_generic_df(12, seed=6)
        inc.loc[:3, "num_a"] = np.nan

        detector = DataDriftDetector(
            reference_data=ref,
            schema=_make_generic_schema(),
            min_sample_size=30,
        )
        report = detector.detect(inc)

        self.assertFalse(report.detected)
        self.assertEqual(report.status, "insufficient_samples")
        self.assertTrue(all(chk.status == "insufficient_samples" for chk in report.checks))

    def test_sparse_categorical_chi_square_uses_permutation_or_pooling_and_preserves_unseen(self) -> None:
        rng = np.random.default_rng(14)
        ref = pd.DataFrame(
            {
                "segment": rng.choice(["A", "B", "C"], size=400, p=[0.6, 0.3, 0.1]),
            }
        )
        inc = pd.DataFrame(
            {
                "segment": ["A"] * 50 + ["B"] * 25 + ["C"] * 22 + ["UNSEEN_NEW"] * 3,
            }
        )
        detector = DataDriftDetector(reference_data=ref, min_sample_size=30, practical_threshold=0.05)
        report = detector.detect(inc)
        chk = report.checks[0]

        self.assertEqual(chk.statistical_method, "chi_square_permutation")
        self.assertTrue(chk.metadata["sparse_expected_cells"])
        self.assertEqual(chk.metadata["unseen_categories"], ["UNSEEN_NEW"])
        self.assertGreater(chk.p_value, 0.0)
        self.assertLess(chk.p_value, 0.05)
        self.assertTrue(chk.detected)


class TestPredictionDriftDetector(unittest.TestCase):
    """Tests for model-independent prediction drift with and without probabilities."""

    def test_detects_prediction_and_probability_drift_via_sklearn_adapter(self) -> None:
        rng = np.random.default_rng(12)
        X_train = rng.normal(0.0, 1.0, size=(200, 3))
        y_train = (X_train[:, 0] + X_train[:, 1] > 0.0).astype(int)

        clf = LogisticRegression(random_state=42)
        clf.fit(X_train, y_train)

        with tempfile.TemporaryDirectory() as tmp_dir:
            model_path = Path(tmp_dir) / "logreg.joblib"
            joblib.dump(clf, model_path)

            adapter = create_adapter("sklearn", model_name="logreg_test")
            adapter.load_model(model_path)

            detector = PredictionDriftDetector(min_sample_size=30, practical_threshold=0.10)
            detector.fit_from_adapter(adapter=adapter, reference_features=X_train)

            # Normal incoming sample
            X_norm = rng.normal(0.0, 1.0, size=(120, 3))
            normal_report = detector.detect(adapter=adapter, incoming_features=X_norm)
            self.assertFalse(normal_report.detected)

            # Strongly shifted incoming sample pushing predictions to class 1
            X_shift = rng.normal(2.5, 0.8, size=(120, 3))
            shift_report = detector.detect(adapter=adapter, incoming_features=X_shift)
            self.assertTrue(shift_report.detected)
            self.assertEqual(shift_report.status, "detected")
            by_sig = {chk.signal_name: chk for chk in shift_report.checks}
            self.assertTrue(by_sig["predicted_class_distribution"].detected)
            self.assertTrue(by_sig["prediction_probability_distribution"].detected)

    def test_supports_adapter_without_predict_proba(self) -> None:
        rng = np.random.default_rng(22)
        X_train = rng.normal(0.0, 1.0, size=(200, 3))
        y_train = (X_train[:, 0] > 0.0).astype(int)

        clf = RidgeClassifier(random_state=42)
        clf.fit(X_train, y_train)

        with tempfile.TemporaryDirectory() as tmp_dir:
            model_path = Path(tmp_dir) / "ridge.joblib"
            joblib.dump(clf, model_path)

            adapter = create_adapter("sklearn", model_name="ridge_no_proba")
            adapter.load_model(model_path)

            detector = PredictionDriftDetector(min_sample_size=30, practical_threshold=0.10)
            detector.fit_from_adapter(adapter=adapter, reference_features=X_train)

            X_shift = rng.normal(2.2, 0.5, size=(100, 3))
            report = detector.detect(adapter=adapter, incoming_features=X_shift)

            by_sig = {chk.signal_name: chk for chk in report.checks}
            self.assertTrue(by_sig["predicted_class_distribution"].detected)
            self.assertEqual(by_sig["prediction_probability_distribution"].status, "skipped")
            self.assertFalse(by_sig["prediction_probability_distribution"].detected)
            self.assertFalse(report.metadata["supports_probabilities"])


class TestDataQualityMonitor(unittest.TestCase):
    """Tests for schema compliance, missingness, unexpected categories, and bounds."""

    def test_clean_batch_passes_data_quality(self) -> None:
        df = _make_generic_df(50, seed=3)
        df["num_a"] = df["num_a"].clip(0.0, 200.0)
        monitor = DataQualityMonitor(schema=_make_generic_schema(), min_sample_size=30)
        report = monitor.detect(df)

        self.assertFalse(report.detected)
        self.assertEqual(report.status, "ok")
        self.assertEqual(report.severity, SeverityLevel.NONE)

    def test_detects_missing_unexpected_category_and_range_violations(self) -> None:
        df = _make_generic_df(50, seed=4)
        df["num_a"] = df["num_a"].clip(1.0, 150.0)
        df.loc[0:4, "cat_channel"] = None
        df.loc[5:9, "cat_segment"] = "unknown_tier"
        df.loc[10:12, "num_a"] = -5.0
        df["num_b"] = df["num_b"].astype(object)
        df.loc[13:15, "num_b"] = "bad_int"

        monitor = DataQualityMonitor(
            schema=_make_generic_schema(),
            missing_rate_threshold=0.05,
            invalid_rate_threshold=0.05,
            min_sample_size=30,
        )
        report = monitor.detect(df)
        self.assertTrue(report.detected)
        self.assertEqual(report.status, "detected")

        by_sig = {chk.signal_name: chk for chk in report.checks}
        self.assertTrue(by_sig["missing_values"].detected)
        self.assertTrue(by_sig["unexpected_categories"].detected)
        self.assertTrue(by_sig["numeric_range_violations"].detected)
        self.assertTrue(by_sig["invalid_values"].detected)

    def test_small_clean_batch_reports_insufficient_samples(self) -> None:
        df = _make_generic_df(8, seed=8)
        df["num_a"] = df["num_a"].clip(0.0, 200.0)
        monitor = DataQualityMonitor(schema=_make_generic_schema(), min_sample_size=30)
        report = monitor.detect(df)

        self.assertFalse(report.detected)
        self.assertEqual(report.status, "insufficient_samples")


if __name__ == "__main__":
    unittest.main()
