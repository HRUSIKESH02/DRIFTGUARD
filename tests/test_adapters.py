"""Tests for model adapter interfaces, factory, Scikit-learn, and XGBoost adapters."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
import xgboost as xgb

from src.adapters import (
    BaseModelAdapter,
    SklearnModelAdapter,
    XGBoostModelAdapter,
    create_adapter,
    list_registered_adapters,
)
from src.core import (
    ModelAdapterError,
    ModelLoadError,
    PredictionError,
    UnsupportedCapabilityError,
)


class TestModelAdapters(unittest.TestCase):
    """Verify Scikit-learn and XGBoost adapters conform to BaseModelAdapter."""

    def setUp(self) -> None:
        rng = np.random.default_rng(42)
        self.X_df = pd.DataFrame(
            {
                "f1": rng.normal(size=40),
                "f2": rng.normal(size=40),
                "f3": rng.uniform(0, 1, size=40),
            }
        )
        self.y_cls = (self.X_df["f1"] + self.X_df["f2"] > 0).astype(int).to_numpy()
        self.y_reg = (2.0 * self.X_df["f1"] - self.X_df["f3"]).to_numpy()

    def test_factory_registers_expected_adapters(self) -> None:
        registered = list_registered_adapters()
        self.assertIn("sklearn", registered)
        self.assertIn("xgboost", registered)

        adapter = create_adapter("sklearn", model_name="clf_test")
        self.assertIsInstance(adapter, BaseModelAdapter)
        self.assertIsInstance(adapter, SklearnModelAdapter)

    def test_unknown_adapter_raises_error(self) -> None:
        with self.assertRaises(ModelAdapterError):
            create_adapter("unknown_framework")

    def test_unloaded_adapter_raises_on_predict(self) -> None:
        adapter = SklearnModelAdapter(model_name="unloaded")
        with self.assertRaises(ModelAdapterError):
            adapter.predict(self.X_df)

    def test_sklearn_classifier_adapter_load_and_predict(self) -> None:
        clf = LogisticRegression(random_state=42).fit(self.X_df, self.y_cls)
        with tempfile.TemporaryDirectory() as tmp_dir:
            model_path = Path(tmp_dir) / "logreg.joblib"
            joblib.dump(clf, model_path)

            adapter = create_adapter("sklearn", model_name="logreg")
            adapter.load_model(model_path)

            self.assertTrue(adapter.is_loaded)
            self.assertTrue(adapter.supports_probabilities)
            self.assertEqual(adapter.expected_features, ["f1", "f2", "f3"])

            output = adapter.predict_with_proba(self.X_df.iloc[:5])
            self.assertEqual(output.predictions.shape, (5,))
            self.assertIsNotNone(output.probabilities)
            assert output.probabilities is not None
            self.assertEqual(output.probabilities.shape, (5, 2))

            # Column order invariance via DataFrame column alignment
            reordered = self.X_df[["f3", "f1", "f2"]].iloc[:5]
            np.testing.assert_array_equal(adapter.predict(reordered), output.predictions)

    def test_sklearn_regressor_raises_unsupported_for_predict_proba(self) -> None:
        reg = LinearRegression().fit(self.X_df, self.y_reg)
        with tempfile.TemporaryDirectory() as tmp_dir:
            model_path = Path(tmp_dir) / "linreg.joblib"
            joblib.dump(reg, model_path)

            adapter = SklearnModelAdapter(model_name="linreg")
            adapter.load_model(model_path)

            self.assertFalse(adapter.supports_probabilities)
            preds = adapter.predict(self.X_df.iloc[:4])
            self.assertEqual(preds.shape, (4,))
            with self.assertRaises(UnsupportedCapabilityError):
                adapter.predict_proba(self.X_df.iloc[:4])

    def test_sklearn_missing_column_raises_prediction_error(self) -> None:
        clf = LogisticRegression(random_state=42).fit(self.X_df, self.y_cls)
        with tempfile.TemporaryDirectory() as tmp_dir:
            model_path = Path(tmp_dir) / "logreg.joblib"
            joblib.dump(clf, model_path)

            adapter = SklearnModelAdapter(model_name="logreg")
            adapter.load_model(model_path)
            with self.assertRaises(PredictionError):
                adapter.predict(self.X_df[["f1", "f2"]])

    def test_xgboost_classifier_joblib_and_native_json(self) -> None:
        xgb_clf = xgb.XGBClassifier(
            n_estimators=5,
            max_depth=2,
            learning_rate=0.2,
            random_state=42,
            eval_metric="logloss",
        ).fit(self.X_df, self.y_cls)

        with tempfile.TemporaryDirectory() as tmp_dir:
            joblib_path = Path(tmp_dir) / "xgb_clf.joblib"
            native_path = Path(tmp_dir) / "xgb_clf.json"
            joblib.dump(xgb_clf, joblib_path)
            xgb_clf.save_model(native_path)

            for path in (joblib_path, native_path):
                adapter = create_adapter(
                    "xgboost",
                    model_name="xgb_test",
                    task_type="classification",
                )
                adapter.load_model(path)
                self.assertTrue(adapter.is_loaded)
                self.assertTrue(adapter.supports_probabilities)

                output = adapter.predict_with_proba(self.X_df.iloc[:6])
                self.assertEqual(output.predictions.shape, (6,))
                self.assertIsNotNone(output.probabilities)
                assert output.probabilities is not None
                self.assertEqual(output.probabilities.shape, (6, 2))

    def test_xgboost_regressor_disallows_predict_proba(self) -> None:
        xgb_reg = xgb.XGBRegressor(
            n_estimators=5,
            max_depth=2,
            learning_rate=0.2,
            random_state=42,
        ).fit(self.X_df, self.y_reg)

        with tempfile.TemporaryDirectory() as tmp_dir:
            model_path = Path(tmp_dir) / "xgb_reg.joblib"
            joblib.dump(xgb_reg, model_path)

            adapter = XGBoostModelAdapter(model_name="xgb_reg", task_type="regression")
            adapter.load_model(model_path)
            self.assertFalse(adapter.supports_probabilities)
            self.assertEqual(adapter.predict(self.X_df.iloc[:3]).shape, (3,))
            with self.assertRaises(UnsupportedCapabilityError):
                adapter.predict_proba(self.X_df.iloc[:3])

    def test_missing_model_file_raises_model_load_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            missing = Path(tmp_dir) / "does_not_exist.joblib"
            with self.assertRaises(ModelLoadError):
                SklearnModelAdapter().load_model(missing)
            with self.assertRaises(ModelLoadError):
                XGBoostModelAdapter().load_model(missing)


if __name__ == "__main__":
    unittest.main()
