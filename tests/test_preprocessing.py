"""Tests for preprocessing pipelines, Telco cleaning, and stratified splitting."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.core import SchemaValidationError
from src.data import build_telco_churn_schema
from src.training import (
    build_feature_preprocessor,
    clean_telco_dataframe,
    infer_feature_groups,
    prepare_telco_features_and_target,
    stratified_train_val_test_split,
)


def _make_sample_telco_df(n_rows: int = 30) -> pd.DataFrame:
    rows = []
    for idx in range(n_rows):
        rows.append(
            {
                "customerID": f"CUST-{idx:04d}",
                "gender": "Female" if idx % 2 == 0 else "Male",
                "SeniorCitizen": int(idx % 5 == 0),
                "Partner": "Yes" if idx % 3 == 0 else "No",
                "Dependents": "No",
                "tenure": idx,
                "PhoneService": "Yes",
                "MultipleLines": "No" if idx % 2 == 0 else "Yes",
                "InternetService": "Fiber optic" if idx % 2 == 0 else "DSL",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month" if idx % 2 == 0 else "One year",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 30.0 + float(idx),
                "TotalCharges": " " if idx == 0 else f"{(idx + 1) * 30.0:.2f}",
                "Churn": "Yes" if idx % 3 == 0 else "No",
            }
        )
    return pd.DataFrame(rows)


class TestPreprocessingAndSplitting(unittest.TestCase):
    """Verify cleaning, leakage-free ColumnTransformer, and stratified splitting."""

    def test_clean_and_prepare_removes_customer_id_and_encodes_target(self) -> None:
        df = _make_sample_telco_df(12)
        cleaned = clean_telco_dataframe(df)
        self.assertTrue(pd.isna(cleaned.loc[0, "TotalCharges"]))
        self.assertTrue(pd.api.types.is_float_dtype(cleaned["TotalCharges"]))

        X, y = prepare_telco_features_and_target(df)
        self.assertNotIn("customerID", X.columns)
        self.assertNotIn("Churn", X.columns)
        self.assertEqual(set(y.unique().tolist()), {0, 1})
        self.assertEqual(len(X), 12)

    def test_non_numeric_total_charges_raises_schema_error(self) -> None:
        df = _make_sample_telco_df(6)
        df.loc[1, "TotalCharges"] = "invalid_number"
        with self.assertRaises(SchemaValidationError):
            clean_telco_dataframe(df)

    def test_preprocessor_fits_only_on_training_split_no_leakage(self) -> None:
        df = _make_sample_telco_df(30)
        schema = build_telco_churn_schema()
        X, y = prepare_telco_features_and_target(df)
        split = stratified_train_val_test_split(X, y, random_state=42)

        num_cols, cat_cols = infer_feature_groups(split.X_train, schema=schema)
        self.assertIn("TotalCharges", num_cols)
        self.assertIn("Contract", cat_cols)

        preprocessor = build_feature_preprocessor(num_cols, cat_cols)
        preprocessor.fit(split.X_train)

        # Mutate validation TotalCharges heavily; refitting on X_train must produce identical stats.
        expected_median = split.X_train["TotalCharges"].median()
        fitted_imputer = preprocessor.named_transformers_["num"].named_steps["imputer"]
        total_charges_idx = num_cols.index("TotalCharges")
        self.assertAlmostEqual(float(fitted_imputer.statistics_[total_charges_idx]), float(expected_median))

        # Unseen category and NaN in validation/incoming batch transform without error.
        val_copy = split.X_val.copy()
        val_copy.iloc[0, val_copy.columns.get_loc("TotalCharges")] = np.nan
        val_copy.iloc[0, val_copy.columns.get_loc("Contract")] = "UnseenContract"
        transformed = preprocessor.transform(val_copy)
        self.assertEqual(transformed.shape[0], len(val_copy))
        self.assertFalse(np.isnan(transformed).any())

    def test_stratified_split_preserves_counts_disjointness_and_class_balance(self) -> None:
        df = _make_sample_telco_df(50)
        X, y = prepare_telco_features_and_target(df)
        split = stratified_train_val_test_split(
            X,
            y,
            train_size=0.6,
            val_size=0.2,
            test_size=0.2,
            random_state=42,
        )

        self.assertEqual(len(split.X_train), 30)
        self.assertEqual(len(split.X_val), 10)
        self.assertEqual(len(split.X_test), 10)

        train_idx = set(split.X_train.index)
        val_idx = set(split.X_val.index)
        test_idx = set(split.X_test.index)
        self.assertTrue(train_idx.isdisjoint(val_idx))
        self.assertTrue(train_idx.isdisjoint(test_idx))
        self.assertTrue(val_idx.isdisjoint(test_idx))

        overall_rate = float(y.mean())
        self.assertAlmostEqual(float(split.y_train.mean()), overall_rate, delta=0.05)
        self.assertAlmostEqual(float(split.y_val.mean()), overall_rate, delta=0.06)
        self.assertAlmostEqual(float(split.y_test.mean()), overall_rate, delta=0.06)

    def test_invalid_split_ratios_raise_value_error(self) -> None:
        df = _make_sample_telco_df(20)
        X, y = prepare_telco_features_and_target(df)
        with self.assertRaises(ValueError):
            stratified_train_val_test_split(X, y, train_size=0.5, val_size=0.2, test_size=0.2)


if __name__ == "__main__":
    unittest.main()
