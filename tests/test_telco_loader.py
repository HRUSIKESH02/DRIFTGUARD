"""Tests for IBM Telco Customer Churn data loader and schema validation."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import pandas as pd

from src.core import DatasetLoadError, SchemaValidationError
from src.data import TelcoChurnDataLoader


def _build_valid_telco_rows() -> list[dict[str, object]]:
    """Construct two minimal schema-compliant rows for schema validation tests."""
    return [
        {
            "customerID": "7590-VHVEG",
            "gender": "Female",
            "SeniorCitizen": 0,
            "Partner": "Yes",
            "Dependents": "No",
            "tenure": 1,
            "PhoneService": "No",
            "MultipleLines": "No phone service",
            "InternetService": "DSL",
            "OnlineSecurity": "No",
            "OnlineBackup": "Yes",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "No",
            "StreamingMovies": "No",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": 29.85,
            "TotalCharges": "29.85",
            "Churn": "No",
        },
        {
            "customerID": "5575-GNVDE",
            "gender": "Male",
            "SeniorCitizen": 0,
            "Partner": "No",
            "Dependents": "No",
            "tenure": 0,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "DSL",
            "OnlineSecurity": "Yes",
            "OnlineBackup": "No",
            "DeviceProtection": "Yes",
            "TechSupport": "No",
            "StreamingTV": "No",
            "StreamingMovies": "No",
            "Contract": "One year",
            "PaperlessBilling": "No",
            "PaymentMethod": "Mailed check",
            "MonthlyCharges": 56.95,
            "TotalCharges": " ",
            "Churn": "Yes",
        },
    ]


class TestTelcoChurnDataLoader(unittest.TestCase):
    """Verify strict loading and schema checks for IBM Telco Customer Churn."""

    def test_missing_dataset_file_raises_error_never_fabricates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            missing_csv = Path(tmp_dir) / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
            loader = TelcoChurnDataLoader(file_path=missing_csv)
            with self.assertRaises(DatasetLoadError):
                loader.load()

    def test_valid_dataset_passes_and_reports_blank_total_charges(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / "telco.csv"
            pd.DataFrame(_build_valid_telco_rows()).to_csv(csv_path, index=False)

            loader = TelcoChurnDataLoader(
                file_path=csv_path,
                strict_schema=True,
                allow_missing_total_charges=True,
            )
            df, report = loader.load_and_validate()

            self.assertTrue(report.is_valid)
            self.assertEqual(report.row_count, 2)
            self.assertEqual(report.column_count, 21)
            self.assertEqual(report.missing_counts["TotalCharges"], 1)
            self.assertEqual(len(report.warnings), 1)
            self.assertEqual(report.warnings[0].code, "MISSING_VALUES_DETECTED")

            X, y = loader.split_features_target(df, drop_id=True, encode_target=True)
            self.assertNotIn("customerID", X.columns)
            self.assertNotIn("Churn", X.columns)
            assert y is not None
            self.assertEqual(y.tolist(), [0, 1])

    def test_missing_required_column_fails_strict_validation(self) -> None:
        df = pd.DataFrame(_build_valid_telco_rows()).drop(columns=["tenure"])
        with tempfile.TemporaryDirectory() as tmp_dir:
            loader = TelcoChurnDataLoader(
                file_path=Path(tmp_dir) / "unused.csv",
                strict_schema=True,
            )
            with self.assertRaises(SchemaValidationError):
                loader.validate(df)

    def test_invalid_target_value_fails_validation(self) -> None:
        rows = _build_valid_telco_rows()
        rows[0]["Churn"] = "Maybe"
        df = pd.DataFrame(rows)
        with tempfile.TemporaryDirectory() as tmp_dir:
            loader = TelcoChurnDataLoader(
                file_path=Path(tmp_dir) / "unused.csv",
                strict_schema=False,
            )
            report = loader.validate(df)
            self.assertFalse(report.is_valid)
            codes = {issue.code for issue in report.errors}
            self.assertIn("INVALID_TARGET_VALUES", codes)

    def test_invalid_dtype_and_non_numeric_total_charges_fail_validation(self) -> None:
        rows = _build_valid_telco_rows()
        rows[0]["MonthlyCharges"] = "not_a_number"
        rows[1]["TotalCharges"] = "corrupt_text"
        df = pd.DataFrame(rows)
        with tempfile.TemporaryDirectory() as tmp_dir:
            loader = TelcoChurnDataLoader(
                file_path=Path(tmp_dir) / "unused.csv",
                strict_schema=False,
            )
            report = loader.validate(df)
            self.assertFalse(report.is_valid)
            codes = {issue.code for issue in report.errors}
            self.assertIn("INVALID_DTYPE", codes)
            self.assertIn("NUMERIC_COERCION_FAILED", codes)

    def test_unlabeled_incoming_batch_mode_allows_missing_target(self) -> None:
        df = pd.DataFrame(_build_valid_telco_rows()).drop(columns=["Churn"])
        with tempfile.TemporaryDirectory() as tmp_dir:
            loader = TelcoChurnDataLoader(
                file_path=Path(tmp_dir) / "unused.csv",
                strict_schema=True,
                require_target=False,
            )
            report = loader.validate(df)
            self.assertTrue(report.is_valid)


if __name__ == "__main__":
    unittest.main()
