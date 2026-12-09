"""Tests for common MonitoringResult, AlertResult, and ValidationReport structures."""

from __future__ import annotations

import unittest

from src.alerts import AlertLevel, AlertResult
from src.core import ValidationIssue, ValidationReport
from src.monitoring import MonitoringResult, SeverityLevel, SignalType


class TestResultStructures(unittest.TestCase):
    """Verify standardized monitoring and alert result schemas."""

    def test_monitoring_result_serialization(self) -> None:
        result = MonitoringResult(
            batch_id="batch_001",
            signal_type=SignalType.DATA_DRIFT,
            detector_name="ks_detector",
            score=0.012,
            threshold=0.05,
            drift_detected=True,
            sample_count=200,
            severity=SeverityLevel.MEDIUM,
            feature_scores={"MonthlyCharges": 0.008, "tenure": 0.21},
            label_coverage=0.25,
        )
        payload = result.to_dict()
        self.assertEqual(payload["batch_id"], "batch_001")
        self.assertEqual(payload["signal_type"], "data_drift")
        self.assertEqual(payload["severity"], "medium")
        self.assertTrue(payload["drift_detected"])
        self.assertIn("timestamp", payload)

    def test_alert_result_serialization(self) -> None:
        signal_res = MonitoringResult(
            batch_id="batch_002",
            signal_type=SignalType.PREDICTION_DRIFT,
            detector_name="psi_detector",
            score=0.31,
            threshold=0.25,
            drift_detected=True,
            sample_count=200,
            severity=SeverityLevel.HIGH,
        )
        alert = AlertResult(
            batch_id="batch_002",
            level=AlertLevel.ESCALATED,
            title="Multi-signal drift detected",
            message="Data and prediction drift exceeded thresholds.",
            triggered_signals=[SignalType.DATA_DRIFT, SignalType.PREDICTION_DRIFT],
            contributing_results=[signal_res],
            label_availability_ratio=0.15,
            recommended_actions=["Prioritize label acquisition"],
            root_cause_hints=["Shift in MonthlyCharges"],
            requires_retraining=False,
        )
        payload = alert.to_dict()
        self.assertEqual(payload["level"], "escalated")
        self.assertEqual(payload["triggered_signals"], ["data_drift", "prediction_drift"])
        self.assertEqual(len(payload["contributing_results"]), 1)
        self.assertIn("alert_id", payload)

    def test_invalid_label_coverage_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            MonitoringResult(
                batch_id="bad_batch",
                signal_type=SignalType.MODEL_PERFORMANCE,
                detector_name="accuracy_monitor",
                score=0.80,
                drift_detected=False,
                sample_count=100,
                label_coverage=1.2,
            )

    def test_validation_report_separates_errors_and_warnings(self) -> None:
        report = ValidationReport(
            dataset_name="sample",
            is_valid=False,
            row_count=10,
            column_count=2,
            issues=[
                ValidationIssue(code="W1", severity="warning", message="warn"),
                ValidationIssue(code="E1", severity="error", message="err"),
            ],
        )
        self.assertEqual(len(report.warnings), 1)
        self.assertEqual(len(report.errors), 1)


if __name__ == "__main__":
    unittest.main()
