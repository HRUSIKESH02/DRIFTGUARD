"""Comprehensive Phase 7 unit tests for root cause validation and diagnostic intelligence."""

from __future__ import annotations

import unittest

from src.alerts import (
    AlertEscalationEngine,
    AlertHistoryStore,
    AlertSeverity,
    AlertStatus,
    EvidenceQualityLevel,
    RecommendationItem,
)
from src.core import AlertingConfig, SeverityLevel, SignalType
from src.labels import LabelAvailabilityReport, PerformanceMetricsResult
from src.monitoring import DetectorReport, SignalCheckResult


def _make_feature_check(
    feature_name: str,
    *,
    method: str = "kolmogorov_smirnov_2samp",
    p_value: float,
    effect_size: float,
    test_statistic: float | None = None,
    sample_size: int = 200,
    reference_sample_size: int = 1000,
    metadata: dict | None = None,
) -> SignalCheckResult:
    sufficient = sample_size >= 30
    detected = sufficient and p_value < 0.05 and effect_size >= 0.10
    return SignalCheckResult(
        detector_name="data_drift_detector",
        signal_name=feature_name,
        statistical_method=method,
        test_statistic=test_statistic if test_statistic is not None else effect_size,
        p_value=p_value,
        effect_size=effect_size,
        configured_threshold=0.05,
        practical_threshold=0.10,
        sample_size=sample_size,
        reference_sample_size=reference_sample_size,
        statistically_significant=p_value < 0.05,
        practically_significant=effect_size >= 0.10,
        detected=detected,
        status=("detected" if detected else "ok") if sufficient else "insufficient_samples",
        severity=SeverityLevel.MEDIUM if detected else SeverityLevel.NONE,
        metadata=metadata or {},
    )


def _data_drift_report(
    checks: list[SignalCheckResult],
    *,
    sample_size: int = 200,
    batch_id: str = "b_diag",
) -> DetectorReport:
    sufficient = sample_size >= 30
    detected = sufficient and any(c.detected for c in checks)
    return DetectorReport(
        detector_name="data_drift_detector",
        signal_type=SignalType.DATA_DRIFT,
        batch_id=batch_id,
        detected=detected,
        status=("detected" if detected else "ok") if sufficient else "insufficient_samples",
        sample_size=sample_size,
        configured_threshold=0.05,
        practical_threshold=0.10,
        summary_score=max((c.effect_size for c in checks), default=0.0),
        severity=SeverityLevel.MEDIUM if detected else SeverityLevel.NONE,
        explanation="Synthetic diagnostic data drift report",
        checks=checks,
    )


def _pred_drift_report(
    detected: bool,
    *,
    sample_size: int = 200,
    p_value: float | None = None,
    effect_size: float | None = None,
    batch_id: str = "b_diag",
) -> DetectorReport:
    sufficient = sample_size >= 30
    eff = effect_size if effect_size is not None else (0.32 if detected else 0.02)
    pval = p_value if p_value is not None else (1e-7 if detected else 0.78)
    effective_det = bool(detected and sufficient)
    chk = SignalCheckResult(
        detector_name="prediction_drift_detector",
        signal_name="prediction_probability_distribution",
        statistical_method="kolmogorov_smirnov_2samp",
        test_statistic=eff,
        p_value=pval,
        effect_size=eff,
        configured_threshold=0.05,
        practical_threshold=0.10,
        sample_size=sample_size,
        reference_sample_size=1000,
        statistically_significant=pval < 0.05,
        practically_significant=eff >= 0.10,
        detected=effective_det,
        status=("detected" if effective_det else "ok") if sufficient else "insufficient_samples",
        severity=SeverityLevel.HIGH if effective_det else SeverityLevel.NONE,
    )
    return DetectorReport(
        detector_name="prediction_drift_detector",
        signal_type=SignalType.PREDICTION_DRIFT,
        batch_id=batch_id,
        detected=effective_det,
        status=("detected" if effective_det else "ok") if sufficient else "insufficient_samples",
        sample_size=sample_size,
        configured_threshold=0.05,
        practical_threshold=0.10,
        summary_score=eff,
        severity=SeverityLevel.HIGH if effective_det else SeverityLevel.NONE,
        explanation="Synthetic diagnostic prediction drift report",
        checks=[chk],
    )


def _quality_report(
    detected: bool,
    *,
    sample_size: int = 200,
    severity: SeverityLevel = SeverityLevel.MEDIUM,
    batch_id: str = "b_diag",
    checks: list[SignalCheckResult] | None = None,
) -> DetectorReport:
    sufficient = sample_size >= 30
    if checks is None and detected:
        checks = [
            SignalCheckResult(
                detector_name="data_quality_monitor",
                signal_name="missing_rate_spike",
                statistical_method="missing_ratio_check",
                test_statistic=0.18,
                effect_size=0.18,
                sample_size=sample_size,
                practically_significant=True,
                detected=True,
                status="detected",
                severity=severity,
                explanation="Elevated missing values in TotalCharges and Contract",
                metadata={"nonzero_missing_counts": {"TotalCharges": 24, "Contract": 12}},
            ),
            SignalCheckResult(
                detector_name="data_quality_monitor",
                signal_name="out_of_range_values",
                statistical_method="numeric_bounds_check",
                test_statistic=6.0,
                effect_size=0.03,
                sample_size=sample_size,
                practically_significant=True,
                detected=True,
                status="detected",
                severity=SeverityLevel.MEDIUM,
                explanation="Out-of-range tenure values detected.",
                metadata={"range_violations_by_column": {"tenure": 6}},
            ),
        ]
    effective_det = bool(detected and sufficient)
    status = ("detected" if effective_det else "ok") if (sufficient or detected) else "insufficient_samples"
    return DetectorReport(
        detector_name="data_quality_monitor",
        signal_type=SignalType.DATA_QUALITY,
        batch_id=batch_id,
        detected=effective_det,
        status=status,
        sample_size=sample_size,
        summary_score=0.18 if detected else 0.0,
        severity=severity if effective_det else SeverityLevel.NONE,
        explanation="Synthetic diagnostic data quality report",
        checks=checks or [],
    )


def _binary_perf_fixture(
    cm: list[list[int]],
    drops: dict[str, float],
    *,
    coverage: float = 1.0,
    total_preds: int = 200,
    batch_id: str = "b_diag",
) -> tuple[LabelAvailabilityReport, DetectorReport]:
    n_labeled = sum(sum(r) for r in cm)
    n_pending = max(0, total_preds - n_labeled)
    avail = LabelAvailabilityReport(
        total_predictions=total_preds,
        labels_received=n_labeled,
        pending_labels=n_pending,
        label_coverage_ratio=coverage,
        label_coverage_pct=coverage * 100.0,
        duplicate_labels=0,
        invalid_labels=0,
        unknown_event_ids=0,
        total_label_attempts=n_labeled,
        average_delay_seconds=45.0 if n_labeled > 0 else None,
        median_delay_seconds=40.0 if n_labeled > 0 else None,
        coverage_threshold=0.20,
        coverage_sufficient=coverage >= 0.20 and n_labeled > 0,
        explanation=f"coverage={coverage:.2f}",
    )

    tn, fp = cm[0]
    fn, tp = cm[1]
    acc = (tp + tn) / max(1, n_labeled)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2 * tp) / max(1, 2 * tp + fp + fn)
    curr_map = {"accuracy": acc, "precision": prec, "recall": rec, "f1_score": f1}
    base_map = {k: curr_map[k] + drops.get(k, 0.0) for k in curr_map}

    checks = []
    degraded = []
    for metric_name in ("accuracy", "precision", "recall", "f1_score"):
        d = drops.get(metric_name, 0.0)
        det = d >= 0.05
        if det:
            degraded.append(metric_name)
        checks.append(
            SignalCheckResult(
                detector_name="delayed_label_performance_monitor",
                signal_name=f"{metric_name}_change",
                statistical_method="window_performance_delta",
                test_statistic=d,
                effect_size=max(0.0, d),
                configured_threshold=0.05,
                sample_size=n_labeled,
                practically_significant=det,
                detected=det,
                status="detected" if det else "ok",
                severity=SeverityLevel.MEDIUM if det else SeverityLevel.NONE,
                metadata={"baseline_value": base_map[metric_name], "current_value": curr_map[metric_name]},
            )
        )

    p_metrics = PerformanceMetricsResult(
        sample_count=n_labeled,
        pending_excluded_count=n_pending,
        accuracy=acc,
        precision=prec,
        recall=rec,
        f1_score=f1,
        roc_auc=0.72,
        confusion_matrix=cm,
        class_labels=[0, 1],
        is_binary=True,
        single_class_window=(tn + fp == 0 or fn + tp == 0),
        sufficient_samples=n_labeled >= 30,
        min_sample_size=30,
    )
    sufficient_perf = avail.coverage_sufficient and n_labeled >= 30
    perf_detected = bool(degraded and sufficient_perf)
    p_report = DetectorReport(
        detector_name="delayed_label_performance_monitor",
        signal_type=SignalType.MODEL_PERFORMANCE,
        batch_id=batch_id,
        detected=perf_detected,
        status=("detected" if perf_detected else "ok") if sufficient_perf else "insufficient_samples",
        sample_size=n_labeled,
        configured_threshold=0.05,
        summary_score=max(drops.values(), default=0.0),
        severity=SeverityLevel.MEDIUM if perf_detected else SeverityLevel.NONE,
        explanation="Synthetic diagnostic performance report",
        checks=checks,
        metadata={
            "label_coverage": coverage,
            "pending_labels": n_pending,
            "current_metrics": p_metrics.to_dict(),
            "baseline_metrics": base_map,
        },
    )
    return avail, p_report


def _new_engine(warning_persistence: int = 1) -> AlertEscalationEngine:
    cfg = AlertingConfig(
        persistence_windows_for_warning=warning_persistence,
        recovery_windows_required=2,
        min_labeled_samples_for_performance=30,
        min_class_samples_for_performance=5,
        bootstrap_resamples=250,
    )
    history = AlertHistoryStore(db_path=":memory:")
    return AlertEscalationEngine(config=cfg, history_store=history)


def _assert_no_unsupported_causality(testcase: unittest.TestCase, text: str) -> None:
    lowered = text.lower()
    for forbidden in ("definitely caused", "caused model failure", "proved root cause", "guarantees root cause"):
        testcase.assertNotIn(forbidden, lowered)


class TestPhase7DiagnosticIntelligence(unittest.TestCase):
    """Tests all 15 Phase 7 diagnostic validation scenarios."""

    def test_01_data_drift_sufficient_evidence_ranks_numerical_and_categorical_features(self) -> None:
        engine = _new_engine()
        dd = _data_drift_report(
            [
                _make_feature_check(
                    "MonthlyCharges",
                    method="kolmogorov_smirnov_2samp",
                    p_value=1e-12,
                    effect_size=0.18,
                    test_statistic=0.18,
                    metadata={"reference_mean": 64.0, "incoming_mean": 78.5, "reference_std": 28.0, "incoming_std": 30.0},
                ),
                _make_feature_check(
                    "Contract",
                    method="chi_square_contingency",
                    p_value=1e-6,
                    effect_size=0.45,
                    test_statistic=68.2,
                    metadata={"top_shifted_categories": [{"category": "Month-to-month", "reference_rate": 0.55, "incoming_rate": 0.85}]},
                ),
                _make_feature_check(
                    "tenure",
                    method="kolmogorov_smirnov_2samp",
                    p_value=0.60,
                    effect_size=0.04,
                    test_statistic=0.04,
                ),
            ]
        )
        avail, perf = _binary_perf_fixture(
            [[130, 10], [10, 50]],
            {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1_score": 0.0},
        )
        alert = engine.evaluate_window(
            batch_id="b_01",
            data_drift_report=dd,
            prediction_drift_report=_pred_drift_report(False),
            data_quality_report=_quality_report(False),
            availability_report=avail,
            performance_report=perf,
        )
        self.assertEqual(alert.status, AlertStatus.WARNING)
        rep = alert.diagnostic_report
        self.assertIsNotNone(rep)
        self.assertEqual(rep.evidence_quality, EvidenceQualityLevel.STRONG.value)
        self.assertEqual(rep.primary_contributing_signal, "data_drift")
        self.assertEqual(len(rep.affected_features), 2)
        self.assertEqual(rep.affected_features[0].feature_name, "Contract")
        self.assertEqual(rep.affected_features[0].feature_type, "categorical")
        self.assertEqual(rep.affected_features[1].feature_name, "MonthlyCharges")
        self.assertEqual(rep.affected_features[1].feature_type, "numerical")
        self.assertIsNotNone(rep.affected_features[0].test_statistic)
        self.assertIsNotNone(rep.affected_features[0].fdr_q_value)
        self.assertEqual(rep.affected_features[0].reference_sample_size, 1000)

    def test_02_scenario_a_data_drift_without_labels_does_not_claim_degradation(self) -> None:
        engine = _new_engine()
        dd = _data_drift_report(
            [
                _make_feature_check("tenure", p_value=1e-7, effect_size=0.38, test_statistic=0.38),
                _make_feature_check("MonthlyCharges", p_value=1e-5, effect_size=0.30, test_statistic=0.30),
            ]
        )
        avail, perf = _binary_perf_fixture(
            [[0, 0], [0, 0]],
            {},
            coverage=0.0,
            total_preds=200,
        )
        alert = engine.evaluate_window(
            batch_id="b_02",
            data_drift_report=dd,
            prediction_drift_report=_pred_drift_report(False),
            data_quality_report=_quality_report(False),
            availability_report=avail,
            performance_report=perf,
        )
        self.assertEqual(alert.status, AlertStatus.WARNING)
        rep = alert.diagnostic_report
        self.assertIsNotNone(rep)
        self.assertIn("cannot yet be confirmed", rep.primary_diagnosis.lower())
        self.assertFalse(rep.requires_retraining_review)
        _assert_no_unsupported_causality(self, rep.primary_diagnosis)

    def test_03_scenario_e_prediction_drift_without_data_drift_avoids_assuming_input_shift(self) -> None:
        engine = _new_engine()
        dd = _data_drift_report(
            [
                _make_feature_check("tenure", p_value=0.72, effect_size=0.03),
                _make_feature_check("MonthlyCharges", p_value=0.65, effect_size=0.04),
            ]
        )
        avail, perf = _binary_perf_fixture(
            [[130, 10], [10, 50]],
            {},
            coverage=1.0,
            total_preds=200,
        )
        alert = engine.evaluate_window(
            batch_id="b_03",
            data_drift_report=dd,
            prediction_drift_report=_pred_drift_report(True),
            data_quality_report=_quality_report(False),
            availability_report=avail,
            performance_report=perf,
        )
        self.assertEqual(alert.status, AlertStatus.WARNING)
        rep = alert.diagnostic_report
        self.assertIsNotNone(rep)
        self.assertEqual(rep.primary_contributing_signal, "prediction_drift")
        possible_blob = " ".join(rep.root_cause.possible_explanations).lower()
        self.assertIn("without broad bh-fdr input feature drift", possible_blob)
        self.assertIn("avoid assuming", possible_blob)

    def test_04_scenario_d_data_quality_isolates_affected_columns_distinct_from_model_degradation(self) -> None:
        engine = _new_engine()
        dd = _data_drift_report([_make_feature_check("tenure", p_value=0.80, effect_size=0.02)])
        dq = _quality_report(True, severity=SeverityLevel.HIGH)
        avail, perf = _binary_perf_fixture([[130, 10], [10, 50]], {}, coverage=1.0, total_preds=200)
        alert = engine.evaluate_window(
            batch_id="b_04",
            data_drift_report=dd,
            prediction_drift_report=_pred_drift_report(False),
            data_quality_report=dq,
            availability_report=avail,
            performance_report=perf,
        )
        self.assertEqual(alert.status, AlertStatus.WARNING)
        rep = alert.diagnostic_report
        self.assertIsNotNone(rep)
        self.assertEqual(rep.primary_contributing_signal, "data_quality")
        self.assertIn("TotalCharges", rep.affected_quality_columns["affected_columns"])
        self.assertIn("Contract", rep.affected_quality_columns["affected_columns"])
        confirmed_blob = " ".join(rep.root_cause.confirmed_facts).lower()
        self.assertIn("distinct from model concept drift", confirmed_blob)
        self.assertFalse(rep.requires_retraining_review)

    def test_05_scenario_b_performance_degradation_with_sufficient_labels_is_critical_and_non_causal(self) -> None:
        engine = _new_engine()
        dd = _data_drift_report(
            [
                _make_feature_check("Contract", method="chi_square_contingency", p_value=1e-7, effect_size=0.35),
                _make_feature_check("tenure", p_value=1e-5, effect_size=0.25),
            ]
        )
        avail, perf = _binary_perf_fixture(
            [[90, 50], [35, 25]],
            {"accuracy": 0.25, "precision": 0.30, "recall": 0.35, "f1_score": 0.32},
            coverage=1.0,
            total_preds=200,
        )
        alert = engine.evaluate_window(
            batch_id="b_05",
            data_drift_report=dd,
            prediction_drift_report=_pred_drift_report(True),
            data_quality_report=_quality_report(False),
            availability_report=avail,
            performance_report=perf,
        )
        self.assertEqual(alert.status, AlertStatus.CRITICAL)
        rep = alert.diagnostic_report
        self.assertIsNotNone(rep)
        self.assertEqual(rep.evidence_quality, EvidenceQualityLevel.STRONG.value)
        self.assertEqual(rep.primary_contributing_signal, "model_performance")
        self.assertTrue(rep.requires_retraining_review)
        self.assertIn("degraded_metrics", rep.performance_summary)
        self.assertGreater(len(rep.performance_summary["degraded_metrics"]), 0)
        self.assertIn("bootstrap_cis", rep.performance_summary)
        _assert_no_unsupported_causality(self, rep.primary_diagnosis)
        for rec in rep.recommendations:
            _assert_no_unsupported_causality(self, f"{rec.recommendation} {rec.reason}")

    def test_06_scenario_c_performance_degradation_with_insufficient_labels_guards_claims(self) -> None:
        engine = _new_engine()
        dd = _data_drift_report([_make_feature_check("tenure", p_value=0.75, effect_size=0.03)])
        avail, perf = _binary_perf_fixture(
            [[8, 6], [4, 2]],
            {"accuracy": 0.25, "recall": 0.35, "f1_score": 0.30},
            coverage=0.10,
            total_preds=200,
        )
        alert = engine.evaluate_window(
            batch_id="b_06",
            data_drift_report=dd,
            prediction_drift_report=_pred_drift_report(False),
            data_quality_report=_quality_report(False),
            availability_report=avail,
            performance_report=perf,
        )
        self.assertEqual(alert.status, AlertStatus.INSUFFICIENT_EVIDENCE)
        rep = alert.diagnostic_report
        self.assertIsNotNone(rep)
        self.assertEqual(rep.evidence_quality, EvidenceQualityLevel.INSUFFICIENT.value)
        self.assertEqual(rep.label_availability["pending_label_count"], 180)
        self.assertLess(rep.label_availability["label_coverage_ratio"], 0.20)
        self.assertFalse(rep.requires_retraining_review)

    def test_07_multiple_simultaneous_signals_assign_primary_and_secondary_roles(self) -> None:
        engine = _new_engine()
        dd = _data_drift_report(
            [
                _make_feature_check("MonthlyCharges", p_value=1e-6, effect_size=0.33),
                _make_feature_check("tenure", p_value=1e-4, effect_size=0.22),
            ]
        )
        dq = _quality_report(True, severity=SeverityLevel.MEDIUM)
        avail, perf = _binary_perf_fixture(
            [[85, 55], [35, 25]],
            {"accuracy": 0.25, "recall": 0.32, "f1_score": 0.30},
            coverage=1.0,
            total_preds=200,
        )
        alert = engine.evaluate_window(
            batch_id="b_07",
            data_drift_report=dd,
            prediction_drift_report=_pred_drift_report(True),
            data_quality_report=dq,
            availability_report=avail,
            performance_report=perf,
        )
        rep = alert.diagnostic_report
        self.assertIsNotNone(rep)
        self.assertEqual(rep.primary_contributing_signal, "model_performance")
        self.assertIn("data_drift", rep.secondary_contributing_signals)
        self.assertIn("prediction_drift", rep.secondary_contributing_signals)
        self.assertIn("data_quality", rep.secondary_contributing_signals)
        roles = {c.signal_name: c.role for c in rep.contributing_signals}
        self.assertEqual(roles["model_performance"], "primary")
        self.assertEqual(roles["data_drift"], "secondary")

    def test_08_borderline_statistical_evidence_reports_weak_or_borderline_quality(self) -> None:
        engine = _new_engine()
        # Only 1 of 4 features barely crosses raw p<0.05 with weak effect -> BH-FDR suppresses it
        dd = _data_drift_report(
            [
                _make_feature_check("feat_0", p_value=0.04, effect_size=0.11),
                _make_feature_check("feat_1", p_value=0.55, effect_size=0.03),
                _make_feature_check("feat_2", p_value=0.62, effect_size=0.02),
                _make_feature_check("feat_3", p_value=0.71, effect_size=0.01),
            ]
        )
        avail, perf = _binary_perf_fixture([[130, 10], [10, 50]], {}, coverage=1.0, total_preds=200)
        alert = engine.evaluate_window(
            batch_id="b_08",
            data_drift_report=dd,
            prediction_drift_report=_pred_drift_report(False),
            data_quality_report=_quality_report(False),
            availability_report=avail,
            performance_report=perf,
        )
        self.assertEqual(alert.status, AlertStatus.NORMAL)
        rep = alert.diagnostic_report
        self.assertIsNotNone(rep)
        self.assertEqual(rep.evidence_quality, EvidenceQualityLevel.WEAK_OR_BORDERLINE.value)
        self.assertGreater(len(rep.diagnostic_limitations), 0)

    def test_09_small_sample_sizes_produce_insufficient_evidence(self) -> None:
        engine = _new_engine()
        dd = _data_drift_report([_make_feature_check("tenure", p_value=0.001, effect_size=0.50, sample_size=12)], sample_size=12)
        avail, perf = _binary_perf_fixture([[6, 2], [2, 2]], {"accuracy": 0.25}, coverage=1.0, total_preds=12)
        alert = engine.evaluate_window(
            batch_id="b_09",
            data_drift_report=dd,
            prediction_drift_report=_pred_drift_report(True, sample_size=12),
            data_quality_report=_quality_report(False, sample_size=12),
            availability_report=avail,
            performance_report=perf,
        )
        self.assertEqual(alert.status, AlertStatus.INSUFFICIENT_EVIDENCE)
        rep = alert.diagnostic_report
        self.assertIsNotNone(rep)
        self.assertEqual(rep.evidence_quality, EvidenceQualityLevel.INSUFFICIENT.value)
        self.assertFalse(rep.requires_retraining_review)

    def test_10_multiclass_diagnostic_behavior_tracks_all_class_counts(self) -> None:
        engine = _new_engine()
        cm = [
            [40, 20, 5],
            [15, 25, 15],
            [5, 15, 20],
        ]
        n_labeled = 160
        p_metrics = PerformanceMetricsResult(
            sample_count=n_labeled,
            pending_excluded_count=0,
            accuracy=0.53125,
            precision=0.53,
            recall=0.52,
            f1_score=0.52,
            roc_auc=0.71,
            confusion_matrix=cm,
            class_labels=[0, 1, 2],
            is_binary=False,
            single_class_window=False,
            sufficient_samples=True,
            min_sample_size=30,
        )
        checks = [
            SignalCheckResult(
                detector_name="delayed_label_performance_monitor",
                signal_name="accuracy_change",
                statistical_method="window_performance_delta",
                test_statistic=0.25,
                effect_size=0.25,
                configured_threshold=0.05,
                sample_size=n_labeled,
                practically_significant=True,
                detected=True,
                status="detected",
                severity=SeverityLevel.HIGH,
                metadata={"baseline_value": 0.78, "current_value": 0.53125},
            ),
            SignalCheckResult(
                detector_name="delayed_label_performance_monitor",
                signal_name="f1_score_change",
                statistical_method="window_performance_delta",
                test_statistic=0.24,
                effect_size=0.24,
                configured_threshold=0.05,
                sample_size=n_labeled,
                practically_significant=True,
                detected=True,
                status="detected",
                severity=SeverityLevel.HIGH,
                metadata={"baseline_value": 0.76, "current_value": 0.52},
            ),
        ]
        perf = DetectorReport(
            detector_name="delayed_label_performance_monitor",
            signal_type=SignalType.MODEL_PERFORMANCE,
            batch_id="b_10",
            detected=True,
            status="detected",
            sample_size=n_labeled,
            configured_threshold=0.05,
            summary_score=0.25,
            severity=SeverityLevel.HIGH,
            explanation="Multiclass degradation fixture",
            checks=checks,
            metadata={
                "label_coverage": 1.0,
                "pending_labels": 0,
                "current_metrics": p_metrics.to_dict(),
                "baseline_metrics": {"accuracy": 0.78, "precision": 0.77, "recall": 0.76, "f1_score": 0.76},
            },
        )
        avail = LabelAvailabilityReport(
            total_predictions=n_labeled,
            labels_received=n_labeled,
            pending_labels=0,
            label_coverage_ratio=1.0,
            label_coverage_pct=100.0,
            duplicate_labels=0,
            invalid_labels=0,
            unknown_event_ids=0,
            total_label_attempts=n_labeled,
            average_delay_seconds=10.0,
            median_delay_seconds=10.0,
            coverage_threshold=0.20,
            coverage_sufficient=True,
            explanation="full multiclass labels",
        )
        alert = engine.evaluate_window(
            batch_id="b_10",
            data_drift_report=_data_drift_report([_make_feature_check("tenure", p_value=0.5, effect_size=0.03)], sample_size=n_labeled),
            prediction_drift_report=_pred_drift_report(False, sample_size=n_labeled),
            data_quality_report=_quality_report(False, sample_size=n_labeled),
            availability_report=avail,
            performance_report=perf,
        )
        self.assertEqual(alert.status, AlertStatus.CRITICAL)
        rep = alert.diagnostic_report
        self.assertIsNotNone(rep)
        self.assertIn("class_counts", rep.performance_summary)
        self.assertEqual(rep.performance_summary["class_counts"], [65, 55, 40])
        degraded_names = [m["metric"] for m in rep.performance_summary["degraded_metrics"]]
        self.assertIn("accuracy", degraded_names)

    def test_11_missing_optional_evidence_is_handled_gracefully(self) -> None:
        engine = _new_engine()
        dd = _data_drift_report(
            [
                _make_feature_check("MonthlyCharges", p_value=1e-6, effect_size=0.35),
                _make_feature_check("Contract", method="chi_square_contingency", p_value=1e-5, effect_size=0.30),
            ]
        )
        alert = engine.evaluate_window(
            batch_id="b_11",
            data_drift_report=dd,
            prediction_drift_report=_pred_drift_report(False),
            data_quality_report=None,
            availability_report=None,
            performance_report=None,
        )
        self.assertEqual(alert.status, AlertStatus.WARNING)
        rep = alert.diagnostic_report
        self.assertIsNotNone(rep)
        self.assertIsInstance(rep.recommendations, list)
        self.assertGreater(len(rep.recommendations), 0)
        self.assertGreater(len(rep.diagnostic_limitations), 0)

    def test_12_recommendation_correctness_non_destructive_and_evidence_grounded(self) -> None:
        engine = _new_engine()
        dd = _data_drift_report(
            [
                _make_feature_check("MonthlyCharges", method="kolmogorov_smirnov_2samp", p_value=1e-6, effect_size=0.40),
                _make_feature_check("Contract", method="chi_square_contingency", p_value=1e-5, effect_size=0.35),
            ]
        )
        avail, perf = _binary_perf_fixture(
            [[80, 60], [35, 25]],
            {"accuracy": 0.25, "recall": 0.35, "f1_score": 0.30},
            coverage=1.0,
            total_preds=200,
        )
        alert = engine.evaluate_window(
            batch_id="b_12",
            data_drift_report=dd,
            prediction_drift_report=_pred_drift_report(True),
            data_quality_report=_quality_report(True),
            availability_report=avail,
            performance_report=perf,
        )
        self.assertGreater(len(alert.structured_recommendations), 0)
        for item in alert.structured_recommendations:
            self.assertIsInstance(item, RecommendationItem)
            self.assertTrue(item.recommendation.strip())
            self.assertTrue(item.reason.strip())
            self.assertTrue(item.supporting_signal.strip())
            self.assertIn(item.priority, {"high", "medium", "low"})
            self.assertTrue(item.next_investigation_step.strip())
            lower = item.recommendation.lower()
            self.assertNotIn("automatically retrain", lower)
            self.assertNotIn("auto-deploy", lower)

    def test_13_unsupported_causal_claims_are_never_generated(self) -> None:
        engine = _new_engine()
        dd = _data_drift_report([_make_feature_check("MonthlyCharges", p_value=1e-8, effect_size=0.45)])
        avail, perf = _binary_perf_fixture(
            [[80, 60], [38, 22]],
            {"accuracy": 0.28, "recall": 0.38, "f1_score": 0.35},
            coverage=1.0,
            total_preds=200,
        )
        alert = engine.evaluate_window(
            batch_id="b_13",
            data_drift_report=dd,
            prediction_drift_report=_pred_drift_report(True),
            data_quality_report=_quality_report(False),
            availability_report=avail,
            performance_report=perf,
        )
        rep = alert.diagnostic_report
        self.assertIsNotNone(rep)
        blob = " ".join(
            [rep.primary_diagnosis, rep.evidence_quality_reason]
            + [c.summary for c in rep.contributing_signals]
            + [r.recommendation + " " + r.reason for r in rep.recommendations]
        )
        _assert_no_unsupported_causality(self, blob)

    def test_14_normal_alert_has_no_primary_contributor_and_low_priority_recommendations(self) -> None:
        engine = _new_engine()
        dd = _data_drift_report([_make_feature_check("tenure", p_value=0.70, effect_size=0.02)])
        avail, perf = _binary_perf_fixture([[130, 10], [10, 50]], {}, coverage=1.0, total_preds=200)
        alert = engine.evaluate_window(
            batch_id="b_14",
            data_drift_report=dd,
            prediction_drift_report=_pred_drift_report(False),
            data_quality_report=_quality_report(False),
            availability_report=avail,
            performance_report=perf,
        )
        self.assertEqual(alert.status, AlertStatus.NORMAL)
        self.assertEqual(alert.severity, AlertSeverity.NONE)
        rep = alert.diagnostic_report
        self.assertIsNotNone(rep)
        self.assertIsNone(rep.primary_contributing_signal)
        self.assertEqual(rep.secondary_contributing_signals, [])
        self.assertEqual(rep.evidence_quality, EvidenceQualityLevel.STRONG.value)
        self.assertFalse(rep.requires_retraining_review)
        self.assertTrue(all(r.priority == "low" for r in rep.recommendations))

    def test_15_insufficient_evidence_alert_reports_insufficient_quality_and_limitations(self) -> None:
        engine = _new_engine()
        dd = _data_drift_report([_make_feature_check("tenure", p_value=0.45, effect_size=0.05)])
        avail, perf = _binary_perf_fixture(
            [[2, 1], [1, 1]],
            {"accuracy": 0.25},
            coverage=0.025,
            total_preds=200,
        )
        alert = engine.evaluate_window(
            batch_id="b_15",
            data_drift_report=dd,
            prediction_drift_report=_pred_drift_report(False),
            data_quality_report=_quality_report(False),
            availability_report=avail,
            performance_report=perf,
        )
        self.assertEqual(alert.status, AlertStatus.INSUFFICIENT_EVIDENCE)
        rep = alert.diagnostic_report
        self.assertIsNotNone(rep)
        self.assertEqual(rep.evidence_quality, EvidenceQualityLevel.INSUFFICIENT.value)
        self.assertGreater(len(rep.diagnostic_limitations), 0)
        self.assertFalse(rep.requires_retraining_review)
        serialized = alert.to_dict()
        self.assertIn("diagnostic_report", serialized)
        self.assertIn("structured_recommendations", serialized)


if __name__ == "__main__":
    unittest.main()
