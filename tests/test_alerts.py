"""Comprehensive unit tests for Phase 6 label-aware multi-signal alert escalation."""

from __future__ import annotations

from pathlib import Path
import sqlite3
import tempfile
import unittest

from src.alerts import (
    AlertEscalationEngine,
    AlertHistoryStore,
    AlertResult,
    AlertSeverity,
    AlertStatus,
    SignalAggregator,
    benjamini_hochberg_adjust,
    bootstrap_confusion_matrix_cis,
)
from src.core import AlertingConfig, AlertLevel, SeverityLevel, SignalType
from src.labels import LabelAvailabilityReport, PerformanceMetricsResult
from src.monitoring import DetectorReport, SignalCheckResult


def _dd_report(
    p_values: list[float],
    effect_sizes: list[float],
    sample_size: int = 200,
    batch_id: str = "b1",
) -> DetectorReport:
    checks = []
    any_detected = False
    for idx, (pval, eff) in enumerate(zip(p_values, effect_sizes)):
        det = pval < 0.05 and eff >= 0.10
        if det:
            any_detected = True
        checks.append(
            SignalCheckResult(
                detector_name="data_drift_detector",
                signal_name=f"feat_{idx}",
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
                detected=det,
                status="detected" if det else "ok",
                severity=SeverityLevel.MEDIUM if det else SeverityLevel.NONE,
                metadata={"reference_mean": 10.0, "incoming_mean": 10.0 + eff * 20.0},
            )
        )
    return DetectorReport(
        detector_name="data_drift_detector",
        signal_type=SignalType.DATA_DRIFT,
        batch_id=batch_id,
        detected=any_detected,
        status="detected" if any_detected else "ok",
        sample_size=sample_size,
        configured_threshold=0.05,
        practical_threshold=0.10,
        summary_score=0.1 if any_detected else 0.0,
        severity=SeverityLevel.MEDIUM if any_detected else SeverityLevel.NONE,
        explanation="Synthetic data drift fixture",
        checks=checks,
    )


def _pd_report(detected: bool, sample_size: int = 200, batch_id: str = "b1") -> DetectorReport:
    chk = SignalCheckResult(
        detector_name="prediction_drift_detector",
        signal_name="prediction_probability_distribution",
        statistical_method="kolmogorov_smirnov_2samp",
        test_statistic=0.35 if detected else 0.03,
        p_value=1e-8 if detected else 0.70,
        effect_size=0.35 if detected else 0.03,
        sample_size=sample_size,
        statistically_significant=detected,
        practically_significant=detected,
        detected=detected,
        status="detected" if detected else "ok",
        severity=SeverityLevel.HIGH if detected else SeverityLevel.NONE,
    )
    return DetectorReport(
        detector_name="prediction_drift_detector",
        signal_type=SignalType.PREDICTION_DRIFT,
        batch_id=batch_id,
        detected=detected,
        status="detected" if detected else "ok",
        sample_size=sample_size,
        summary_score=0.35 if detected else 0.03,
        severity=SeverityLevel.HIGH if detected else SeverityLevel.NONE,
        explanation="Synthetic prediction drift fixture",
        checks=[chk],
    )


def _dq_report(detected: bool, severity: SeverityLevel = SeverityLevel.NONE, sample_size: int = 200) -> DetectorReport:
    checks = []
    if detected:
        checks.append(
            SignalCheckResult(
                detector_name="data_quality_monitor",
                signal_name="unexpected_categories",
                statistical_method="categorical_domain_check",
                test_statistic=10.0,
                effect_size=0.05,
                sample_size=sample_size,
                practically_significant=True,
                detected=True,
                status="detected",
                severity=severity,
                explanation="Detected 10 unexpected category values.",
            )
        )
    return DetectorReport(
        detector_name="data_quality_monitor",
        signal_type=SignalType.DATA_QUALITY,
        batch_id="b1",
        detected=detected,
        status="detected" if detected else "ok",
        sample_size=sample_size,
        summary_score=0.05 if detected else 0.0,
        severity=severity,
        explanation="Data quality fixture",
        checks=checks,
    )


def _make_perf_fixture(
    cm: list[list[int]],
    drops: dict[str, float],
    coverage: float = 1.0,
    total_preds: int = 200,
) -> tuple[LabelAvailabilityReport, DetectorReport, PerformanceMetricsResult]:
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
        average_delay_seconds=30.0 if n_labeled > 0 else None,
        median_delay_seconds=30.0 if n_labeled > 0 else None,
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
    degraded_names = []
    for k in ("accuracy", "precision", "recall", "f1_score"):
        d = drops.get(k, 0.0)
        det = d >= 0.05
        if det:
            degraded_names.append(k)
        checks.append(
            SignalCheckResult(
                detector_name="delayed_label_performance_monitor",
                signal_name=f"{k}_change",
                statistical_method="window_performance_delta",
                test_statistic=d,
                effect_size=max(0.0, d),
                configured_threshold=0.05,
                sample_size=n_labeled,
                practically_significant=det,
                detected=det,
                status="detected" if det else "ok",
                severity=SeverityLevel.MEDIUM if det else SeverityLevel.NONE,
                metadata={"baseline_value": base_map[k], "current_value": curr_map[k]},
            )
        )

    p_metrics = PerformanceMetricsResult(
        sample_count=n_labeled,
        pending_excluded_count=n_pending,
        accuracy=acc,
        precision=prec,
        recall=rec,
        f1_score=f1,
        roc_auc=0.80,
        confusion_matrix=cm,
        class_labels=[0, 1],
        is_binary=True,
        single_class_window=(tn + fp == 0 or fn + tp == 0),
        sufficient_samples=n_labeled >= 30,
        min_sample_size=30,
    )

    p_report = DetectorReport(
        detector_name="delayed_label_performance_monitor",
        signal_type=SignalType.MODEL_PERFORMANCE,
        batch_id="b1",
        detected=len(degraded_names) > 0 and avail.coverage_sufficient and n_labeled >= 30,
        status="detected" if degraded_names and avail.coverage_sufficient and n_labeled >= 30 else "ok",
        sample_size=n_labeled,
        configured_threshold=0.05,
        summary_score=max(drops.values(), default=0.0),
        severity=SeverityLevel.MEDIUM if degraded_names else SeverityLevel.NONE,
        explanation="Synthetic performance report",
        checks=checks,
        metadata={
            "label_coverage": coverage,
            "pending_labels": n_pending,
            "current_metrics": p_metrics.to_dict(),
            "baseline_metrics": base_map,
        },
    )
    return avail, p_report, p_metrics


class TestStatisticalReliability(unittest.TestCase):
    """Tests for BH-FDR and bootstrap CI filtering in SignalAggregator."""

    def test_bh_fdr_filters_single_weak_feature_hit(self) -> None:
        q_vals = benjamini_hochberg_adjust([0.04, 0.50, 0.70, 0.80, 0.90])
        self.assertGreater(q_vals[0], 0.05)

        dd = _dd_report(p_values=[0.04, 0.50, 0.70, 0.80, 0.90], effect_sizes=[0.11, 0.02, 0.01, 0.02, 0.01])
        self.assertTrue(dd.detected)  # raw Phase 4 report preserved untouched

        agg = SignalAggregator(AlertingConfig(fdr_alpha=0.05))
        bundle = agg.aggregate(batch_id="fdr_test", data_drift_report=dd)
        self.assertTrue(bundle.signals["data_drift"].raw_detected)
        self.assertFalse(bundle.signals["data_drift"].adjusted_detected)
        self.assertEqual(len(bundle.signals["data_drift"].suppressed_checks), 1)

    def test_bootstrap_ci_suppresses_noisy_single_recall_fluctuation(self) -> None:
        # 58 positives, recall = 26/58 = 0.4483 vs baseline = 0.5027 (drop 0.0544 inside CI)
        cm = [[130, 12], [32, 26]]
        cis = bootstrap_confusion_matrix_cis(cm, confidence_level=0.95, n_resamples=400)
        self.assertIn("recall", cis)
        self.assertGreater(cis["recall"][1], 0.5027)

        avail, prep, pmet = _make_perf_fixture(cm=cm, drops={"recall": 0.0544})
        dd_ok = _dd_report([0.6, 0.7], [0.02, 0.03])
        pd_ok = _pd_report(False)
        dq_ok = _dq_report(False)

        engine = AlertEscalationEngine()
        alert = engine.evaluate_window(
            batch_id="noisy_recall",
            data_drift_report=dd_ok,
            prediction_drift_report=pd_ok,
            data_quality_report=dq_ok,
            availability_report=avail,
            performance_report=prep,
            performance_metrics=pmet,
        )
        self.assertEqual(alert.status, AlertStatus.NORMAL)
        self.assertFalse(alert.requires_retraining_review)

    def test_multiclass_bootstrap_ci_and_class_support_and_roc_auc_safety(self) -> None:
        # 3x3 multiclass confusion matrix: accuracy=0.50, degraded strongly vs baseline=0.88
        cm_3 = [
            [12, 8, 5],
            [6, 13, 6],
            [5, 7, 13],
        ]
        cis_3 = bootstrap_confusion_matrix_cis(cm_3, confidence_level=0.95, n_resamples=400, average="weighted")
        self.assertEqual(set(cis_3.keys()), {"accuracy", "precision", "recall", "f1_score"})
        self.assertLess(cis_3["accuracy"][1], 0.85)

        avail = LabelAvailabilityReport(
            total_predictions=75,
            labels_received=75,
            pending_labels=0,
            label_coverage_ratio=1.0,
            label_coverage_pct=100.0,
            duplicate_labels=0,
            invalid_labels=0,
            unknown_event_ids=0,
            total_label_attempts=75,
            average_delay_seconds=10.0,
            median_delay_seconds=10.0,
            coverage_threshold=0.20,
            coverage_sufficient=True,
        )
        p_metrics_mc = PerformanceMetricsResult(
            sample_count=75,
            pending_excluded_count=0,
            accuracy=38.0 / 75.0,
            precision=0.51,
            recall=0.51,
            f1_score=0.51,
            roc_auc=0.70,
            confusion_matrix=cm_3,
            class_labels=["A", "B", "C"],
            is_binary=False,
            single_class_window=False,
            sufficient_samples=True,
            min_sample_size=30,
            metadata={"averaging": "weighted"},
        )
        base_mc = {"accuracy": 0.88, "precision": 0.87, "recall": 0.88, "f1_score": 0.87, "roc_auc": 0.92}
        curr_mc = {"accuracy": 38.0 / 75.0, "precision": 0.51, "recall": 0.51, "f1_score": 0.51, "roc_auc": 0.70}
        mc_checks = [
            SignalCheckResult(
                detector_name="delayed_label_performance_monitor",
                signal_name=f"{m}_change",
                statistical_method="window_performance_delta",
                test_statistic=base_mc[m] - curr_mc[m],
                effect_size=base_mc[m] - curr_mc[m],
                configured_threshold=0.05,
                sample_size=75,
                practically_significant=True,
                detected=True,
                status="detected",
                severity=SeverityLevel.HIGH,
                metadata={"baseline_value": base_mc[m], "current_value": curr_mc[m]},
            )
            for m in ("accuracy", "precision", "recall", "f1_score", "roc_auc")
        ]
        mc_report = DetectorReport(
            detector_name="delayed_label_performance_monitor",
            signal_type=SignalType.MODEL_PERFORMANCE,
            batch_id="mc_deg",
            detected=True,
            status="detected",
            sample_size=75,
            configured_threshold=0.05,
            summary_score=0.37,
            severity=SeverityLevel.HIGH,
            explanation="Multiclass drop",
            checks=mc_checks,
            metadata={"label_coverage": 1.0, "pending_labels": 0, "current_metrics": p_metrics_mc.to_dict(), "baseline_metrics": base_mc},
        )
        agg = SignalAggregator(AlertingConfig(min_class_samples_for_performance=15))
        bundle_deg = agg.aggregate(
            batch_id="mc_deg",
            availability_report=avail,
            performance_report=mc_report,
            performance_metrics=p_metrics_mc,
        )
        self.assertTrue(bundle_deg.label_evidence_sufficient)
        self.assertTrue(bundle_deg.signals["model_performance"].adjusted_detected)
        self.assertEqual(len(bundle_deg.signals["model_performance"].supporting_checks), 4)

        # Low class support on multiclass class C (count=4 < 15) must reject reliability
        cm_low_c = [[25, 1, 0], [1, 25, 0], [1, 1, 2]]
        p_metrics_low_c = PerformanceMetricsResult(
            sample_count=56,
            pending_excluded_count=0,
            accuracy=0.92,
            precision=0.92,
            recall=0.92,
            f1_score=0.92,
            roc_auc=None,
            confusion_matrix=cm_low_c,
            class_labels=["A", "B", "C"],
            is_binary=False,
            single_class_window=False,
            sufficient_samples=True,
            min_sample_size=30,
            metadata={"averaging": "weighted"},
        )
        bundle_low_c = agg.aggregate(
            batch_id="mc_low_c",
            availability_report=avail,
            performance_report=mc_report,
            performance_metrics=p_metrics_low_c,
        )
        self.assertFalse(bundle_low_c.label_evidence_sufficient)

        # ROC-AUC alone without any CI-verified confusion metric cannot trigger performance drift
        avail_ok, prep_roc_only, pmet_roc_only = _make_perf_fixture(
            cm=[[130, 10], [18, 42]], drops={"roc_auc": 0.15}
        )
        # Add roc_auc_change manually since _make_perf_fixture skips it
        prep_roc_only.checks.append(
            SignalCheckResult(
                detector_name="delayed_label_performance_monitor",
                signal_name="roc_auc_change",
                statistical_method="window_performance_delta",
                test_statistic=0.15,
                effect_size=0.15,
                configured_threshold=0.05,
                sample_size=200,
                practically_significant=True,
                detected=True,
                status="detected",
                severity=SeverityLevel.HIGH,
                metadata={"baseline_value": 0.90, "current_value": 0.75},
            )
        )
        bundle_roc = agg.aggregate(
            batch_id="roc_only",
            availability_report=avail_ok,
            performance_report=prep_roc_only,
            performance_metrics=pmet_roc_only,
        )
        self.assertFalse(bundle_roc.signals["model_performance"].adjusted_detected)

    def test_missing_availability_report_resolves_coverage_from_metrics_and_handles_none(self) -> None:
        engine = AlertEscalationEngine()
        dd_ok = _dd_report([0.6, 0.7], [0.02, 0.03])
        pd_ok = _pd_report(False)
        dq_ok = _dq_report(False)

        # performance_report metadata has label_coverage=None (created without availability_report),
        # but performance_metrics supplies exact sample_count=200, pending=0 -> must resolve 100% coverage!
        _, prep, pmet = _make_perf_fixture(cm=[[130, 10], [18, 42]], drops={})
        prep.metadata["label_coverage"] = None
        alert_resolved = engine.evaluate_window(
            batch_id="omitted_avail_with_metrics",
            data_drift_report=dd_ok,
            prediction_drift_report=pd_ok,
            data_quality_report=dq_ok,
            availability_report=None,
            performance_report=prep,
            performance_metrics=pmet,
        )
        self.assertEqual(alert_resolved.status, AlertStatus.NORMAL)

        # When both availability_report AND performance_metrics are None and metadata coverage is None,
        # coverage genuinely cannot be established -> conservative INSUFFICIENT_EVIDENCE.
        alert_unknown = engine.evaluate_window(
            batch_id="unknown_coverage",
            data_drift_report=dd_ok,
            prediction_drift_report=pd_ok,
            data_quality_report=dq_ok,
            availability_report=None,
            performance_report=prep,
            performance_metrics=None,
        )
        self.assertEqual(alert_unknown.status, AlertStatus.INSUFFICIENT_EVIDENCE)


class TestAlertEscalationEngine(unittest.TestCase):
    """Tests for label-aware multi-signal escalation, diagnostics, history, and recovery."""

    def test_missing_signals_and_insufficient_labels_prevent_false_normal(self) -> None:
        engine = AlertEscalationEngine()
        # Completely missing signals
        a_missing = engine.evaluate_window(batch_id="missing_all")
        self.assertEqual(a_missing.status, AlertStatus.INSUFFICIENT_EVIDENCE)
        self.assertTrue(len(a_missing.missing_or_insufficient_evidence) >= 1)

        # Clean unlabeled signals, but 10% label coverage (cannot confirm healthy model performance)
        avail_low, prep_low, pmet_low = _make_perf_fixture(
            cm=[[14, 1], [3, 2]], drops={"accuracy": 0.25, "f1_score": 0.30}, coverage=0.10, total_preds=200
        )
        a_low_cov = engine.evaluate_window(
            batch_id="low_cov",
            data_drift_report=_dd_report([0.6, 0.7], [0.02, 0.03]),
            prediction_drift_report=_pd_report(False),
            data_quality_report=_dq_report(False),
            availability_report=avail_low,
            performance_report=prep_low,
            performance_metrics=pmet_low,
        )
        self.assertEqual(a_low_cov.status, AlertStatus.INSUFFICIENT_EVIDENCE)
        self.assertEqual(a_low_cov.to_core_alert_result().level, AlertLevel.WATCH)

    def test_low_sample_count_and_insufficient_class_support(self) -> None:
        engine = AlertEscalationEngine(
            AlertingConfig(min_labeled_samples_for_performance=30, min_class_samples_for_performance=15)
        )
        # 40 labeled rows at 100% coverage, but only 5 positives (< 15) -> unreliable class support
        avail, prep, pmet = _make_perf_fixture(
            cm=[[35, 0], [4, 1]], drops={"recall": 0.30, "f1_score": 0.25}, coverage=1.0, total_preds=40
        )
        alert = engine.evaluate_window(
            batch_id="low_pos_support",
            data_drift_report=_dd_report([0.5, 0.6], [0.03, 0.02]),
            prediction_drift_report=_pd_report(False),
            data_quality_report=_dq_report(False),
            availability_report=avail,
            performance_report=prep,
            performance_metrics=pmet,
        )
        self.assertEqual(alert.status, AlertStatus.INSUFFICIENT_EVIDENCE)
        self.assertTrue(any("class support" in msg for msg in alert.missing_or_insufficient_evidence))

    def test_data_quality_and_label_aware_warning_to_critical_and_recovery(self) -> None:
        cfg = AlertingConfig(
            persistence_windows_for_warning=1,
            persistence_windows_for_critical=2,
            recovery_windows_required=1,
            suppress_duplicate_ongoing=True,
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "alerts.db"
            dd_ok = _dd_report([0.6, 0.7], [0.02, 0.03])
            dd_shift = _dd_report([1e-10, 1e-8], [0.40, 0.35])
            pd_ok = _pd_report(False)
            pd_shift = _pd_report(True)
            dq_ok = _dq_report(False)
            dq_bad = _dq_report(True, severity=SeverityLevel.HIGH)

            avail_healthy, prep_healthy, pmet_healthy = _make_perf_fixture(
                cm=[[130, 12], [18, 40]], drops={}
            )
            avail_deg, prep_deg, pmet_deg = _make_perf_fixture(
                cm=[[80, 60], [45, 15]],
                drops={"accuracy": 0.32, "precision": 0.40, "recall": 0.35, "f1_score": 0.38},
            )

            with AlertHistoryStore(db_path=db_path) as hist:
                engine = AlertEscalationEngine(config=cfg, history_store=hist)

                # W1: NORMAL
                a1 = engine.evaluate_window("w1", dd_ok, pd_ok, dq_ok, avail_healthy, prep_healthy, pmet_healthy)
                self.assertEqual(a1.status, AlertStatus.NORMAL)

                # W2: Data drift ONLY + healthy performance -> WARNING (NORMAL -> WARNING)
                a2 = engine.evaluate_window("w2", dd_shift, pd_ok, dq_ok, avail_healthy, prep_healthy, pmet_healthy)
                self.assertEqual(a2.status, AlertStatus.WARNING)
                self.assertEqual(a2.transition, "NORMAL -> WARNING")
                self.assertFalse(a2.requires_retraining_review)
                self.assertTrue(any("feat_0" in line for line in a2.root_cause.observed_evidence))

                # W3: Confirmed performance degradation + drift -> CRITICAL (WARNING -> CRITICAL)
                a3 = engine.evaluate_window("w3", dd_shift, pd_shift, dq_ok, avail_deg, prep_deg, pmet_deg)
                self.assertEqual(a3.status, AlertStatus.CRITICAL)
                self.assertEqual(a3.transition, "WARNING -> CRITICAL")
                self.assertTrue(a3.requires_retraining_review)
                self.assertTrue(len(a3.recommended_actions) >= 1)

                # W4: Ongoing identical CRITICAL -> duplicate suppressed flag True
                a4 = engine.evaluate_window("w4", dd_shift, pd_shift, dq_ok, avail_deg, prep_deg, pmet_deg)
                self.assertEqual(a4.status, AlertStatus.CRITICAL)
                self.assertTrue(a4.is_duplicate_ongoing)
                self.assertEqual(a4.consecutive_windows_in_state, 2)

                # W5: Recovery back to NORMAL (CRITICAL -> NORMAL)
                a5 = engine.evaluate_window("w5", dd_ok, pd_ok, dq_ok, avail_healthy, prep_healthy, pmet_healthy)
                self.assertEqual(a5.status, AlertStatus.NORMAL)
                self.assertEqual(a5.transition, "CRITICAL -> NORMAL")

                # W6: Data quality corruption -> WARNING distinguishing quality vs model
                a6 = engine.evaluate_window("w6", dd_ok, pd_ok, dq_bad, avail_healthy, prep_healthy, pmet_healthy)
                self.assertEqual(a6.status, AlertStatus.WARNING)
                self.assertIn("data_quality", a6.triggering_signals)
                self.assertTrue(any("quality" in line.lower() for line in a6.root_cause.confirmed_facts))

            # Verify alert history persisted across DB reopen
            with AlertHistoryStore(db_path=db_path) as reopened:
                all_alerts = reopened.list_alerts(include_duplicates=True)
                non_dup_alerts = reopened.list_alerts(include_duplicates=False)
                transitions = reopened.list_transitions()
                self.assertEqual(len(all_alerts), 6)
                self.assertEqual(len(non_dup_alerts), 5)
                self.assertEqual(len(transitions), 4)
                core_res = a3.to_core_alert_result()
                self.assertIsInstance(core_res, AlertResult)
                self.assertEqual(core_res.level, AlertLevel.CRITICAL)

    def test_warning_and_recovery_persistence_and_severity_non_suppression(self) -> None:
        cfg = AlertingConfig(
            persistence_windows_for_warning=2,
            persistence_windows_for_critical=3,
            recovery_windows_required=2,
            suppress_duplicate_ongoing=True,
        )
        dd_ok = _dd_report([0.6, 0.7], [0.02, 0.03])
        dd_shift = _dd_report([1e-10, 1e-8], [0.40, 0.35])
        pd_ok = _pd_report(False)
        pd_shift = _pd_report(True)
        dq_ok = _dq_report(False)
        dq_med = _dq_report(True, severity=SeverityLevel.MEDIUM)
        dq_high = _dq_report(True, severity=SeverityLevel.HIGH)
        avail_h, prep_h, pmet_h = _make_perf_fixture(cm=[[130, 12], [18, 40]], drops={})

        with AlertHistoryStore(db_path=":memory:") as hist:
            engine = AlertEscalationEngine(config=cfg, history_store=hist)

            # 1-window multi-signal drift and 1-window data_quality must NOT fire WARNING when warning persistence=2
            a1 = engine.evaluate_window("w1", dd_shift, pd_shift, dq_ok, avail_h, prep_h, pmet_h)
            self.assertEqual(a1.status, AlertStatus.NORMAL)

            a2 = engine.evaluate_window("w2", dd_shift, pd_shift, dq_ok, avail_h, prep_h, pmet_h)
            self.assertEqual(a2.status, AlertStatus.WARNING)

            # Recovery hysteresis=2: 1st clean window holds WARNING, 2nd clean window recovers to NORMAL
            a3 = engine.evaluate_window("w3", dd_ok, pd_ok, dq_ok, avail_h, prep_h, pmet_h)
            self.assertEqual(a3.status, AlertStatus.WARNING)
            self.assertEqual(a3.metadata["policy_rule"], "recovery_hysteresis_hold")

            a4 = engine.evaluate_window("w4", dd_ok, pd_ok, dq_ok, avail_h, prep_h, pmet_h)
            self.assertEqual(a4.status, AlertStatus.NORMAL)
            self.assertEqual(a4.transition, "WARNING -> NORMAL")

            # Quality persistence + severity escalation without trigger/status change must NOT be duplicate-suppressed
            cfg_no_crit = AlertingConfig(
                persistence_windows_for_warning=2,
                persistence_windows_for_critical=5,
                suppress_duplicate_ongoing=True,
            )
            with AlertHistoryStore(db_path=":memory:") as hist2:
                eng2 = AlertEscalationEngine(config=cfg_no_crit, history_store=hist2)
                q1 = eng2.evaluate_window("q1", dd_ok, pd_ok, dq_med, avail_h, prep_h, pmet_h)
                self.assertEqual(q1.status, AlertStatus.NORMAL)
                q2 = eng2.evaluate_window("q2", dd_ok, pd_ok, dq_med, avail_h, prep_h, pmet_h)
                self.assertEqual(q2.status, AlertStatus.WARNING)
                self.assertEqual(q2.severity, AlertSeverity.MEDIUM)
                q3 = eng2.evaluate_window("q3", dd_ok, pd_ok, dq_med, avail_h, prep_h, pmet_h)
                self.assertTrue(q3.is_duplicate_ongoing)  # unchanged triggers & severity -> suppressed
                q4 = eng2.evaluate_window("q4", dd_ok, pd_ok, dq_high, avail_h, prep_h, pmet_h)
                self.assertEqual(q4.status, AlertStatus.WARNING)
                self.assertEqual(q4.severity, AlertSeverity.HIGH)
                self.assertFalse(q4.is_duplicate_ongoing)  # severity increased -> NOT suppressed

    def test_multi_model_history_isolation_unbounded_streak_and_legacy_migration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "shared_alerts.db"
            # Create a legacy pre-migration SQLite DB lacking pipeline_id/model_id columns
            conn = sqlite3.connect(db_path)
            conn.executescript(
                """
                CREATE TABLE window_history (
                    window_seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    batch_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    candidate_status TEXT NOT NULL,
                    final_status TEXT NOT NULL,
                    active_signals_json TEXT NOT NULL,
                    clean_for_recovery INTEGER NOT NULL
                );
                CREATE TABLE alert_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    alert_id TEXT UNIQUE NOT NULL,
                    batch_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    status TEXT NOT NULL,
                    previous_status TEXT,
                    transition TEXT,
                    severity TEXT NOT NULL,
                    is_duplicate_ongoing INTEGER NOT NULL,
                    consecutive_windows_in_state INTEGER NOT NULL,
                    triggering_signals_json TEXT NOT NULL,
                    missing_evidence_json TEXT NOT NULL,
                    requires_retraining_review INTEGER NOT NULL,
                    payload_json TEXT NOT NULL
                );
                """
            )
            conn.close()

            dd_shift = _dd_report([1e-10, 1e-8], [0.40, 0.35])
            dd_ok = _dd_report([0.6, 0.7], [0.02, 0.03])
            pd_ok = _pd_report(False)
            dq_ok = _dq_report(False)
            avail_h, prep_h, pmet_h = _make_perf_fixture(cm=[[130, 12], [18, 40]], drops={})

            with AlertHistoryStore(db_path=db_path) as store:
                eng_a = AlertEscalationEngine(
                    config=AlertingConfig(persistence_windows_for_warning=1),
                    history_store=store,
                    pipeline_id="pipe_1",
                    model_id="model_a",
                )
                eng_b = AlertEscalationEngine(
                    config=AlertingConfig(persistence_windows_for_warning=1),
                    history_store=store,
                    pipeline_id="pipe_1",
                    model_id="model_b",
                )

                # Run 55 consecutive drifted windows for model_a (tests > 50 unbounded streak)
                for idx in range(55):
                    last_a = eng_a.evaluate_window(f"a_{idx}", dd_shift, pd_ok, dq_ok, avail_h, prep_h, pmet_h)
                self.assertEqual(last_a.metadata["signal_streaks"]["data_drift"], 55)

                # model_b starts completely clean despite model_a's 55-window streak
                first_b = eng_b.evaluate_window("b_0", dd_ok, pd_ok, dq_ok, avail_h, prep_h, pmet_h)
                self.assertEqual(first_b.status, AlertStatus.NORMAL)
                self.assertIsNone(first_b.previous_status)
                self.assertEqual(first_b.metadata["signal_streaks"]["data_drift"], 0)

                self.assertEqual(len(store.list_alerts(pipeline_id="pipe_1", model_id="model_a")), 55)
                self.assertEqual(len(store.list_alerts(pipeline_id="pipe_1", model_id="model_b")), 1)


if __name__ == "__main__":
    unittest.main()
