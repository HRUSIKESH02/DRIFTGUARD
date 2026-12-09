"""Model performance and potential concept-drift monitoring from matched delayed labels."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Optional, Union

from ..core.exceptions import DriftGuardError
from ..core.logger import get_logger
from ..core.results import MonitoringResult, SeverityLevel, SignalType
from ..evaluation.metrics import ClassificationMetrics
from ..monitoring.base import BaseMonitorDetector, DetectorReport, SignalCheckResult, make_batch_id
from .evaluator import DelayedLabelPerformanceEvaluator
from .label_schema import (
    LabelAvailabilityReport,
    MatchedLabeledRecord,
    PerformanceMetricsResult,
)

logger = get_logger("labels.performance_monitor")

_TRACKED_METRICS = ("accuracy", "precision", "recall", "f1_score")


class PerformanceMonitor(BaseMonitorDetector):
    """Monitors labeled model performance across windows as a potential concept-drift signal.

    Strictly separates label availability, performance degradation, and cause
    attribution: falling performance on matched labels signals a *potential*
    concept-drift or operational performance issue, never definitive proof of cause,
    and is kept independent from Phase 4 feature/prediction drift detectors.
    """

    detector_name: str = "delayed_label_performance_monitor"
    signal_type: SignalType = SignalType.MODEL_PERFORMANCE

    def __init__(
        self,
        evaluator: Optional[DelayedLabelPerformanceEvaluator] = None,
        baseline_metrics: Optional[Union[PerformanceMetricsResult, ClassificationMetrics]] = None,
        performance_drop_threshold: float = 0.05,
        min_sample_size: int = 30,
        min_label_coverage: float = 0.20,
    ) -> None:
        if not (0.0 < performance_drop_threshold <= 1.0):
            raise ValueError("performance_drop_threshold must be within (0.0, 1.0].")
        if min_sample_size < 1:
            raise ValueError("min_sample_size must be at least 1.")
        if not (0.0 <= min_label_coverage <= 1.0):
            raise ValueError("min_label_coverage must be within [0.0, 1.0].")

        self.performance_drop_threshold = float(performance_drop_threshold)
        self.min_sample_size = int(min_sample_size)
        self.min_label_coverage = float(min_label_coverage)
        self.evaluator = evaluator or DelayedLabelPerformanceEvaluator(
            min_sample_size=self.min_sample_size
        )
        self._baseline: Optional[dict[str, Optional[float]]] = None

        if baseline_metrics is not None:
            self.fit_baseline_metrics(baseline_metrics)

    def fit_baseline_metrics(
        self,
        baseline_metrics: Union[PerformanceMetricsResult, ClassificationMetrics],
    ) -> "PerformanceMonitor":
        """Register reference performance metrics (e.g., validation/test baseline)."""
        self._baseline = {
            "accuracy": baseline_metrics.accuracy,
            "precision": baseline_metrics.precision,
            "recall": baseline_metrics.recall,
            "f1_score": baseline_metrics.f1_score,
            "roc_auc": baseline_metrics.roc_auc,
            "sample_count": float(baseline_metrics.sample_count),
        }
        logger.info(
            "Registered baseline performance metrics (accuracy=%s, f1=%s, roc_auc=%s).",
            self._baseline["accuracy"],
            self._baseline["f1_score"],
            self._baseline["roc_auc"],
        )
        return self

    def fit_baseline_records(
        self,
        baseline_records: Sequence[MatchedLabeledRecord],
    ) -> "PerformanceMonitor":
        """Compute and store baseline performance metrics from a reference labeled window."""
        metrics = self.evaluator.evaluate_records(baseline_records)
        if not metrics.sufficient_samples:
            raise DriftGuardError(
                f"Baseline labeled window has only {metrics.sample_count} records, "
                f"below required min_sample_size={self.min_sample_size}."
            )
        return self.fit_baseline_metrics(metrics)

    def detect(
        self,
        matched_records: Sequence[MatchedLabeledRecord],
        availability_report: Optional[LabelAvailabilityReport] = None,
        batch_id: Optional[str] = None,
    ) -> DetectorReport:
        """Evaluate current labeled window against baseline performance and coverage guards."""
        if self._baseline is None:
            raise DriftGuardError(
                "PerformanceMonitor requires baseline metrics via fit_baseline_metrics() "
                "or fit_baseline_records() before detect()."
            )

        resolved_batch_id = batch_id or make_batch_id("perf-mon")
        pending_count = availability_report.pending_labels if availability_report else 0
        coverage_ratio: Optional[float] = (
            availability_report.label_coverage_ratio if availability_report else None
        )

        current_metrics = self.evaluator.evaluate_records(
            matched_records=matched_records,
            pending_count=pending_count,
        )
        n_labeled = current_metrics.sample_count

        # Always attach label availability check first (pending records never count as passing).
        availability_check = self._build_availability_check(
            n_labeled=n_labeled,
            availability_report=availability_report,
        )

        # Guard 1: Coverage insufficient (when availability tracking is supplied)
        if coverage_ratio is not None and coverage_ratio < self.min_label_coverage:
            return DetectorReport(
                detector_name=self.detector_name,
                signal_type=self.signal_type,
                batch_id=resolved_batch_id,
                detected=False,
                status="insufficient_label_coverage",
                sample_size=n_labeled,
                reference_sample_size=int(self._baseline["sample_count"] or 0),
                configured_threshold=self.performance_drop_threshold,
                practical_threshold=self.min_label_coverage,
                summary_score=0.0,
                severity=SeverityLevel.INFO,
                explanation=(
                    f"Label coverage is {coverage_ratio * 100:.1f}% ({n_labeled}/"
                    f"{availability_report.total_predictions if availability_report else n_labeled}), "
                    f"below required minimum {self.min_label_coverage * 100:.1f}%. "
                    f"{pending_count} pending record(s) excluded; performance cannot be reliably confirmed."
                ),
                checks=[availability_check],
                metadata={
                    "label_coverage": coverage_ratio,
                    "pending_labels": pending_count,
                    "current_metrics": current_metrics.to_dict(),
                    "baseline_metrics": dict(self._baseline),
                    "potential_concept_drift_signal": False,
                },
            )

        # Guard 2: Minimum absolute labeled sample count insufficient
        if not current_metrics.sufficient_samples:
            return DetectorReport(
                detector_name=self.detector_name,
                signal_type=self.signal_type,
                batch_id=resolved_batch_id,
                detected=False,
                status="insufficient_labeled_samples",
                sample_size=n_labeled,
                reference_sample_size=int(self._baseline["sample_count"] or 0),
                configured_threshold=self.performance_drop_threshold,
                practical_threshold=self.min_label_coverage,
                summary_score=0.0,
                severity=SeverityLevel.NONE,
                explanation=(
                    f"Only {n_labeled} matched valid labeled record(s) available "
                    f"(required>={self.min_sample_size}); {pending_count} pending record(s) excluded. "
                    "Performance degradation evaluation deferred."
                ),
                checks=[availability_check],
                metadata={
                    "label_coverage": coverage_ratio,
                    "pending_labels": pending_count,
                    "current_metrics": current_metrics.to_dict(),
                    "baseline_metrics": dict(self._baseline),
                    "potential_concept_drift_signal": False,
                },
            )

        checks: list[SignalCheckResult] = [availability_check]
        max_drop = 0.0
        degraded_metrics: list[str] = []

        for metric_name in _TRACKED_METRICS:
            base_val = self._baseline.get(metric_name)
            curr_val = getattr(current_metrics, metric_name)
            if base_val is None or curr_val is None:
                continue

            drop = float(base_val - curr_val)
            degraded = drop >= self.performance_drop_threshold
            if drop > max_drop:
                max_drop = drop
            if degraded:
                degraded_metrics.append(metric_name)

            severity = SeverityLevel.NONE
            if degraded:
                severity = (
                    SeverityLevel.HIGH
                    if drop >= 2.0 * self.performance_drop_threshold
                    else SeverityLevel.MEDIUM
                )

            checks.append(
                SignalCheckResult(
                    detector_name=self.detector_name,
                    signal_name=f"{metric_name}_change",
                    statistical_method="window_performance_delta",
                    test_statistic=drop,
                    effect_size=max(0.0, drop),
                    configured_threshold=self.performance_drop_threshold,
                    practical_threshold=self.performance_drop_threshold,
                    sample_size=n_labeled,
                    reference_sample_size=int(self._baseline["sample_count"] or 0),
                    practically_significant=degraded,
                    detected=degraded,
                    status="detected" if degraded else "ok",
                    severity=severity,
                    explanation=(
                        f"{metric_name} degraded from {base_val:.4f} to {curr_val:.4f} "
                        f"(drop={drop:.4f} >= {self.performance_drop_threshold:.2f})."
                        if degraded
                        else f"{metric_name} stable within tolerance "
                        f"(baseline={base_val:.4f}, current={curr_val:.4f}, drop={drop:.4f})."
                    ),
                    metadata={
                        "baseline_value": float(base_val),
                        "current_value": float(curr_val),
                        "delta": float(curr_val - base_val),
                    },
                )
            )

        # Include ROC-AUC tracking check as informative performance telemetry when defined
        base_auc = self._baseline.get("roc_auc")
        curr_auc = current_metrics.roc_auc
        if base_auc is not None and curr_auc is not None:
            auc_drop = float(base_auc - curr_auc)
            auc_degraded = auc_drop >= self.performance_drop_threshold
            if auc_drop > max_drop:
                max_drop = auc_drop
            if auc_degraded:
                degraded_metrics.append("roc_auc")
            checks.append(
                SignalCheckResult(
                    detector_name=self.detector_name,
                    signal_name="roc_auc_change",
                    statistical_method="window_performance_delta",
                    test_statistic=auc_drop,
                    effect_size=max(0.0, auc_drop),
                    configured_threshold=self.performance_drop_threshold,
                    practical_threshold=self.performance_drop_threshold,
                    sample_size=n_labeled,
                    reference_sample_size=int(self._baseline["sample_count"] or 0),
                    practically_significant=auc_degraded,
                    detected=auc_degraded,
                    status="detected" if auc_degraded else "ok",
                    severity=(
                        SeverityLevel.HIGH
                        if auc_degraded and auc_drop >= 2.0 * self.performance_drop_threshold
                        else (SeverityLevel.MEDIUM if auc_degraded else SeverityLevel.NONE)
                    ),
                    explanation=(
                        f"roc_auc degraded from {base_auc:.4f} to {curr_auc:.4f} "
                        f"(drop={auc_drop:.4f})."
                        if auc_degraded
                        else f"roc_auc stable (baseline={base_auc:.4f}, current={curr_auc:.4f})."
                    ),
                    metadata={
                        "baseline_value": float(base_auc),
                        "current_value": float(curr_auc),
                        "delta": float(curr_auc - base_auc),
                    },
                )
            )

        detected = len(degraded_metrics) > 0
        if detected:
            overall_severity = (
                SeverityLevel.HIGH
                if max_drop >= 2.0 * self.performance_drop_threshold or len(degraded_metrics) >= 3
                else SeverityLevel.MEDIUM
            )
            status = "detected"
            explanation = (
                f"Performance degradation detected on {', '.join(degraded_metrics)} "
                f"across {n_labeled} matched labeled record(s) (max drop={max_drop:.4f}). "
                "Treated as a potential concept-drift signal rather than definitive proof of cause."
            )
        else:
            overall_severity = SeverityLevel.NONE
            status = "ok"
            explanation = (
                f"Model performance within threshold across {n_labeled} matched labeled record(s) "
                f"(pending excluded={pending_count}, max drop={max(0.0, max_drop):.4f})."
            )

        return DetectorReport(
            detector_name=self.detector_name,
            signal_type=self.signal_type,
            batch_id=resolved_batch_id,
            detected=detected,
            status=status,
            sample_size=n_labeled,
            reference_sample_size=int(self._baseline["sample_count"] or 0),
            configured_threshold=self.performance_drop_threshold,
            practical_threshold=self.min_label_coverage,
            summary_score=max(0.0, float(max_drop)),
            severity=overall_severity,
            explanation=explanation,
            checks=checks,
            metadata={
                "label_coverage": coverage_ratio,
                "pending_labels": pending_count,
                "degraded_metrics": degraded_metrics,
                "potential_concept_drift_signal": detected,
                "current_metrics": current_metrics.to_dict(),
                "baseline_metrics": dict(self._baseline),
            },
        )

    def to_monitoring_result(self, report: DetectorReport) -> MonitoringResult:
        """Convert PerformanceMonitor report to MonitoringResult with label_coverage."""
        res = report.to_monitoring_result()
        cov = report.metadata.get("label_coverage")
        if cov is not None:
            res.label_coverage = float(cov)
        return res

    def _build_availability_check(
        self,
        n_labeled: int,
        availability_report: Optional[LabelAvailabilityReport],
    ) -> SignalCheckResult:
        if availability_report is None:
            return SignalCheckResult(
                detector_name=self.detector_name,
                signal_name="label_availability",
                statistical_method="label_coverage_tracking",
                configured_threshold=self.min_label_coverage,
                sample_size=n_labeled,
                detected=False,
                status="ok" if n_labeled >= self.min_sample_size else "insufficient_samples",
                severity=SeverityLevel.NONE,
                explanation=f"Evaluated {n_labeled} matched labeled records (coverage store not attached).",
            )

        low_cov = not availability_report.coverage_sufficient
        return SignalCheckResult(
            detector_name=self.detector_name,
            signal_name="label_availability",
            statistical_method="label_coverage_tracking",
            test_statistic=availability_report.label_coverage_ratio,
            effect_size=availability_report.label_coverage_ratio,
            configured_threshold=self.min_label_coverage,
            sample_size=availability_report.labels_received,
            reference_sample_size=availability_report.total_predictions,
            practically_significant=not low_cov,
            detected=False,
            status="insufficient_label_coverage" if low_cov else "ok",
            severity=SeverityLevel.INFO if low_cov else SeverityLevel.NONE,
            explanation=availability_report.explanation,
            metadata=availability_report.to_dict(),
        )
