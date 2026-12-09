"""Signal aggregation, BH-FDR correction, and metric uncertainty filtering."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Optional

import numpy as np

from ..core.config import AlertingConfig
from ..core.results import SeverityLevel, SignalType
from ..labels.label_schema import LabelAvailabilityReport, PerformanceMetricsResult
from ..monitoring.base import DetectorReport
from .alert_schema import (
    AggregatedSignalsBundle,
    NormalizedSignal,
    SignalReliabilityStatus,
)


def benjamini_hochberg_adjust(p_values: Sequence[float]) -> list[float]:
    """Compute Benjamini-Hochberg FDR adjusted q-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    p_arr = np.asarray(p_values, dtype=float)
    order = np.argsort(p_arr)
    ranked_p = p_arr[order]
    ranks = np.arange(1, m + 1, dtype=float)
    raw_q = (ranked_p * float(m)) / ranks
    # Enforce monotonicity from largest rank down to smallest rank
    monotone_q = np.minimum.accumulate(raw_q[::-1])[::-1]
    capped_q = np.clip(monotone_q, 0.0, 1.0)
    adjusted = np.empty(m, dtype=float)
    adjusted[order] = capped_q
    return [float(val) for val in adjusted.tolist()]


def bootstrap_confusion_matrix_cis(
    confusion_mat: list[list[int]],
    confidence_level: float = 0.95,
    n_resamples: int = 400,
    seed: int = 42,
    average: Optional[str] = None,
    positive_index: int = 1,
) -> dict[str, tuple[float, float]]:
    """Estimate deterministic bootstrap confidence intervals from any KxK confusion matrix.

    Multinomial resampling of all KxK confusion matrix cells quantifies finite-sample
    uncertainty for accuracy, precision, recall, and F1-score for both binary (2x2)
    and multiclass (KxK, K >= 2) classification tasks.
    """
    if not isinstance(confusion_mat, list) or len(confusion_mat) < 2:
        return {}
    num_classes = len(confusion_mat)
    if any(not isinstance(row, list) or len(row) != num_classes for row in confusion_mat):
        return {}

    mat = np.asarray(confusion_mat, dtype=int)
    if np.any(mat < 0):
        return {}
    total = int(mat.sum())
    if total <= 0:
        return {}

    flat_counts = mat.reshape(-1)
    probs = flat_counts.astype(float) / float(total)
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(total, probs, size=n_resamples).reshape(
        n_resamples, num_classes, num_classes
    )

    diag = np.diagonal(draws, axis1=1, axis2=2).astype(float)  # (B, K)
    true_support = draws.sum(axis=2).astype(float)  # (B, K) row sums
    pred_support = draws.sum(axis=1).astype(float)  # (B, K) col sums

    acc = diag.sum(axis=1) / float(total)
    prec_c = np.divide(diag, pred_support, out=np.zeros_like(diag), where=pred_support > 0)
    rec_c = np.divide(diag, true_support, out=np.zeros_like(diag), where=true_support > 0)
    f1_denom = true_support + pred_support
    f1_c = np.divide(2.0 * diag, f1_denom, out=np.zeros_like(diag), where=f1_denom > 0)

    resolved_avg = average or ("binary" if num_classes == 2 else "weighted")
    if num_classes == 2 and resolved_avg == "binary":
        pos = positive_index if 0 <= positive_index < 2 else 1
        prec = prec_c[:, pos]
        rec = rec_c[:, pos]
        f1 = f1_c[:, pos]
    elif resolved_avg == "macro":
        prec = prec_c.mean(axis=1)
        rec = rec_c.mean(axis=1)
        f1 = f1_c.mean(axis=1)
    elif resolved_avg == "micro":
        prec = acc
        rec = acc
        f1 = acc
    else:
        # weighted average matching scikit-learn average="weighted"
        weights = true_support / float(total)
        prec = (weights * prec_c).sum(axis=1)
        rec = (weights * rec_c).sum(axis=1)
        f1 = (weights * f1_c).sum(axis=1)

    alpha = 1.0 - confidence_level
    low_q = 100.0 * (alpha / 2.0)
    high_q = 100.0 * (1.0 - alpha / 2.0)

    return {
        "accuracy": (float(np.percentile(acc, low_q)), float(np.percentile(acc, high_q))),
        "precision": (float(np.percentile(prec, low_q)), float(np.percentile(prec, high_q))),
        "recall": (float(np.percentile(rec, low_q)), float(np.percentile(rec, high_q))),
        "f1_score": (float(np.percentile(f1, low_q)), float(np.percentile(f1, high_q))),
    }


class SignalAggregator:
    """Collects independent Phase 4 & 5 reports and applies reliability/uncertainty guards.

    Preserves raw detector results unchanged while computing alert-layer
    multiplicity-adjusted drift detections (Benjamini-Hochberg FDR) and
    uncertainty-aware performance drops (label coverage, class support, bootstrap CIs).
    """

    def __init__(self, config: Optional[AlertingConfig] = None) -> None:
        self.config = config or AlertingConfig()

    def aggregate(
        self,
        batch_id: str,
        data_drift_report: Optional[DetectorReport] = None,
        prediction_drift_report: Optional[DetectorReport] = None,
        data_quality_report: Optional[DetectorReport] = None,
        availability_report: Optional[LabelAvailabilityReport] = None,
        performance_report: Optional[DetectorReport] = None,
        performance_metrics: Optional[PerformanceMetricsResult] = None,
        pipeline_id: str = "default",
        model_id: str = "default",
    ) -> AggregatedSignalsBundle:
        """Normalize all 5 Phase 4 and Phase 5 signals safely, handling missing inputs."""
        signals: dict[str, NormalizedSignal] = {}
        missing_or_insufficient: list[str] = []

        # 1. Data Drift (with BH-FDR multiple-testing adjustment across evaluated features)
        signals["data_drift"] = self._normalize_data_drift(
            batch_id=batch_id,
            report=data_drift_report,
            missing_or_insufficient=missing_or_insufficient,
        )

        # 2. Prediction Drift
        signals["prediction_drift"] = self._normalize_prediction_drift(
            batch_id=batch_id,
            report=prediction_drift_report,
            missing_or_insufficient=missing_or_insufficient,
        )

        # 3. Data Quality
        signals["data_quality"] = self._normalize_data_quality(
            batch_id=batch_id,
            report=data_quality_report,
            missing_or_insufficient=missing_or_insufficient,
        )

        # 4. Label Availability
        label_sig, cov_ratio, n_labeled, n_pending = self._normalize_label_availability(
            batch_id=batch_id,
            availability_report=availability_report,
            performance_report=performance_report,
            performance_metrics=performance_metrics,
            missing_or_insufficient=missing_or_insufficient,
        )
        signals["label_availability"] = label_sig

        # 5. Model Performance (uncertainty-aware with bootstrap CIs & class support)
        perf_sig, pos_cnt, neg_cnt, label_evidence_ok = self._normalize_model_performance(
            batch_id=batch_id,
            performance_report=performance_report,
            performance_metrics=performance_metrics,
            cov_ratio=cov_ratio,
            n_labeled=n_labeled,
            missing_or_insufficient=missing_or_insufficient,
        )
        signals["model_performance"] = perf_sig

        unlabeled_sufficient = any(
            signals[key].present and signals[key].reliability == SignalReliabilityStatus.RELIABLE
            for key in ("data_drift", "prediction_drift", "data_quality")
        )

        return AggregatedSignalsBundle(
            batch_id=batch_id,
            pipeline_id=pipeline_id,
            model_id=model_id,
            signals=signals,
            label_coverage_ratio=cov_ratio,
            labeled_sample_count=n_labeled,
            pending_label_count=n_pending,
            positive_label_count=pos_cnt,
            negative_label_count=neg_cnt,
            label_evidence_sufficient=label_evidence_ok,
            unlabeled_evidence_sufficient=unlabeled_sufficient,
            missing_or_insufficient_evidence=missing_or_insufficient,
        )

    def _normalize_data_drift(
        self,
        batch_id: str,
        report: Optional[DetectorReport],
        missing_or_insufficient: list[str],
    ) -> NormalizedSignal:
        if report is None:
            missing_or_insufficient.append("data_drift signal unavailable")
            return self._missing_signal("data_drift", SignalType.DATA_DRIFT, "data_drift_detector", batch_id)

        if report.status == "insufficient_samples":
            missing_or_insufficient.append(
                f"data_drift insufficient samples (n={report.sample_size})"
            )
            return NormalizedSignal(
                signal_name="data_drift",
                signal_type=SignalType.DATA_DRIFT,
                detector_name=report.detector_name,
                batch_id=batch_id,
                present=True,
                reliability=SignalReliabilityStatus.INSUFFICIENT_SAMPLES,
                raw_detected=report.detected,
                adjusted_detected=False,
                severity=SeverityLevel.NONE,
                effect_score=0.0,
                confidence_weight=0.0,
                sample_size=report.sample_size,
                explanation=report.explanation,
                metadata={"raw_status": report.status},
            )

        evaluated = [
            chk
            for chk in report.checks
            if chk.status not in {"insufficient_samples", "skipped"} and chk.p_value is not None
        ]
        supporting: list[dict[str, Any]] = []
        suppressed: list[dict[str, Any]] = []

        if evaluated:
            q_values = benjamini_hochberg_adjust([float(chk.p_value) for chk in evaluated])  # type: ignore[arg-type]
            for chk, q_val in zip(evaluated, q_values):
                eff = float(chk.effect_size or 0.0)
                prac_ok = bool(chk.practically_significant)
                fdr_ok = q_val <= self.config.fdr_alpha
                entry = {
                    "feature": chk.signal_name,
                    "method": chk.statistical_method,
                    "test_statistic": chk.test_statistic,
                    "p_value": chk.p_value,
                    "fdr_q_value": q_val,
                    "effect_size": eff,
                    "sample_size": chk.sample_size,
                    "reference_sample_size": chk.reference_sample_size,
                    "raw_detected": chk.detected,
                    "metadata": dict(chk.metadata),
                }
                if fdr_ok and prac_ok:
                    supporting.append(entry)
                elif chk.detected or chk.statistically_significant:
                    entry["suppression_reason"] = (
                        "failed_bh_fdr" if not fdr_ok else "below_practical_threshold"
                    )
                    suppressed.append(entry)

        adjusted_detected = len(supporting) > 0
        max_eff = max([float(item["effect_size"]) for item in supporting], default=0.0)
        if not adjusted_detected and evaluated:
            max_eff = max(float(chk.effect_size or 0.0) for chk in evaluated)

        drifted_ratio = float(len(supporting) / len(evaluated)) if evaluated else 0.0
        severity = SeverityLevel.NONE
        if adjusted_detected:
            severity = (
                SeverityLevel.HIGH
                if len(supporting) >= 3 or drifted_ratio >= 0.15 or max_eff >= 0.35
                else SeverityLevel.MEDIUM
            )

        confidence = min(1.0, float(report.sample_size) / 200.0)
        explanation = (
            f"{len(supporting)}/{len(evaluated)} feature(s) confirmed after BH-FDR "
            f"(alpha={self.config.fdr_alpha:.2f}): {[s['feature'] for s in supporting]}."
            if adjusted_detected
            else (
                f"No feature survived BH-FDR correction across {len(evaluated)} evaluated features "
                f"({len(suppressed)} minor/unadjusted check(s) filtered)."
            )
        )
        return NormalizedSignal(
            signal_name="data_drift",
            signal_type=SignalType.DATA_DRIFT,
            detector_name=report.detector_name,
            batch_id=batch_id,
            present=True,
            reliability=SignalReliabilityStatus.RELIABLE,
            raw_detected=report.detected,
            adjusted_detected=adjusted_detected,
            severity=severity,
            effect_score=drifted_ratio if adjusted_detected else 0.0,
            confidence_weight=confidence,
            sample_size=report.sample_size,
            supporting_checks=supporting,
            suppressed_checks=suppressed,
            explanation=explanation,
            metadata={
                "evaluated_features": len(evaluated),
                "fdr_alpha": self.config.fdr_alpha,
                "max_confirmed_effect_size": max_eff,
                "raw_status": report.status,
            },
        )

    def _normalize_prediction_drift(
        self,
        batch_id: str,
        report: Optional[DetectorReport],
        missing_or_insufficient: list[str],
    ) -> NormalizedSignal:
        if report is None:
            missing_or_insufficient.append("prediction_drift signal unavailable")
            return self._missing_signal(
                "prediction_drift", SignalType.PREDICTION_DRIFT, "prediction_drift_detector", batch_id
            )

        if report.status == "insufficient_samples":
            missing_or_insufficient.append(
                f"prediction_drift insufficient samples (n={report.sample_size})"
            )
            return NormalizedSignal(
                signal_name="prediction_drift",
                signal_type=SignalType.PREDICTION_DRIFT,
                detector_name=report.detector_name,
                batch_id=batch_id,
                present=True,
                reliability=SignalReliabilityStatus.INSUFFICIENT_SAMPLES,
                raw_detected=report.detected,
                adjusted_detected=False,
                severity=SeverityLevel.NONE,
                effect_score=0.0,
                confidence_weight=0.0,
                sample_size=report.sample_size,
                explanation=report.explanation,
                metadata={"raw_status": report.status},
            )

        supporting: list[dict[str, Any]] = []
        suppressed: list[dict[str, Any]] = []
        active_checks = [
            chk
            for chk in report.checks
            if chk.status not in {"insufficient_samples", "skipped"}
        ]
        for chk in active_checks:
            entry = {
                "signal": chk.signal_name,
                "method": chk.statistical_method,
                "test_statistic": chk.test_statistic,
                "p_value": chk.p_value,
                "effect_size": chk.effect_size,
                "sample_size": chk.sample_size,
                "reference_sample_size": chk.reference_sample_size,
                "raw_detected": chk.detected,
                "metadata": dict(chk.metadata),
            }
            if chk.detected:
                supporting.append(entry)
            elif chk.statistically_significant:
                entry["suppression_reason"] = "below_practical_threshold"
                suppressed.append(entry)

        adjusted = len(supporting) > 0
        confidence = min(1.0, float(report.sample_size) / 200.0)
        return NormalizedSignal(
            signal_name="prediction_drift",
            signal_type=SignalType.PREDICTION_DRIFT,
            detector_name=report.detector_name,
            batch_id=batch_id,
            present=True,
            reliability=SignalReliabilityStatus.RELIABLE,
            raw_detected=report.detected,
            adjusted_detected=adjusted,
            severity=report.severity if adjusted else SeverityLevel.NONE,
            effect_score=float(report.summary_score) if adjusted else 0.0,
            confidence_weight=confidence,
            sample_size=report.sample_size,
            supporting_checks=supporting,
            suppressed_checks=suppressed,
            explanation=report.explanation,
            metadata={"raw_status": report.status, **report.metadata},
        )

    def _normalize_data_quality(
        self,
        batch_id: str,
        report: Optional[DetectorReport],
        missing_or_insufficient: list[str],
    ) -> NormalizedSignal:
        if report is None:
            missing_or_insufficient.append("data_quality signal unavailable")
            return self._missing_signal(
                "data_quality", SignalType.DATA_QUALITY, "data_quality_monitor", batch_id
            )

        if report.sample_size == 0 or (report.status == "insufficient_samples" and not report.detected):
            missing_or_insufficient.append(
                f"data_quality insufficient samples (n={report.sample_size})"
            )
            return NormalizedSignal(
                signal_name="data_quality",
                signal_type=SignalType.DATA_QUALITY,
                detector_name=report.detector_name,
                batch_id=batch_id,
                present=True,
                reliability=SignalReliabilityStatus.INSUFFICIENT_SAMPLES,
                raw_detected=report.detected,
                adjusted_detected=False,
                severity=SeverityLevel.NONE,
                effect_score=0.0,
                confidence_weight=0.0,
                sample_size=report.sample_size,
                explanation=report.explanation,
                metadata={"raw_status": report.status},
            )

        supporting = [
            {
                "check": chk.signal_name,
                "statistic": chk.test_statistic,
                "effect_size": chk.effect_size,
                "explanation": chk.explanation,
                "metadata": dict(chk.metadata),
            }
            for chk in report.checks
            if chk.detected
        ]
        confidence = min(1.0, float(report.sample_size) / 100.0)
        return NormalizedSignal(
            signal_name="data_quality",
            signal_type=SignalType.DATA_QUALITY,
            detector_name=report.detector_name,
            batch_id=batch_id,
            present=True,
            reliability=SignalReliabilityStatus.RELIABLE,
            raw_detected=report.detected,
            adjusted_detected=report.detected,
            severity=report.severity,
            effect_score=float(report.summary_score) if report.detected else 0.0,
            confidence_weight=confidence,
            sample_size=report.sample_size,
            supporting_checks=supporting,
            explanation=report.explanation,
            metadata={"raw_status": report.status, **report.metadata},
        )

    def _normalize_label_availability(
        self,
        batch_id: str,
        availability_report: Optional[LabelAvailabilityReport],
        performance_report: Optional[DetectorReport],
        performance_metrics: Optional[PerformanceMetricsResult],
        missing_or_insufficient: list[str],
    ) -> tuple[NormalizedSignal, Optional[float], int, int]:
        if availability_report is not None:
            cov = float(availability_report.label_coverage_ratio)
            n_labeled = int(availability_report.labels_received)
            n_pending = int(availability_report.pending_labels)
            sufficient = cov >= self.config.min_label_coverage_for_performance and n_labeled > 0
            if not sufficient:
                missing_or_insufficient.append(
                    f"label_coverage {cov * 100:.1f}% ({n_labeled}/{availability_report.total_predictions}) "
                    f"below required {self.config.min_label_coverage_for_performance * 100:.1f}%"
                )
            sig = NormalizedSignal(
                signal_name="label_availability",
                signal_type=SignalType.MODEL_PERFORMANCE,
                detector_name="sqlite_label_store",
                batch_id=batch_id,
                present=True,
                reliability=(
                    SignalReliabilityStatus.RELIABLE
                    if sufficient
                    else SignalReliabilityStatus.LOW_COVERAGE
                ),
                raw_detected=not sufficient,
                adjusted_detected=not sufficient,
                severity=SeverityLevel.INFO if not sufficient else SeverityLevel.NONE,
                effect_score=1.0 - cov,
                confidence_weight=cov,
                sample_size=n_labeled,
                explanation=availability_report.explanation,
                metadata=availability_report.to_dict(),
            )
            return sig, cov, n_labeled, n_pending

        # Resolve coverage across available telemetry without letting None metadata shadow performance_metrics
        cov: Optional[float] = None
        n_labeled = 0
        n_pending = 0
        source_name = "label_store"
        present = False

        if performance_report is not None:
            meta_cov = performance_report.metadata.get("label_coverage")
            n_labeled = int(performance_report.sample_size)
            n_pending = int(performance_report.metadata.get("pending_labels", 0))
            if meta_cov is not None:
                cov = float(meta_cov)
                source_name = "performance_monitor_metadata"
                present = True

        if cov is None and performance_metrics is not None:
            n_labeled = int(performance_metrics.sample_count)
            n_pending = int(performance_metrics.pending_excluded_count)
            total = n_labeled + n_pending
            if total > 0:
                cov = float(n_labeled / total)
                source_name = "performance_metrics_counts"
                present = True

        if cov is not None:
            sufficient = cov >= self.config.min_label_coverage_for_performance and n_labeled > 0
            rel = (
                SignalReliabilityStatus.RELIABLE
                if sufficient
                else SignalReliabilityStatus.LOW_COVERAGE
            )
            if not sufficient:
                missing_or_insufficient.append(
                    f"resolved label_coverage {cov * 100:.1f}% ({n_labeled}/{n_labeled + n_pending}) "
                    f"below required {self.config.min_label_coverage_for_performance * 100:.1f}%"
                )
            return (
                NormalizedSignal(
                    signal_name="label_availability",
                    signal_type=SignalType.MODEL_PERFORMANCE,
                    detector_name=source_name,
                    batch_id=batch_id,
                    present=present,
                    reliability=rel,
                    raw_detected=not sufficient,
                    adjusted_detected=not sufficient,
                    severity=SeverityLevel.INFO if not sufficient else SeverityLevel.NONE,
                    effect_score=1.0 - cov,
                    confidence_weight=cov,
                    sample_size=n_labeled,
                    explanation=f"Resolved label coverage={cov:.3f} (labeled={n_labeled}, pending={n_pending}).",
                    metadata={"label_coverage_ratio": cov, "pending_labels": n_pending, "source": source_name},
                ),
                cov,
                n_labeled,
                n_pending,
            )

        if performance_report is not None:
            missing_or_insufficient.append(
                "label coverage unknown (availability_report omitted and pending total unavailable)"
            )
            return (
                NormalizedSignal(
                    signal_name="label_availability",
                    signal_type=SignalType.MODEL_PERFORMANCE,
                    detector_name="performance_monitor_metadata",
                    batch_id=batch_id,
                    present=False,
                    reliability=SignalReliabilityStatus.MISSING,
                    raw_detected=False,
                    adjusted_detected=False,
                    severity=SeverityLevel.INFO,
                    effect_score=0.0,
                    confidence_weight=0.0,
                    sample_size=n_labeled,
                    explanation=(
                        "Label coverage could not be established because availability_report and "
                        "coverage metadata were omitted."
                    ),
                    metadata={"label_coverage_ratio": None, "pending_labels": n_pending},
                ),
                None,
                n_labeled,
                n_pending,
            )

        missing_or_insufficient.append("ground-truth label availability unavailable")
        return (
            self._missing_signal(
                "label_availability", SignalType.MODEL_PERFORMANCE, "label_store", batch_id
            ),
            None,
            0,
            0,
        )

    def _normalize_model_performance(
        self,
        batch_id: str,
        performance_report: Optional[DetectorReport],
        performance_metrics: Optional[PerformanceMetricsResult],
        cov_ratio: Optional[float],
        n_labeled: int,
        missing_or_insufficient: list[str],
    ) -> tuple[NormalizedSignal, Optional[int], Optional[int], bool]:
        if performance_report is None:
            missing_or_insufficient.append("model_performance evaluation unavailable")
            return (
                self._missing_signal(
                    "model_performance",
                    SignalType.MODEL_PERFORMANCE,
                    "delayed_label_performance_monitor",
                    batch_id,
                ),
                None,
                None,
                False,
            )

        metrics_dict = (
            performance_metrics.to_dict()
            if performance_metrics is not None
            else performance_report.metadata.get("current_metrics", {})
        )
        baseline_dict = performance_report.metadata.get("baseline_metrics", {})
        cm = metrics_dict.get("confusion_matrix") or []
        class_supports: list[int] = []
        pos_cnt: Optional[int] = None
        neg_cnt: Optional[int] = None
        if isinstance(cm, list) and len(cm) >= 2 and all(
            isinstance(r, list) and len(r) == len(cm) for r in cm
        ):
            class_supports = [int(sum(row)) for row in cm]
            if len(cm) == 2:
                neg_cnt = class_supports[0]
                pos_cnt = class_supports[1]

        single_class = bool(metrics_dict.get("single_class_window", False))
        labeled_n = int(performance_report.sample_size)

        if cov_ratio is None:
            # Conservative when coverage genuinely cannot be established, unless caller explicitly
            # supplied a valid evaluated report with unknown pending population and sufficient samples?
            # Wait: missing coverage must stay conservative so unknown coverage never falsely clears INSUFFICIENT_EVIDENCE.
            return (
                NormalizedSignal(
                    signal_name="model_performance",
                    signal_type=SignalType.MODEL_PERFORMANCE,
                    detector_name=performance_report.detector_name,
                    batch_id=batch_id,
                    present=True,
                    reliability=SignalReliabilityStatus.MISSING,
                    raw_detected=performance_report.detected,
                    adjusted_detected=False,
                    severity=SeverityLevel.INFO,
                    effect_score=0.0,
                    confidence_weight=0.0,
                    sample_size=labeled_n,
                    explanation=(
                        "Label coverage ratio is None; model performance cannot be confirmed "
                        "without availability metadata."
                    ),
                    metadata={"raw_status": performance_report.status, "coverage_unknown": True},
                ),
                pos_cnt,
                neg_cnt,
                False,
            )

        if cov_ratio < self.config.min_label_coverage_for_performance:
            return (
                NormalizedSignal(
                    signal_name="model_performance",
                    signal_type=SignalType.MODEL_PERFORMANCE,
                    detector_name=performance_report.detector_name,
                    batch_id=batch_id,
                    present=True,
                    reliability=SignalReliabilityStatus.LOW_COVERAGE,
                    raw_detected=performance_report.detected,
                    adjusted_detected=False,
                    severity=SeverityLevel.INFO,
                    effect_score=0.0,
                    confidence_weight=0.0,
                    sample_size=labeled_n,
                    explanation=performance_report.explanation,
                    metadata={"raw_status": performance_report.status},
                ),
                pos_cnt,
                neg_cnt,
                False,
            )

        if labeled_n < self.config.min_labeled_samples_for_performance:
            missing_or_insufficient.append(
                f"labeled_sample_count={labeled_n} below min_labeled_samples={self.config.min_labeled_samples_for_performance}"
            )
            return (
                NormalizedSignal(
                    signal_name="model_performance",
                    signal_type=SignalType.MODEL_PERFORMANCE,
                    detector_name=performance_report.detector_name,
                    batch_id=batch_id,
                    present=True,
                    reliability=SignalReliabilityStatus.INSUFFICIENT_SAMPLES,
                    raw_detected=performance_report.detected,
                    adjusted_detected=False,
                    severity=SeverityLevel.NONE,
                    effect_score=0.0,
                    confidence_weight=0.0,
                    sample_size=labeled_n,
                    explanation=performance_report.explanation,
                    metadata={"raw_status": performance_report.status},
                ),
                pos_cnt,
                neg_cnt,
                False,
            )

        if single_class:
            missing_or_insufficient.append("labeled window contains only a single ground-truth class")
            return (
                NormalizedSignal(
                    signal_name="model_performance",
                    signal_type=SignalType.MODEL_PERFORMANCE,
                    detector_name=performance_report.detector_name,
                    batch_id=batch_id,
                    present=True,
                    reliability=SignalReliabilityStatus.SINGLE_CLASS_WINDOW,
                    raw_detected=performance_report.detected,
                    adjusted_detected=False,
                    severity=SeverityLevel.INFO,
                    effect_score=0.0,
                    confidence_weight=0.0,
                    sample_size=labeled_n,
                    explanation="Single ground-truth class in labeled window; discriminative performance unreliable.",
                    metadata={"raw_status": performance_report.status},
                ),
                pos_cnt,
                neg_cnt,
                False,
            )

        if class_supports and min(class_supports) < self.config.min_class_samples_for_performance:
            missing_or_insufficient.append(
                f"class support insufficient (class_counts={class_supports}, "
                f"required>={self.config.min_class_samples_for_performance})"
            )
            return (
                NormalizedSignal(
                    signal_name="model_performance",
                    signal_type=SignalType.MODEL_PERFORMANCE,
                    detector_name=performance_report.detector_name,
                    batch_id=batch_id,
                    present=True,
                    reliability=SignalReliabilityStatus.INSUFFICIENT_CLASS_SUPPORT,
                    raw_detected=performance_report.detected,
                    adjusted_detected=False,
                    severity=SeverityLevel.INFO,
                    effect_score=0.0,
                    confidence_weight=0.25,
                    sample_size=labeled_n,
                    explanation=(
                        f"Class support too small for reliable error rates "
                        f"(class_counts={class_supports})."
                    ),
                    metadata={"raw_status": performance_report.status, "class_counts": class_supports},
                ),
                pos_cnt,
                neg_cnt,
                False,
            )

        averaging_mode = (metrics_dict.get("metadata") or {}).get("averaging")
        cis = bootstrap_confusion_matrix_cis(
            cm,
            confidence_level=self.config.ci_confidence_level,
            n_resamples=self.config.bootstrap_resamples,
            average=averaging_mode,
        )

        if not cis:
            missing_or_insufficient.append(
                "confusion_matrix unavailable for bootstrap uncertainty estimation"
            )
            return (
                NormalizedSignal(
                    signal_name="model_performance",
                    signal_type=SignalType.MODEL_PERFORMANCE,
                    detector_name=performance_report.detector_name,
                    batch_id=batch_id,
                    present=True,
                    reliability=SignalReliabilityStatus.INSUFFICIENT_SAMPLES,
                    raw_detected=performance_report.detected,
                    adjusted_detected=False,
                    severity=SeverityLevel.INFO,
                    effect_score=0.0,
                    confidence_weight=0.0,
                    sample_size=labeled_n,
                    explanation=(
                        "Confusion matrix unavailable; metric confidence intervals could not be "
                        "computed so performance cannot be confirmed reliably."
                    ),
                    metadata={"raw_status": performance_report.status},
                ),
                pos_cnt,
                neg_cnt,
                False,
            )

        supporting: list[dict[str, Any]] = []
        suppressed: list[dict[str, Any]] = []
        corroborating_roc_auc: Optional[dict[str, Any]] = None
        drop_threshold = float(performance_report.configured_threshold or 0.05)

        for chk in performance_report.checks:
            if chk.signal_name == "label_availability":
                continue
            metric_key = chk.signal_name.removesuffix("_change")
            base_val = baseline_dict.get(metric_key)
            curr_val = chk.metadata.get("current_value")
            drop = float(chk.test_statistic or 0.0)
            ci_bounds = cis.get(metric_key)

            # Never treat missing CIs as automatically reliable evidence.
            outside_ci = bool(
                ci_bounds is not None
                and base_val is not None
                and ci_bounds[1] < float(base_val)
            )

            entry = {
                "metric": metric_key,
                "baseline_value": base_val,
                "current_value": curr_val,
                "drop": drop,
                "bootstrap_ci": list(ci_bounds) if ci_bounds is not None else None,
                "outside_ci": outside_ci,
                "raw_detected": chk.detected,
            }

            if metric_key == "roc_auc":
                if chk.detected:
                    entry["suppression_reason"] = "missing_confidence_interval_corroboration_only"
                    corroborating_roc_auc = entry
                    suppressed.append(entry)
                continue

            if ci_bounds is None:
                if chk.detected:
                    entry["suppression_reason"] = "missing_confidence_interval"
                    suppressed.append(entry)
                continue

            if chk.detected and outside_ci:
                supporting.append(entry)
            elif chk.detected:
                entry["suppression_reason"] = "within_bootstrap_ci_uncertainty"
                suppressed.append(entry)

        # Avoid single noisy metric fluctuations unless severe (>= 2x threshold) & CI-verified,
        # or 1 CI-verified threshold metric corroborated by a raw ROC-AUC drop.
        severe_single = any(float(item["drop"]) >= 2.0 * drop_threshold for item in supporting)
        corroborated_by_roc = len(supporting) >= 1 and corroborating_roc_auc is not None
        adjusted = (
            len(supporting) >= self.config.min_degraded_metrics_for_alert
            or severe_single
            or corroborated_by_roc
        )

        max_drop = max([float(item["drop"]) for item in supporting], default=0.0)
        if not adjusted:
            if supporting:
                for item in supporting:
                    item["suppression_reason"] = (
                        f"single_non_severe_metric_drop (< {self.config.min_degraded_metrics_for_alert} metrics)"
                    )
                    suppressed.append(item)
                supporting = []
            severity = SeverityLevel.NONE
        elif max_drop >= 2.0 * drop_threshold or len(supporting) >= 3:
            severity = SeverityLevel.HIGH
        else:
            severity = SeverityLevel.MEDIUM

        confidence = min(1.0, (cov_ratio or 0.0) * min(1.0, float(labeled_n) / 200.0))
        explanation = (
            f"Reliable performance degradation on {len(supporting)} metric(s) outside "
            f"{int(self.config.ci_confidence_level * 100)}% CI: "
            f"{[item['metric'] for item in supporting]} (max_drop={max_drop:.4f})."
            if adjusted
            else (
                f"No statistically reliable performance degradation across {labeled_n} labeled records "
                f"({len(suppressed)} noisy/within-CI metric fluctuation(s) filtered)."
            )
        )
        return (
            NormalizedSignal(
                signal_name="model_performance",
                signal_type=SignalType.MODEL_PERFORMANCE,
                detector_name=performance_report.detector_name,
                batch_id=batch_id,
                present=True,
                reliability=SignalReliabilityStatus.RELIABLE,
                raw_detected=performance_report.detected,
                adjusted_detected=adjusted,
                severity=severity,
                effect_score=max_drop if adjusted else 0.0,
                confidence_weight=confidence,
                sample_size=labeled_n,
                supporting_checks=supporting,
                suppressed_checks=suppressed,
                explanation=explanation,
                metadata={
                    "raw_status": performance_report.status,
                    "bootstrap_cis": {k: list(v) for k, v in cis.items()},
                    "positive_count": pos_cnt,
                    "negative_count": neg_cnt,
                    "class_counts": class_supports,
                },
            ),
            pos_cnt,
            neg_cnt,
            True,
        )

    @staticmethod
    def _missing_signal(
        signal_name: str,
        signal_type: SignalType,
        detector_name: str,
        batch_id: str,
    ) -> NormalizedSignal:
        return NormalizedSignal(
            signal_name=signal_name,
            signal_type=signal_type,
            detector_name=detector_name,
            batch_id=batch_id,
            present=False,
            reliability=SignalReliabilityStatus.MISSING,
            raw_detected=False,
            adjusted_detected=False,
            severity=SeverityLevel.NONE,
            effect_score=0.0,
            confidence_weight=0.0,
            sample_size=0,
            explanation=f"Signal '{signal_name}' was not provided for this window.",
        )
