"""Configurable, label-aware multi-signal alert escalation engine for DriftGuard."""

from __future__ import annotations

from typing import Any, Optional

from ..core.config import AlertingConfig
from ..core.logger import get_logger
from ..core.results import SeverityLevel
from ..labels.label_schema import LabelAvailabilityReport, PerformanceMetricsResult
from ..monitoring.base import DetectorReport
from .alert_history import AlertHistoryStore
from .alert_schema import (
    AggregatedSignalsBundle,
    Alert,
    AlertSeverity,
    AlertStatus,
)
from .recommendations import RecommendationEngine
from .root_cause import RootCauseAnalyzer
from .signal_aggregator import SignalAggregator

logger = get_logger("alerts.escalation")

_MONITORED_STREAK_SIGNALS = (
    "data_drift",
    "prediction_drift",
    "data_quality",
    "model_performance",
)

_ALERT_SEVERITY_ORDER: dict[AlertSeverity, int] = {
    AlertSeverity.NONE: 0,
    AlertSeverity.INFO: 1,
    AlertSeverity.LOW: 2,
    AlertSeverity.MEDIUM: 3,
    AlertSeverity.HIGH: 4,
    AlertSeverity.CRITICAL: 5,
}


class AlertEscalationEngine:
    """Combines Phase 4 & Phase 5 signals with label-aware temporal escalation rules."""

    def __init__(
        self,
        config: Optional[AlertingConfig] = None,
        history_store: Optional[AlertHistoryStore] = None,
        aggregator: Optional[SignalAggregator] = None,
        root_cause_analyzer: Optional[RootCauseAnalyzer] = None,
        recommendation_engine: Optional[RecommendationEngine] = None,
        pipeline_id: str = "default",
        model_id: str = "default",
        model_version: Optional[str] = None,
    ) -> None:
        self.config = config or AlertingConfig()
        self.history_store = history_store
        self.aggregator = aggregator or SignalAggregator(config=self.config)
        self.root_cause_analyzer = root_cause_analyzer or RootCauseAnalyzer()
        self.recommendation_engine = recommendation_engine or RecommendationEngine(
            enable_retraining_recommendations=self.config.enable_retraining_recommendations
        )
        self.pipeline_id = str(pipeline_id).strip() or "default"
        self.model_id = str(model_id).strip() or "default"
        self.model_version = str(model_version).strip() if model_version else "v1"

    def evaluate_window(
        self,
        batch_id: str,
        data_drift_report: Optional[DetectorReport] = None,
        prediction_drift_report: Optional[DetectorReport] = None,
        data_quality_report: Optional[DetectorReport] = None,
        availability_report: Optional[LabelAvailabilityReport] = None,
        performance_report: Optional[DetectorReport] = None,
        performance_metrics: Optional[PerformanceMetricsResult] = None,
        pipeline_id: Optional[str] = None,
        model_id: Optional[str] = None,
        model_version: Optional[str] = None,
    ) -> Alert:
        """Aggregate signals for a monitoring window and apply label-aware escalation."""
        resolved_pipeline = pipeline_id or self.pipeline_id
        resolved_model = model_id or self.model_id
        resolved_version = model_version or self.model_version
        bundle = self.aggregator.aggregate(
            batch_id=batch_id,
            data_drift_report=data_drift_report,
            prediction_drift_report=prediction_drift_report,
            data_quality_report=data_quality_report,
            availability_report=availability_report,
            performance_report=performance_report,
            performance_metrics=performance_metrics,
            pipeline_id=resolved_pipeline,
            model_id=resolved_model,
        )
        return self.escalate_bundle(bundle, model_version=resolved_version)

    def escalate_bundle(
        self,
        bundle: AggregatedSignalsBundle,
        model_version: Optional[str] = None,
    ) -> Alert:
        """Apply configurable escalation, persistence, recovery, and diagnostic rules."""
        active_signals = [
            name
            for name in _MONITORED_STREAK_SIGNALS
            if bundle.signals[name].adjusted_detected
        ]
        normal_signals = [
            name
            for name in _MONITORED_STREAK_SIGNALS
            if name not in active_signals and bundle.signals[name].present
        ]

        if self.history_store is not None:
            prior_streaks = self.history_store.get_trailing_signal_streaks(
                _MONITORED_STREAK_SIGNALS,
                pipeline_id=bundle.pipeline_id,
                model_id=bundle.model_id,
            )
            prior_clean_windows = self.history_store.get_trailing_clean_windows(
                pipeline_id=bundle.pipeline_id,
                model_id=bundle.model_id,
            )
            latest_alert = self.history_store.get_latest_alert(
                pipeline_id=bundle.pipeline_id,
                model_id=bundle.model_id,
            )
        else:
            prior_streaks = {name: 0 for name in _MONITORED_STREAK_SIGNALS}
            prior_clean_windows = 0
            latest_alert = None

        current_streaks = {
            name: (prior_streaks[name] + 1 if name in active_signals else 0)
            for name in _MONITORED_STREAK_SIGNALS
        }

        prev_status = (
            AlertStatus(latest_alert["status"])
            if latest_alert is not None
            else None
        )
        prev_severity = (
            AlertSeverity(latest_alert["severity"])
            if latest_alert is not None and "severity" in latest_alert
            else None
        )
        prev_triggers = (
            set(latest_alert.get("triggering_signals", []))
            if latest_alert is not None
            else set()
        )
        prev_streak_count = (
            int(latest_alert.get("consecutive_windows_in_state", 0))
            if latest_alert is not None
            else 0
        )

        candidate_status, candidate_severity, policy_rule = self._apply_policy(
            bundle=bundle,
            active_signals=active_signals,
            current_streaks=current_streaks,
            prev_status=prev_status,
        )

        clean_for_recovery = candidate_status == AlertStatus.NORMAL
        final_status = candidate_status
        final_severity = candidate_severity

        if (
            clean_for_recovery
            and not policy_rule.startswith("rule_4_false_alarm_avoided")
            and prev_status in {AlertStatus.WATCH, AlertStatus.WARNING, AlertStatus.CRITICAL}
            and (prior_clean_windows + 1) < self.config.recovery_windows_required
        ):
            final_status = AlertStatus.WARNING
            final_severity = AlertSeverity.LOW
            policy_rule = "recovery_hysteresis_hold"

        transition: Optional[str] = None
        if prev_status is not None and prev_status != final_status:
            transition = f"{prev_status.value} -> {final_status.value}"

        consecutive_in_state = (
            prev_streak_count + 1 if prev_status == final_status else 1
        )

        triggering_signals = list(active_signals)
        if final_status == AlertStatus.INSUFFICIENT_EVIDENCE and not triggering_signals:
            if bundle.get("label_availability") and bundle.signals["label_availability"].adjusted_detected:
                triggering_signals.append("label_availability")

        # Never suppress an ongoing alert when severity escalates within the same status.
        severity_increased = bool(
            prev_severity is not None
            and _ALERT_SEVERITY_ORDER[final_severity] > _ALERT_SEVERITY_ORDER[prev_severity]
        )
        is_duplicate_ongoing = bool(
            self.config.suppress_duplicate_ongoing
            and prev_status is not None
            and prev_status == final_status
            and final_status != AlertStatus.NORMAL
            and prev_triggers == set(triggering_signals)
            and not severity_increased
        )

        diagnostic_preview = self.root_cause_analyzer.diagnose(
            bundle=bundle,
            status=final_status,
            severity=final_severity,
            alert_id="pending",
            triggering_signals=triggering_signals,
        )
        structured_recs, requires_retraining_review = self.recommendation_engine.generate_structured(
            bundle=bundle,
            status=final_status,
            signal_streaks=current_streaks,
            persistence_threshold=self.config.persistence_windows_for_critical,
            affected_features=diagnostic_preview.affected_features,
            quality_columns=diagnostic_preview.affected_quality_columns,
        )
        recommendations = [item.recommendation for item in structured_recs]

        title, explanation = self._format_summary(
            status=final_status,
            triggering_signals=triggering_signals,
            bundle=bundle,
            policy_rule=policy_rule,
            transition=transition,
        )

        supporting_evidence: dict[str, Any] = {
            name: {
                "reliability": bundle.signals[name].reliability.value,
                "raw_detected": bundle.signals[name].raw_detected,
                "adjusted_detected": bundle.signals[name].adjusted_detected,
                "effect_score": bundle.signals[name].effect_score,
                "confidence_weight": bundle.signals[name].confidence_weight,
                "sample_size": bundle.signals[name].sample_size,
                "consecutive_windows": current_streaks.get(name, 0),
                "supporting_checks": bundle.signals[name].supporting_checks,
                "suppressed_checks": bundle.signals[name].suppressed_checks,
            }
            for name in _MONITORED_STREAK_SIGNALS
        }
        supporting_evidence["label_availability"] = {
            "label_coverage_ratio": bundle.label_coverage_ratio,
            "labeled_sample_count": bundle.labeled_sample_count,
            "pending_label_count": bundle.pending_label_count,
            "positive_label_count": bundle.positive_label_count,
            "negative_label_count": bundle.negative_label_count,
            "label_evidence_sufficient": bundle.label_evidence_sufficient,
        }

        alert = Alert(
            batch_id=bundle.batch_id,
            pipeline_id=bundle.pipeline_id,
            model_id=bundle.model_id,
            status=final_status,
            severity=final_severity,
            title=title,
            explanation=explanation,
            triggering_signals=triggering_signals,
            supporting_evidence=supporting_evidence,
            missing_or_insufficient_evidence=list(bundle.missing_or_insufficient_evidence),
            root_cause=diagnostic_preview.root_cause,
            recommended_actions=recommendations,
            structured_recommendations=structured_recs,
            requires_retraining_review=requires_retraining_review,
            previous_status=prev_status,
            transition=transition,
            is_duplicate_ongoing=is_duplicate_ongoing,
            consecutive_windows_in_state=consecutive_in_state,
            metadata={
                "model_version": model_version or self.model_version,
                "policy_rule": policy_rule,
                "candidate_status": candidate_status.value,
                "label_coverage_ratio": bundle.label_coverage_ratio,
                "label_evidence_sufficient": bundle.label_evidence_sufficient,
                "unlabeled_evidence_sufficient": bundle.unlabeled_evidence_sufficient,
                "signal_streaks": current_streaks,
                "normal_signals": normal_signals,
                "false_alarm_avoided": policy_rule.startswith("rule_4_false_alarm_avoided"),
                "next_transition_hint": self._build_next_transition_hint(final_status, bundle),
            },
        )
        alert.diagnostic_report = self.root_cause_analyzer.diagnose(
            bundle=bundle,
            status=final_status,
            severity=final_severity,
            alert_id=alert.alert_id,
            triggering_signals=triggering_signals,
            supporting_evidence=supporting_evidence,
            recommendations=structured_recs,
            requires_retraining_review=requires_retraining_review,
        )

        if self.history_store is not None:
            self.history_store.record_window_and_alert(
                bundle=bundle,
                candidate_status=candidate_status,
                alert=alert,
                active_signals=active_signals,
                clean_for_recovery=clean_for_recovery,
            )

        logger.info(
            "Alert decision batch='%s': status=%s severity=%s rule=%s triggers=%s transition=%s duplicate=%s",
            bundle.batch_id,
            alert.status.value,
            alert.severity.value,
            policy_rule,
            alert.triggering_signals,
            alert.transition,
            alert.is_duplicate_ongoing,
        )
        return alert

    def _apply_policy(
        self,
        bundle: AggregatedSignalsBundle,
        active_signals: list[str],
        current_streaks: dict[str, int],
        prev_status: Optional[AlertStatus] = None,
    ) -> tuple[AlertStatus, AlertSeverity, str]:
        """Determine (AlertStatus, AlertSeverity, rule_name) from normalized evidence."""
        dd = bundle.signals["data_drift"]
        pd_sig = bundle.signals["prediction_drift"]
        dq = bundle.signals["data_quality"]
        perf = bundle.signals["model_performance"]

        if self.config.use_watch_escalation:
            return self._apply_watch_escalation_policy(
                bundle=bundle,
                dd=dd,
                pd_sig=pd_sig,
                dq=dq,
                perf=perf,
                active_signals=active_signals,
                current_streaks=current_streaks,
                prev_status=prev_status,
            )

        # Priority 1: Severe or persistent upstream Data Quality violations
        if dq.adjusted_detected:
            dq_streak = current_streaks["data_quality"]
            severe_dq = dq.severity in {SeverityLevel.HIGH, SeverityLevel.CRITICAL}
            # Explicit immediate-critical paths regardless of persistence_windows_for_warning
            if bundle.label_evidence_sufficient and perf.adjusted_detected:
                return (
                    AlertStatus.CRITICAL,
                    AlertSeverity.CRITICAL,
                    "quality_corrupt_with_confirmed_perf_drop",
                )
            if severe_dq and dq_streak >= self.config.persistence_windows_for_critical:
                return (
                    AlertStatus.CRITICAL,
                    AlertSeverity.CRITICAL,
                    "persistent_severe_data_quality",
                )
            # Non-critical quality WARNING respects persistence_windows_for_warning
            if dq_streak >= self.config.persistence_windows_for_warning:
                sev = AlertSeverity.HIGH if severe_dq else AlertSeverity.MEDIUM
                return AlertStatus.WARNING, sev, "data_quality_issue_detected"
            if bundle.label_evidence_sufficient:
                return (
                    AlertStatus.NORMAL,
                    AlertSeverity.INFO,
                    "transient_quality_signal_below_persistence",
                )
            return (
                AlertStatus.INSUFFICIENT_EVIDENCE,
                AlertSeverity.INFO,
                "transient_quality_signal_pending_labels",
            )

        # Priority 2: Labeled evidence IS sufficient (we can judge true model performance)
        if bundle.label_evidence_sufficient:
            if perf.adjusted_detected:
                perf_streak = current_streaks["model_performance"]
                corroborated = dd.adjusted_detected or pd_sig.adjusted_detected
                severe_perf = perf.severity == SeverityLevel.HIGH
                if (
                    corroborated
                    or severe_perf
                    or perf_streak >= self.config.persistence_windows_for_critical
                ):
                    return (
                        AlertStatus.CRITICAL,
                        AlertSeverity.CRITICAL,
                        "confirmed_performance_degradation",
                    )
                if perf_streak >= self.config.persistence_windows_for_warning:
                    return (
                        AlertStatus.WARNING,
                        AlertSeverity.HIGH,
                        "single_window_moderate_performance_drop",
                    )
                return (
                    AlertStatus.NORMAL,
                    AlertSeverity.INFO,
                    "transient_moderate_perf_drop_below_persistence",
                )

            # Performance healthy, inspect unlabeled drift signals consistently with warning persistence
            drift_count = int(dd.adjusted_detected) + int(pd_sig.adjusted_detected)
            if drift_count >= 2:
                if self._meets_warning_persistence(active_signals, current_streaks):
                    return (
                        AlertStatus.WARNING,
                        AlertSeverity.MEDIUM,
                        "multi_signal_drift_without_performance_drop",
                    )
                return (
                    AlertStatus.NORMAL,
                    AlertSeverity.INFO,
                    "transient_multi_signal_below_persistence",
                )
            if drift_count == 1:
                if self._meets_warning_persistence(active_signals, current_streaks):
                    return (
                        AlertStatus.WARNING,
                        AlertSeverity.LOW,
                        "single_drift_signal_without_performance_drop",
                    )
                return (
                    AlertStatus.NORMAL,
                    AlertSeverity.INFO,
                    "transient_single_signal_below_persistence",
                )

            return AlertStatus.NORMAL, AlertSeverity.NONE, "all_signals_normal_sufficient_labels"

        # Priority 3: Labels are missing or unreliable -> evaluate unlabeled evidence cautiously
        if not bundle.unlabeled_evidence_sufficient:
            return (
                AlertStatus.INSUFFICIENT_EVIDENCE,
                AlertSeverity.INFO,
                "unlabeled_and_labeled_evidence_insufficient",
            )

        # Scenario B: Combined Data Drift + Prediction Drift without sufficient labels
        if dd.adjusted_detected and pd_sig.adjusted_detected:
            combined_streak = min(
                current_streaks["data_drift"],
                current_streaks["prediction_drift"],
            )
            if combined_streak >= self.config.persistence_windows_for_critical:
                return (
                    AlertStatus.CRITICAL,
                    AlertSeverity.HIGH,
                    "persistent_multi_signal_drift_pending_labels",
                )
            if self._meets_warning_persistence(active_signals, current_streaks):
                return (
                    AlertStatus.WARNING,
                    AlertSeverity.HIGH,
                    "multi_signal_unlabeled_drift_pending_labels",
                )
            return (
                AlertStatus.INSUFFICIENT_EVIDENCE,
                AlertSeverity.INFO,
                "transient_multi_signal_unlabeled_below_persistence",
            )

        # Scenario A: Single unlabeled drift signal without sufficient labels
        if dd.adjusted_detected or pd_sig.adjusted_detected:
            if self._meets_warning_persistence(active_signals, current_streaks):
                return (
                    AlertStatus.WARNING,
                    AlertSeverity.MEDIUM,
                    "single_unlabeled_drift_pending_labels",
                )
            return (
                AlertStatus.INSUFFICIENT_EVIDENCE,
                AlertSeverity.INFO,
                "transient_unlabeled_signal_pending_labels",
            )

        # Scenario D & F: Unlabeled checks clean, but label evidence is insufficient ->
        # do NOT claim NORMAL when model performance could have silently degraded.
        return (
            AlertStatus.INSUFFICIENT_EVIDENCE,
            AlertSeverity.INFO,
            "unlabeled_normal_but_labels_insufficient",
        )

    def _apply_watch_escalation_policy(
        self,
        bundle: AggregatedSignalsBundle,
        dd: Any,
        pd_sig: Any,
        dq: Any,
        perf: Any,
        active_signals: list[str],
        current_streaks: dict[str, int],
        prev_status: Optional[AlertStatus],
    ) -> tuple[AlertStatus, AlertSeverity, str]:
        """5-level Stage 1 policy (NORMAL, WATCH, WARNING, CRITICAL, INSUFFICIENT_EVIDENCE)."""
        unlabeled_concerns = int(dd.adjusted_detected) + int(pd_sig.adjusted_detected) + int(dq.adjusted_detected)

        # Rule 3: Sufficient ground-truth labels confirm meaningful model performance degradation -> CRITICAL
        if bundle.label_evidence_sufficient and perf.adjusted_detected:
            return (
                AlertStatus.CRITICAL,
                AlertSeverity.CRITICAL,
                "rule_3_confirmed_performance_degradation",
            )

        # Severe upstream quality corruption confirmed by persistence -> CRITICAL / WARNING
        if dq.adjusted_detected and dq.severity in {SeverityLevel.HIGH, SeverityLevel.CRITICAL}:
            if current_streaks.get("data_quality", 0) >= self.config.persistence_windows_for_critical:
                return (
                    AlertStatus.CRITICAL,
                    AlertSeverity.CRITICAL,
                    "persistent_severe_data_quality",
                )

        # Sufficient ground-truth labels & stable model performance (Rules 4 & 6)
        if bundle.label_evidence_sufficient:
            prior_escalated = prev_status in {AlertStatus.WATCH, AlertStatus.WARNING, AlertStatus.CRITICAL}
            if unlabeled_concerns == 0:
                if prior_escalated:
                    return (
                        AlertStatus.NORMAL,
                        AlertSeverity.NONE,
                        "rule_4_false_alarm_avoided_normal",
                    )
                return (
                    AlertStatus.NORMAL,
                    AlertSeverity.NONE,
                    "rule_6_all_signals_normal_sufficient_labels",
                )
            # Unlabeled drift/quality fired, yet labeled model performance is verified stable
            if prev_status in {AlertStatus.WARNING, AlertStatus.CRITICAL}:
                return (
                    AlertStatus.WATCH,
                    AlertSeverity.LOW,
                    "rule_4_false_alarm_avoided_downgrade_watch",
                )
            if prior_escalated:
                return (
                    AlertStatus.WATCH,
                    AlertSeverity.LOW,
                    "rule_4_false_alarm_avoided_watch_stable_perf",
                )
            if unlabeled_concerns >= self.config.min_signals_for_escalation:
                return (
                    AlertStatus.WARNING,
                    AlertSeverity.MEDIUM,
                    "multi_signal_drift_with_stable_performance",
                )
            return (
                AlertStatus.WATCH,
                AlertSeverity.LOW,
                "single_signal_with_stable_performance",
            )

        # Insufficient labels -> Rule 5, Rule 1 (WATCH), Rule 2 (WARNING)
        if not bundle.unlabeled_evidence_sufficient and unlabeled_concerns == 0:
            return (
                AlertStatus.INSUFFICIENT_EVIDENCE,
                AlertSeverity.INFO,
                "rule_5_insufficient_evidence",
            )

        if unlabeled_concerns >= self.config.min_signals_for_escalation:
            return (
                AlertStatus.WARNING,
                AlertSeverity.HIGH,
                "rule_2_multi_signal_unlabeled_warning",
            )

        if unlabeled_concerns == 1:
            return (
                AlertStatus.WATCH,
                AlertSeverity.LOW,
                "rule_1_single_signal_unlabeled_watch",
            )

        return (
            AlertStatus.INSUFFICIENT_EVIDENCE,
            AlertSeverity.INFO,
            "rule_5_insufficient_evidence",
        )

    @staticmethod
    def _build_next_transition_hint(status: AlertStatus, bundle: AggregatedSignalsBundle) -> str:
        if status == AlertStatus.INSUFFICIENT_EVIDENCE:
            return "Any single drift/quality signal shifts to WATCH; arriving labels with sufficient coverage shift to NORMAL or CRITICAL."
        if status == AlertStatus.WATCH:
            return "A second corroborating signal escalates to WARNING; arriving labels confirming degradation escalate to CRITICAL, while stable labels downgrade to NORMAL (False alarm avoided)."
        if status == AlertStatus.WARNING:
            return "Confirmed performance degradation upon label arrival escalates to CRITICAL; stable labeled performance downgrades to WATCH/NORMAL (False alarm avoided)."
        if status == AlertStatus.CRITICAL:
            return "Sustained clean performance and cleared drift/quality signals recover to NORMAL."
        return "Any unlabeled drift/quality signal moves to WATCH/WARNING pending ground-truth labels."

    def _meets_warning_persistence(
        self,
        active_signals: list[str],
        current_streaks: dict[str, int],
    ) -> bool:
        req = self.config.persistence_windows_for_warning
        return any(current_streaks.get(name, 0) >= req for name in active_signals)

    @staticmethod
    def _format_summary(
        status: AlertStatus,
        triggering_signals: list[str],
        bundle: AggregatedSignalsBundle,
        policy_rule: str,
        transition: Optional[str],
    ) -> tuple[str, str]:
        cov_str = (
            f"{bundle.label_coverage_ratio * 100:.1f}%"
            if bundle.label_coverage_ratio is not None
            else "unavailable"
        )
        prefix = f"[{transition}] " if transition else ""
        if policy_rule.startswith("rule_4_false_alarm_avoided"):
            title = f"{prefix}{status.value} DriftGuard Alert — False alarm avoided"
            explanation = (
                f"False alarm avoided via '{policy_rule}': ground-truth labels arrived and confirmed "
                f"stable model performance (coverage={cov_str}, labeled={bundle.labeled_sample_count}); "
                f"alert resolved/downgraded to {status.value}."
            )
            return title, explanation
        if status == AlertStatus.CRITICAL:
            title = f"{prefix}CRITICAL DriftGuard Alert ({', '.join(triggering_signals)})"
            explanation = (
                f"Escalated to CRITICAL via policy '{policy_rule}'. "
                f"Triggering signals: {triggering_signals}; label coverage={cov_str} "
                f"(labeled={bundle.labeled_sample_count}, pending={bundle.pending_label_count})."
            )
        elif status == AlertStatus.WARNING:
            title = f"{prefix}WARNING DriftGuard Alert ({', '.join(triggering_signals)})"
            explanation = (
                f"Raised WARNING via policy '{policy_rule}'. "
                f"Triggering signals: {triggering_signals}; label coverage={cov_str}."
            )
        elif status == AlertStatus.WATCH:
            title = f"{prefix}WATCH DriftGuard Notice ({', '.join(triggering_signals)})"
            explanation = (
                f"Raised WATCH via policy '{policy_rule}'. "
                f"Single/stable-label monitoring notice on {triggering_signals}; label coverage={cov_str}."
            )
        elif status == AlertStatus.INSUFFICIENT_EVIDENCE:
            title = f"{prefix}INSUFFICIENT_EVIDENCE Monitoring State"
            explanation = (
                f"Marked INSUFFICIENT_EVIDENCE via policy '{policy_rule}'. "
                f"Missing/unreliable evidence: {bundle.missing_or_insufficient_evidence}."
            )
        else:
            title = f"{prefix}NORMAL Monitoring State"
            explanation = (
                f"System NORMAL via policy '{policy_rule}'. "
                f"All active checks normal with label coverage={cov_str} "
                f"(n_labeled={bundle.labeled_sample_count})."
            )
        return title, explanation
