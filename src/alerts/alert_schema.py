"""Structured alert, evidence, diagnostic, and severity schemas for Phase 6."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Optional
import uuid

from ..core.results import AlertLevel, AlertResult, SeverityLevel, SignalType, utc_now


class AlertStatus(str, Enum):
    """Overall monitoring state produced by the label-aware escalation engine."""

    NORMAL = "NORMAL"
    WATCH = "WATCH"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


class AlertSeverity(str, Enum):
    """Fine-grained alert severity level paired with AlertStatus."""

    NONE = "none"
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class SignalReliabilityStatus(str, Enum):
    """Reliability qualification of an incoming detector signal at aggregation time."""

    RELIABLE = "reliable"
    LOW_COVERAGE = "low_coverage"
    INSUFFICIENT_SAMPLES = "insufficient_samples"
    INSUFFICIENT_CLASS_SUPPORT = "insufficient_class_support"
    SINGLE_CLASS_WINDOW = "single_class_window"
    MISSING = "missing"


class EvidenceQualityLevel(str, Enum):
    """Overall strength of diagnostic evidence backing an alert decision."""

    STRONG = "strong_statistical_evidence"
    WEAK_OR_BORDERLINE = "weak_or_borderline_evidence"
    INSUFFICIENT = "insufficient_evidence"


@dataclass(slots=True)
class NormalizedSignal:
    """Normalized, uncertainty-aware signal evaluated by SignalAggregator."""

    signal_name: str
    signal_type: SignalType
    detector_name: str
    batch_id: str
    present: bool
    reliability: SignalReliabilityStatus
    raw_detected: bool
    adjusted_detected: bool
    severity: SeverityLevel
    effect_score: float
    confidence_weight: float
    sample_size: int
    supporting_checks: list[dict[str, Any]] = field(default_factory=list)
    suppressed_checks: list[dict[str, Any]] = field(default_factory=list)
    explanation: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        """Serialize normalized signal to a JSON-compatible dictionary."""
        return {
            "signal_name": self.signal_name,
            "signal_type": self.signal_type.value,
            "detector_name": self.detector_name,
            "batch_id": self.batch_id,
            "present": self.present,
            "reliability": self.reliability.value,
            "raw_detected": self.raw_detected,
            "adjusted_detected": self.adjusted_detected,
            "severity": self.severity.value,
            "effect_score": float(self.effect_score),
            "confidence_weight": float(self.confidence_weight),
            "sample_size": int(self.sample_size),
            "supporting_checks": list(self.supporting_checks),
            "suppressed_checks": list(self.suppressed_checks),
            "explanation": self.explanation,
            "metadata": dict(self.metadata),
            "timestamp": self.timestamp.isoformat(),
        }


@dataclass(slots=True)
class AggregatedSignalsBundle:
    """All normalized Phase 4 and Phase 5 monitoring signals for one window."""

    batch_id: str
    signals: dict[str, NormalizedSignal]
    label_coverage_ratio: Optional[float]
    labeled_sample_count: int
    pending_label_count: int
    positive_label_count: Optional[int]
    negative_label_count: Optional[int]
    label_evidence_sufficient: bool
    unlabeled_evidence_sufficient: bool
    missing_or_insufficient_evidence: list[str] = field(default_factory=list)
    pipeline_id: str = "default"
    model_id: str = "default"
    timestamp: datetime = field(default_factory=utc_now)

    def get(self, signal_name: str) -> Optional[NormalizedSignal]:
        """Return NormalizedSignal by canonical signal name if present."""
        return self.signals.get(signal_name)

    def to_dict(self) -> dict[str, Any]:
        """Serialize bundle into a JSON-compatible dictionary."""
        return {
            "batch_id": self.batch_id,
            "pipeline_id": self.pipeline_id,
            "model_id": self.model_id,
            "signals": {k: v.to_dict() for k, v in self.signals.items()},
            "label_coverage_ratio": self.label_coverage_ratio,
            "labeled_sample_count": self.labeled_sample_count,
            "pending_label_count": self.pending_label_count,
            "positive_label_count": self.positive_label_count,
            "negative_label_count": self.negative_label_count,
            "label_evidence_sufficient": self.label_evidence_sufficient,
            "unlabeled_evidence_sufficient": self.unlabeled_evidence_sufficient,
            "missing_or_insufficient_evidence": list(self.missing_or_insufficient_evidence),
            "timestamp": self.timestamp.isoformat(),
        }


@dataclass(slots=True)
class RootCauseDiagnostic:
    """Evidence-grounded diagnostic breakdown separating facts from hypotheses."""

    observed_evidence: list[str] = field(default_factory=list)
    possible_explanations: list[str] = field(default_factory=list)
    confirmed_facts: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize root-cause diagnostic structure to a dictionary."""
        return asdict(self)


@dataclass(slots=True)
class SignalContribution:
    """Ranked signal contribution backing a DriftGuard diagnostic report."""

    signal_name: str
    role: str
    detected: bool
    reliability: str
    severity: str
    effect_score: float
    confidence_weight: float
    sample_size: int
    summary: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize signal contribution to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(slots=True)
class AffectedFeatureDiagnostic:
    """Ranked feature-level drift summary combining statistical and practical evidence."""

    feature_name: str
    feature_type: str
    statistical_method: str
    test_statistic: Optional[float]
    p_value: Optional[float]
    fdr_q_value: Optional[float]
    effect_size: float
    rank_score: float
    reference_sample_size: Optional[int]
    incoming_sample_size: int
    summary: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize feature-level diagnostic to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(slots=True)
class RecommendationItem:
    """Structured, non-destructive operator action tied to observed evidence."""

    recommendation: str
    reason: str
    supporting_signal: str
    priority: str
    next_investigation_step: str
    supporting_evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize recommendation item to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(slots=True)
class DiagnosticReport:
    """Dashboard/API-ready structured diagnostic explainability payload (Phase 7)."""

    alert_id: str
    batch_id: str
    pipeline_id: str
    model_id: str
    status: str
    severity: str
    primary_diagnosis: str
    evidence_quality: str
    evidence_quality_reason: str
    primary_contributing_signal: Optional[str] = None
    secondary_contributing_signals: list[str] = field(default_factory=list)
    contributing_signals: list[SignalContribution] = field(default_factory=list)
    affected_features: list[AffectedFeatureDiagnostic] = field(default_factory=list)
    affected_quality_columns: dict[str, Any] = field(default_factory=dict)
    performance_summary: dict[str, Any] = field(default_factory=dict)
    supporting_evidence: dict[str, Any] = field(default_factory=dict)
    label_availability: dict[str, Any] = field(default_factory=dict)
    diagnostic_limitations: list[str] = field(default_factory=list)
    root_cause: RootCauseDiagnostic = field(default_factory=RootCauseDiagnostic)
    recommendations: list[RecommendationItem] = field(default_factory=list)
    requires_retraining_review: bool = False
    timestamp: datetime = field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        """Serialize full Phase 7 diagnostic report to a JSON-compatible dictionary."""
        return {
            "alert_id": self.alert_id,
            "batch_id": self.batch_id,
            "pipeline_id": self.pipeline_id,
            "model_id": self.model_id,
            "status": self.status,
            "severity": self.severity,
            "primary_diagnosis": self.primary_diagnosis,
            "evidence_quality": self.evidence_quality,
            "evidence_quality_reason": self.evidence_quality_reason,
            "primary_contributing_signal": self.primary_contributing_signal,
            "secondary_contributing_signals": list(self.secondary_contributing_signals),
            "contributing_signals": [s.to_dict() for s in self.contributing_signals],
            "affected_features": [f.to_dict() for f in self.affected_features],
            "affected_quality_columns": dict(self.affected_quality_columns),
            "performance_summary": dict(self.performance_summary),
            "supporting_evidence": dict(self.supporting_evidence),
            "label_availability": dict(self.label_availability),
            "diagnostic_limitations": list(self.diagnostic_limitations),
            "root_cause": self.root_cause.to_dict(),
            "recommendations": [r.to_dict() for r in self.recommendations],
            "requires_retraining_review": self.requires_retraining_review,
            "timestamp": self.timestamp.isoformat(),
        }


_STATUS_TO_ALERT_LEVEL: dict[AlertStatus, AlertLevel] = {
    AlertStatus.NORMAL: AlertLevel.NONE,
    AlertStatus.WATCH: AlertLevel.WATCH,
    AlertStatus.INSUFFICIENT_EVIDENCE: AlertLevel.WATCH,
    AlertStatus.WARNING: AlertLevel.WARNING,
    AlertStatus.CRITICAL: AlertLevel.CRITICAL,
}

_SIGNAL_TO_CORE_TYPE: dict[str, SignalType] = {
    "data_drift": SignalType.DATA_DRIFT,
    "prediction_drift": SignalType.PREDICTION_DRIFT,
    "data_quality": SignalType.DATA_QUALITY,
    "model_performance": SignalType.MODEL_PERFORMANCE,
    "label_availability": SignalType.MODEL_PERFORMANCE,
}


@dataclass(slots=True)
class Alert:
    """Complete label-aware multi-signal alert produced by AlertEscalationEngine."""

    batch_id: str
    status: AlertStatus
    severity: AlertSeverity
    title: str
    explanation: str
    triggering_signals: list[str] = field(default_factory=list)
    supporting_evidence: dict[str, Any] = field(default_factory=dict)
    missing_or_insufficient_evidence: list[str] = field(default_factory=list)
    root_cause: RootCauseDiagnostic = field(default_factory=RootCauseDiagnostic)
    recommended_actions: list[str] = field(default_factory=list)
    structured_recommendations: list[RecommendationItem] = field(default_factory=list)
    diagnostic_report: Optional[DiagnosticReport] = None
    requires_retraining_review: bool = False
    pipeline_id: str = "default"
    model_id: str = "default"
    previous_status: Optional[AlertStatus] = None
    transition: Optional[str] = None
    is_duplicate_ongoing: bool = False
    consecutive_windows_in_state: int = 1
    metadata: dict[str, Any] = field(default_factory=dict)
    alert_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        """Serialize Phase 6 Alert into a JSON-compatible dictionary."""
        return {
            "alert_id": self.alert_id,
            "batch_id": self.batch_id,
            "pipeline_id": self.pipeline_id,
            "model_id": self.model_id,
            "timestamp": self.timestamp.isoformat(),
            "status": self.status.value,
            "severity": self.severity.value,
            "title": self.title,
            "explanation": self.explanation,
            "previous_status": self.previous_status.value if self.previous_status else None,
            "transition": self.transition,
            "is_duplicate_ongoing": self.is_duplicate_ongoing,
            "consecutive_windows_in_state": self.consecutive_windows_in_state,
            "triggering_signals": list(self.triggering_signals),
            "supporting_evidence": dict(self.supporting_evidence),
            "missing_or_insufficient_evidence": list(self.missing_or_insufficient_evidence),
            "root_cause": self.root_cause.to_dict(),
            "recommended_actions": list(self.recommended_actions),
            "structured_recommendations": [
                item.to_dict() for item in self.structured_recommendations
            ],
            "diagnostic_report": (
                self.diagnostic_report.to_dict()
                if self.diagnostic_report is not None
                else None
            ),
            "requires_retraining_review": self.requires_retraining_review,
            "metadata": dict(self.metadata),
        }

    def to_core_alert_result(self) -> AlertResult:
        """Convert to the Phase 1 core AlertResult interface for downstream interoperability."""
        mapped_signals: list[SignalType] = []
        for name in self.triggering_signals:
            sig_type = _SIGNAL_TO_CORE_TYPE.get(name)
            if sig_type is not None and sig_type not in mapped_signals:
                mapped_signals.append(sig_type)

        hints = list(self.root_cause.confirmed_facts) + list(self.root_cause.possible_explanations)
        cov = self.metadata.get("label_coverage_ratio")
        return AlertResult(
            batch_id=self.batch_id,
            level=_STATUS_TO_ALERT_LEVEL[self.status],
            title=self.title,
            message=self.explanation,
            triggered_signals=mapped_signals,
            contributing_results=[],
            label_availability_ratio=float(cov) if cov is not None else None,
            recommended_actions=list(self.recommended_actions),
            root_cause_hints=hints,
            requires_retraining=self.requires_retraining_review,
            metadata={
                "phase6_status": self.status.value,
                "phase6_severity": self.severity.value,
                "transition": self.transition,
                "is_duplicate_ongoing": self.is_duplicate_ongoing,
                "missing_or_insufficient_evidence": list(self.missing_or_insufficient_evidence),
                **self.metadata,
            },
            alert_id=self.alert_id,
            timestamp=self.timestamp,
        )
