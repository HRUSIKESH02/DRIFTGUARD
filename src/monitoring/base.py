"""Base contracts and structured result types for DriftGuard monitoring detectors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Optional
import uuid

from ..core.results import MonitoringResult, SeverityLevel, SignalType, utc_now


@dataclass(slots=True)
class SignalCheckResult:
    """Structured outcome for a single monitored feature or signal check.

    Separates statistical significance (`statistically_significant`, `p_value`)
    from practical magnitude (`practically_significant`, `effect_size`) so minor
    differences in large samples are not conflated with major operational drift.
    """

    detector_name: str
    signal_name: str
    statistical_method: Optional[str] = None
    test_statistic: Optional[float] = None
    p_value: Optional[float] = None
    effect_size: Optional[float] = None
    configured_threshold: Optional[float] = None
    practical_threshold: Optional[float] = None
    sample_size: int = 0
    reference_sample_size: Optional[int] = None
    statistically_significant: Optional[bool] = None
    practically_significant: Optional[bool] = None
    detected: bool = False
    status: str = "ok"
    severity: SeverityLevel = SeverityLevel.NONE
    explanation: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize signal check result into a JSON-compatible dictionary."""
        raw = asdict(self)
        raw["severity"] = self.severity.value
        return raw


@dataclass(slots=True)
class DetectorReport:
    """Aggregated output produced by an independent DriftGuard monitor detector."""

    detector_name: str
    signal_type: SignalType
    batch_id: str
    detected: bool
    status: str
    sample_size: int
    reference_sample_size: Optional[int] = None
    configured_threshold: Optional[float] = None
    practical_threshold: Optional[float] = None
    summary_score: float = 0.0
    severity: SeverityLevel = SeverityLevel.NONE
    explanation: str = ""
    checks: list[SignalCheckResult] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        """Serialize detector report and child signal checks to a dictionary."""
        return {
            "detector_name": self.detector_name,
            "signal_type": self.signal_type.value,
            "batch_id": self.batch_id,
            "detected": self.detected,
            "status": self.status,
            "sample_size": self.sample_size,
            "reference_sample_size": self.reference_sample_size,
            "configured_threshold": self.configured_threshold,
            "practical_threshold": self.practical_threshold,
            "summary_score": self.summary_score,
            "severity": self.severity.value,
            "explanation": self.explanation,
            "checks": [check.to_dict() for check in self.checks],
            "metadata": dict(self.metadata),
            "timestamp": self.timestamp.isoformat(),
        }

    def to_monitoring_result(self) -> MonitoringResult:
        """Convert this detector report into the core Phase 1 MonitoringResult contract."""
        feature_scores: dict[str, float] = {}
        for check in self.checks:
            if check.effect_size is not None:
                feature_scores[check.signal_name] = float(check.effect_size)
            elif check.test_statistic is not None:
                feature_scores[check.signal_name] = float(check.test_statistic)

        return MonitoringResult(
            batch_id=self.batch_id,
            signal_type=self.signal_type,
            detector_name=self.detector_name,
            score=float(self.summary_score),
            drift_detected=bool(self.detected),
            sample_count=int(self.sample_size),
            threshold=self.configured_threshold,
            severity=self.severity,
            feature_scores=feature_scores,
            metadata={
                "status": self.status,
                "explanation": self.explanation,
                "reference_sample_size": self.reference_sample_size,
                "practical_threshold": self.practical_threshold,
                "checks": [check.to_dict() for check in self.checks],
                **self.metadata,
            },
            timestamp=self.timestamp,
        )


def make_batch_id(prefix: str = "mon") -> str:
    """Generate a unique batch identifier when caller omits batch_id."""
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


class BaseMonitorDetector(ABC):
    """Abstract interface shared by independent Phase 4 monitoring detectors."""

    detector_name: str = "base_detector"
    signal_type: SignalType = SignalType.DATA_DRIFT

    @abstractmethod
    def detect(self, *args: Any, **kwargs: Any) -> DetectorReport:
        """Evaluate incoming data or predictions and return a structured DetectorReport."""
