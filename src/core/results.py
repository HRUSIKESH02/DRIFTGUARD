"""Common data structures for monitoring results, alerts, predictions, and schema validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional
import uuid

import numpy as np


def utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class SignalType(str, Enum):
    """Types of monitoring signals produced by DriftGuard detectors."""

    DATA_DRIFT = "data_drift"
    PREDICTION_DRIFT = "prediction_drift"
    DATA_QUALITY = "data_quality"
    MODEL_PERFORMANCE = "model_performance"
    CONCEPT_DRIFT = "concept_drift"


class SeverityLevel(str, Enum):
    """Severity levels for individual monitoring signals."""

    NONE = "none"
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class AlertLevel(str, Enum):
    """Escalation levels produced by the multi-signal alert engine."""

    NONE = "none"
    WATCH = "watch"
    WARNING = "warning"
    ESCALATED = "escalated"
    CRITICAL = "critical"


class FeatureDataType(str, Enum):
    """Expected logical data types for schema validation."""

    NUMERIC = "numeric"
    INTEGER = "integer"
    FLOAT = "float"
    CATEGORICAL = "categorical"
    STRING = "string"
    BOOLEAN = "boolean"


@dataclass(slots=True)
class MonitoringResult:
    """Standardized output produced by any DriftGuard monitoring detector."""

    batch_id: str
    signal_type: SignalType
    detector_name: str
    score: float
    drift_detected: bool
    sample_count: int
    threshold: Optional[float] = None
    severity: SeverityLevel = SeverityLevel.NONE
    window_start: Optional[int] = None
    window_end: Optional[int] = None
    feature_scores: dict[str, float] = field(default_factory=dict)
    label_coverage: Optional[float] = None
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=utc_now)

    def __post_init__(self) -> None:
        if self.sample_count < 0:
            raise ValueError("sample_count must be non-negative.")
        if self.label_coverage is not None and not (0.0 <= self.label_coverage <= 1.0):
            raise ValueError("label_coverage must be within [0.0, 1.0].")

    def to_dict(self) -> dict[str, Any]:
        """Serialize the monitoring result to a JSON-compatible dictionary."""
        data = asdict(self)
        data["signal_type"] = self.signal_type.value
        data["severity"] = self.severity.value
        data["timestamp"] = self.timestamp.isoformat()
        return data


@dataclass(slots=True)
class AlertResult:
    """Standardized alert and escalation decision across monitoring signals."""

    batch_id: str
    level: AlertLevel
    title: str
    message: str
    triggered_signals: list[SignalType] = field(default_factory=list)
    contributing_results: list[MonitoringResult] = field(default_factory=list)
    label_availability_ratio: Optional[float] = None
    recommended_actions: list[str] = field(default_factory=list)
    root_cause_hints: list[str] = field(default_factory=list)
    requires_retraining: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    alert_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = field(default_factory=utc_now)

    def __post_init__(self) -> None:
        if self.label_availability_ratio is not None and not (
            0.0 <= self.label_availability_ratio <= 1.0
        ):
            raise ValueError("label_availability_ratio must be within [0.0, 1.0].")

    def to_dict(self) -> dict[str, Any]:
        """Serialize the alert result to a JSON-compatible dictionary."""
        return {
            "alert_id": self.alert_id,
            "timestamp": self.timestamp.isoformat(),
            "batch_id": self.batch_id,
            "level": self.level.value,
            "title": self.title,
            "message": self.message,
            "triggered_signals": [signal.value for signal in self.triggered_signals],
            "contributing_results": [res.to_dict() for res in self.contributing_results],
            "label_availability_ratio": self.label_availability_ratio,
            "recommended_actions": list(self.recommended_actions),
            "root_cause_hints": list(self.root_cause_hints),
            "requires_retraining": self.requires_retraining,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True, slots=True)
class FeatureSpec:
    """Schema specification for a single dataset column."""

    name: str
    dtype: FeatureDataType
    required: bool = True
    nullable: bool = False
    allowed_values: Optional[tuple[Any, ...]] = None
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    coerce_numeric: bool = False


@dataclass(frozen=True, slots=True)
class DatasetSchema:
    """Schema contract describing expected structure of an ingested dataset."""

    name: str
    features: tuple[FeatureSpec, ...]
    target_column: Optional[str] = None
    id_column: Optional[str] = None
    allow_extra_columns: bool = False

    @property
    def required_columns(self) -> list[str]:
        """Return all columns marked as required."""
        return [spec.name for spec in self.features if spec.required]

    @property
    def feature_columns(self) -> list[str]:
        """Return feature column names excluding identifier and target columns."""
        excluded = {col for col in (self.target_column, self.id_column) if col}
        return [spec.name for spec in self.features if spec.name not in excluded]


@dataclass(slots=True)
class ValidationIssue:
    """Represents a single schema or data quality finding."""

    code: str
    severity: str
    message: str
    column: Optional[str] = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the validation issue to a dictionary."""
        return asdict(self)


@dataclass(slots=True)
class ValidationReport:
    """Structured outcome of validating an ingested DataFrame against a schema."""

    dataset_name: str
    is_valid: bool
    row_count: int
    column_count: int
    missing_counts: dict[str, int] = field(default_factory=dict)
    missing_ratios: dict[str, float] = field(default_factory=dict)
    inferred_dtypes: dict[str, str] = field(default_factory=dict)
    issues: list[ValidationIssue] = field(default_factory=list)
    checked_at: datetime = field(default_factory=utc_now)

    @property
    def errors(self) -> list[ValidationIssue]:
        """Return only error-level validation issues."""
        return [issue for issue in self.issues if issue.severity == "error"]

    @property
    def warnings(self) -> list[ValidationIssue]:
        """Return only warning-level validation issues."""
        return [issue for issue in self.issues if issue.severity == "warning"]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the validation report to a JSON-compatible dictionary."""
        return {
            "dataset_name": self.dataset_name,
            "is_valid": self.is_valid,
            "row_count": self.row_count,
            "column_count": self.column_count,
            "missing_counts": dict(self.missing_counts),
            "missing_ratios": dict(self.missing_ratios),
            "inferred_dtypes": dict(self.inferred_dtypes),
            "issues": [issue.to_dict() for issue in self.issues],
            "checked_at": self.checked_at.isoformat(),
        }


@dataclass(slots=True)
class PredictionOutput:
    """Container bundling model predictions and optional class probabilities."""

    predictions: np.ndarray
    probabilities: Optional[np.ndarray] = None
    model_name: str = ""
    adapter_type: str = ""
