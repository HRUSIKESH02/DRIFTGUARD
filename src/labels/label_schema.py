"""Structured schemas for delayed and partial label management in DriftGuard."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from ..streaming.event_schema import ProcessedStreamEvent, sanitize_scalar


def parse_iso_timestamp(value: str | datetime) -> datetime:
    """Parse an ISO-8601 timestamp string or datetime into timezone-aware UTC."""
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str) and value.strip():
        normalized = value.strip()
        if normalized.endswith("Z"):
            normalized = normalized[:-1] + "+00:00"
        dt = datetime.fromisoformat(normalized)
    else:
        raise ValueError(f"Invalid ISO timestamp value: {value!r}")

    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class LabelIngestOutcome(str, Enum):
    """Possible outcomes when submitting a ground-truth label to the LabelStore."""

    MATCHED = "matched"
    DUPLICATE = "duplicate"
    UNKNOWN_EVENT_ID = "unknown_event_id"
    INVALID_LABEL = "invalid_label"


@dataclass(slots=True)
class StoredPredictionRecord:
    """Persisted prediction entry awaiting or matched with a ground-truth label."""

    event_id: str
    prediction_timestamp: str
    model_name: str
    adapter_type: str
    prediction: Any
    prediction_probability: Optional[float] = None
    class_probabilities: Optional[list[float]] = None
    customer_id: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_processed_event(
        cls,
        event: ProcessedStreamEvent,
        id_column: Optional[str] = "customerID",
        use_processing_timestamp: bool = True,
    ) -> "StoredPredictionRecord":
        """Create a StoredPredictionRecord from a Phase 3 ProcessedStreamEvent."""
        customer_id = (
            sanitize_scalar(event.customer_features.get(id_column))
            if id_column and isinstance(event.customer_features, dict)
            else None
        )
        pred_ts = (
            event.processing_timestamp
            if use_processing_timestamp and event.processing_timestamp
            else event.event_timestamp
        )
        return cls(
            event_id=event.event_id,
            prediction_timestamp=pred_ts,
            model_name=event.model_name,
            adapter_type=event.adapter_type,
            prediction=sanitize_scalar(event.prediction),
            prediction_probability=event.prediction_probability,
            class_probabilities=(
                list(event.class_probabilities)
                if event.class_probabilities is not None
                else None
            ),
            customer_id=str(customer_id) if customer_id is not None else None,
            metadata={"event_timestamp": event.event_timestamp},
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize record to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(slots=True)
class LabelSubmissionResult:
    """Outcome returned for a single ground-truth label ingestion attempt."""

    event_id: str
    outcome: LabelIngestOutcome
    arrival_timestamp: str
    encoded_label: Optional[Any] = None
    raw_label: Optional[Any] = None
    delay_seconds: Optional[float] = None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize submission outcome to a JSON-compatible dictionary."""
        raw = asdict(self)
        raw["outcome"] = self.outcome.value
        return raw


@dataclass(slots=True)
class LabelBatchIngestionSummary:
    """Aggregate counters for a batch of submitted ground-truth labels."""

    total_submitted: int
    matched: int
    duplicate: int
    unknown_event_id: int
    invalid_label: int
    results: list[LabelSubmissionResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize summary counts without duplicating large lists unless requested."""
        return {
            "total_submitted": self.total_submitted,
            "matched": self.matched,
            "duplicate": self.duplicate,
            "unknown_event_id": self.unknown_event_id,
            "invalid_label": self.invalid_label,
        }


@dataclass(slots=True)
class MatchedLabeledRecord:
    """Prediction paired with its validated ground-truth label and delay metadata."""

    event_id: str
    prediction_timestamp: str
    label_arrival_timestamp: str
    delay_seconds: float
    model_name: str
    adapter_type: str
    prediction: Any
    encoded_label: Any
    raw_label: Any
    prediction_probability: Optional[float] = None
    class_probabilities: Optional[list[float]] = None
    customer_id: Optional[str] = None
    source: str = "ground_truth"

    def to_dict(self) -> dict[str, Any]:
        """Serialize matched record to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(slots=True)
class LabelAvailabilityReport:
    """Summary of label coverage, pending records, rejections, and arrival delays."""

    total_predictions: int
    labels_received: int
    pending_labels: int
    label_coverage_ratio: float
    label_coverage_pct: float
    duplicate_labels: int
    invalid_labels: int
    unknown_event_ids: int
    total_label_attempts: int
    average_delay_seconds: Optional[float]
    median_delay_seconds: Optional[float]
    min_delay_seconds: Optional[float] = None
    max_delay_seconds: Optional[float] = None
    coverage_threshold: float = 0.2
    coverage_sufficient: bool = False
    explanation: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize availability and delay metrics to a dictionary."""
        return asdict(self)


@dataclass(slots=True)
class PerformanceMetricsResult:
    """Structured classification metrics computed strictly on matched valid labels."""

    sample_count: int
    pending_excluded_count: int
    accuracy: Optional[float]
    precision: Optional[float]
    recall: Optional[float]
    f1_score: Optional[float]
    roc_auc: Optional[float]
    confusion_matrix: list[list[int]]
    class_labels: list[Any]
    is_binary: bool
    single_class_window: bool
    sufficient_samples: bool
    min_sample_size: int
    roc_auc_reason: Optional[str] = None
    positive_rate: Optional[float] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize evaluation metrics to a JSON-compatible dictionary."""
        return asdict(self)
