"""Event schemas and structured output containers for DriftGuard streaming."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from typing import Any, Optional
import uuid

import numpy as np
import pandas as pd


def utc_now_iso() -> str:
    """Return current UTC timestamp formatted as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def generate_event_id() -> str:
    """Return a globally unique streaming event identifier."""
    return f"evt-{uuid.uuid4().hex}"


def sanitize_scalar(value: Any) -> Any:
    """Convert numpy/pandas values to strict JSON-safe Python scalars."""
    if value is None:
        return None
    if isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        return None if np.isnan(value) or np.isinf(value) else value
    if isinstance(value, np.generic):
        return sanitize_scalar(value.item())
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def sanitize_feature_dict(features: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow-copied feature dictionary with JSON-safe scalar values."""
    return {str(key): sanitize_scalar(val) for key, val in features.items()}


@dataclass(slots=True)
class StreamEvent:
    """Incoming unpredicted streaming record emitted by a producer.

    Ground-truth labels, if available from a replay dataset, are carried in
    `ground_truth_label` separately from `features` so they are never mixed
    with model inputs or predictions.
    """

    event_id: str
    event_timestamp: str
    features: dict[str, Any]
    ground_truth_label: Optional[Any] = None
    source_index: Optional[int] = None

    def __post_init__(self) -> None:
        if not isinstance(self.event_id, str) or not self.event_id.strip():
            raise ValueError("StreamEvent.event_id must be a non-empty string.")
        if not isinstance(self.event_timestamp, str) or not self.event_timestamp.strip():
            raise ValueError("StreamEvent.event_timestamp must be a non-empty string.")
        if not isinstance(self.features, dict) or not self.features:
            raise ValueError("StreamEvent.features must be a non-empty dictionary.")
        self.features = sanitize_feature_dict(self.features)
        self.ground_truth_label = sanitize_scalar(self.ground_truth_label)

    def to_dict(self, include_ground_truth: bool = True) -> dict[str, Any]:
        """Serialize the raw stream event to a dictionary."""
        payload: dict[str, Any] = {
            "event_id": self.event_id,
            "event_timestamp": self.event_timestamp,
            "features": dict(self.features),
            "source_index": self.source_index,
        }
        if include_ground_truth:
            payload["ground_truth_label"] = self.ground_truth_label
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "StreamEvent":
        """Reconstruct a StreamEvent from a raw dictionary payload."""
        if not isinstance(payload, dict):
            raise ValueError(f"Expected dict payload for StreamEvent, got {type(payload).__name__}.")
        return cls(
            event_id=payload.get("event_id", ""),
            event_timestamp=payload.get("event_timestamp", ""),
            features=payload.get("features", {}),
            ground_truth_label=payload.get("ground_truth_label"),
            source_index=payload.get("source_index"),
        )


@dataclass(slots=True)
class ProcessedStreamEvent:
    """Structured prediction output for a successfully processed streaming event."""

    event_id: str
    event_timestamp: str
    customer_features: dict[str, Any]
    prediction: Any
    prediction_probability: Optional[float]
    processing_timestamp: str
    model_name: str
    adapter_type: str
    class_probabilities: Optional[list[float]] = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize processed event to a JSONL-ready dictionary."""
        return {
            "event_id": self.event_id,
            "event_timestamp": self.event_timestamp,
            "processing_timestamp": self.processing_timestamp,
            "model_name": self.model_name,
            "adapter_type": self.adapter_type,
            "customer_features": dict(self.customer_features),
            "prediction": sanitize_scalar(self.prediction),
            "prediction_probability": (
                None
                if self.prediction_probability is None
                else float(self.prediction_probability)
            ),
            "class_probabilities": (
                None
                if self.class_probabilities is None
                else [float(p) for p in self.class_probabilities]
            ),
        }

    def to_csv_row(self) -> dict[str, Any]:
        """Serialize processed event into a flat row compatible with CSV writers."""
        return {
            "event_id": self.event_id,
            "event_timestamp": self.event_timestamp,
            "processing_timestamp": self.processing_timestamp,
            "model_name": self.model_name,
            "adapter_type": self.adapter_type,
            "prediction": sanitize_scalar(self.prediction),
            "prediction_probability": (
                None
                if self.prediction_probability is None
                else float(self.prediction_probability)
            ),
            "class_probabilities": (
                None
                if self.class_probabilities is None
                else json.dumps([float(p) for p in self.class_probabilities])
            ),
            "customer_features": json.dumps(self.customer_features),
        }


@dataclass(slots=True)
class GroundTruthRecord:
    """Ground-truth label stored separately from model predictions."""

    event_id: str
    event_timestamp: str
    customer_id: Optional[str]
    target_column: str
    ground_truth_label: Any

    def to_dict(self) -> dict[str, Any]:
        """Serialize ground-truth label record to a JSON/CSV-ready dictionary."""
        return {
            "event_id": self.event_id,
            "event_timestamp": self.event_timestamp,
            "customer_id": sanitize_scalar(self.customer_id),
            "target_column": self.target_column,
            "ground_truth_label": sanitize_scalar(self.ground_truth_label),
        }


@dataclass(slots=True)
class FailedStreamEvent:
    """Dead-letter record describing an invalid or unprocessable stream event."""

    event_id: str
    event_timestamp: str
    processing_timestamp: str
    error_type: str
    error_message: str
    raw_features: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize failure metadata to a JSONL-ready dictionary."""
        return {
            "event_id": self.event_id,
            "event_timestamp": self.event_timestamp,
            "processing_timestamp": self.processing_timestamp,
            "error_type": self.error_type,
            "error_message": self.error_message,
            "raw_features": sanitize_feature_dict(self.raw_features),
        }

    def to_csv_row(self) -> dict[str, Any]:
        """Serialize failure metadata into a flat CSV-compatible dictionary."""
        return {
            "event_id": self.event_id,
            "event_timestamp": self.event_timestamp,
            "processing_timestamp": self.processing_timestamp,
            "error_type": self.error_type,
            "error_message": self.error_message,
            "raw_features": json.dumps(sanitize_feature_dict(self.raw_features)),
        }


@dataclass(slots=True)
class BatchProcessingResult:
    """Result returned by StreamingConsumer.process_batch()."""

    processed: list[ProcessedStreamEvent] = field(default_factory=list)
    failed: list[FailedStreamEvent] = field(default_factory=list)
    labels: list[GroundTruthRecord] = field(default_factory=list)

    @property
    def received_count(self) -> int:
        """Total records received in the batch."""
        return len(self.processed) + len(self.failed)


@dataclass(slots=True)
class StreamRunSummary:
    """Summary metrics reported after consuming a stream."""

    records_received: int
    records_processed: int
    records_failed: int
    batches_processed: int
    duration_seconds: float
    prediction_counts: dict[str, int]
    mean_prediction_probability: Optional[float]
    predictions_output_path: Optional[str]
    labels_output_path: Optional[str]
    failed_events_output_path: Optional[str]
    stopped_early: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Convert stream run summary to a JSON-serializable dictionary."""
        return asdict(self)
