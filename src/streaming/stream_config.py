"""Streaming configuration structures and validation for DriftGuard."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

from ..core.config import DriftGuardConfig
from ..core.exceptions import ConfigurationError

_VALID_DELIVERY_MODES = {"record", "batch"}
_VALID_OUTPUT_FORMATS = {"jsonl", "csv"}


@dataclass(slots=True)
class StreamConfig:
    """Configuration controlling streaming producer emission and consumer output."""

    delivery_mode: str = "batch"
    batch_size: int = 25
    arrival_interval_seconds: float = 0.0
    max_records: Optional[int] = None
    loop: bool = False
    output_format: str = "jsonl"
    predictions_output_file: Path = Path("data/incoming/stream_predictions.jsonl")
    labels_output_file: Path = Path("data/incoming/stream_labels.jsonl")
    failed_events_file: Path = Path("data/incoming/stream_failed_events.jsonl")
    overwrite_output: bool = True
    replay_held_out_only: bool = True
    adapter_type: str = "sklearn"
    model_name: str = "baseline_churn_model"
    model_path: Path = Path("models/baseline_model.joblib")
    dataset_path: Path = Path("data/reference/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    target_column: str = "Churn"
    id_column: Optional[str] = "customerID"
    strict_schema: bool = True
    allow_missing_total_charges: bool = True
    random_state: int = 42
    train_ratio: float = 0.6
    val_ratio: float = 0.2
    test_ratio: float = 0.2

    def __post_init__(self) -> None:
        self.delivery_mode = str(self.delivery_mode).strip().lower()
        self.output_format = str(self.output_format).strip().lower()
        self.adapter_type = str(self.adapter_type).strip().lower()
        self.predictions_output_file = Path(self.predictions_output_file)
        self.labels_output_file = Path(self.labels_output_file)
        self.failed_events_file = Path(self.failed_events_file)
        self.model_path = Path(self.model_path)
        self.dataset_path = Path(self.dataset_path)
        self.validate()

    def validate(self) -> None:
        """Validate streaming runtime parameters and raise ConfigurationError on mismatch."""
        if self.delivery_mode not in _VALID_DELIVERY_MODES:
            raise ConfigurationError(
                f"Invalid streaming delivery_mode '{self.delivery_mode}'. "
                f"Expected one of: {sorted(_VALID_DELIVERY_MODES)}."
            )
        if self.batch_size < 1:
            raise ConfigurationError(
                f"streaming batch_size must be at least 1, got {self.batch_size}."
            )
        if self.arrival_interval_seconds < 0.0:
            raise ConfigurationError(
                "streaming arrival_interval_seconds cannot be negative, "
                f"got {self.arrival_interval_seconds}."
            )
        if self.max_records is not None and self.max_records < 1:
            raise ConfigurationError(
                f"streaming max_records must be >= 1 when set, got {self.max_records}."
            )
        if self.output_format not in _VALID_OUTPUT_FORMATS:
            raise ConfigurationError(
                f"Invalid streaming output_format '{self.output_format}'. "
                f"Expected one of: {sorted(_VALID_OUTPUT_FORMATS)}."
            )
        if not self.target_column.strip():
            raise ConfigurationError("streaming target_column cannot be empty.")

        ratio_sum = self.train_ratio + self.val_ratio + self.test_ratio
        if min(self.train_ratio, self.val_ratio, self.test_ratio) <= 0.0 or abs(ratio_sum - 1.0) > 1e-5:
            raise ConfigurationError(
                "streaming split ratios (train_ratio, val_ratio, test_ratio) "
                "must be positive and sum to 1.0."
            )

    @property
    def effective_batch_size(self) -> int:
        """Return 1 in record mode or configured batch_size in batch mode."""
        return 1 if self.delivery_mode == "record" else self.batch_size

    @classmethod
    def from_driftguard_config(
        cls,
        config: DriftGuardConfig,
        **overrides: Any,
    ) -> "StreamConfig":
        """Build a StreamConfig derived from a validated DriftGuardConfig."""
        stream_cfg = config.streaming
        output_format = str(
            overrides.get("output_format", stream_cfg.output_format)
        ).strip().lower()

        def _default_ext_path(default_path: Path, stem: str) -> Path:
            if output_format == "csv" and default_path.suffix.lower() != ".csv":
                return default_path.with_name(f"{stem}.csv")
            if output_format == "jsonl" and default_path.suffix.lower() != ".jsonl":
                return default_path.with_name(f"{stem}.jsonl")
            return default_path

        params: dict[str, Any] = {
            "delivery_mode": stream_cfg.delivery_mode,
            "batch_size": stream_cfg.batch_size,
            "arrival_interval_seconds": stream_cfg.arrival_interval_seconds,
            "max_records": stream_cfg.max_records,
            "loop": stream_cfg.loop,
            "output_format": output_format,
            "predictions_output_file": _default_ext_path(
                stream_cfg.predictions_output_file, "stream_predictions"
            ),
            "labels_output_file": _default_ext_path(
                stream_cfg.labels_output_file, "stream_labels"
            ),
            "failed_events_file": _default_ext_path(
                stream_cfg.failed_events_file, "stream_failed_events"
            ),
            "replay_held_out_only": stream_cfg.replay_held_out_only,
            "adapter_type": config.model.adapter_type,
            "model_name": config.model.model_name,
            "model_path": config.model.model_path,
            "dataset_path": config.data.reference_file,
            "target_column": config.data.target_column,
            "id_column": config.data.id_column,
            "strict_schema": config.data.strict_schema,
            "allow_missing_total_charges": config.data.allow_missing_total_charges,
            "random_state": config.training.random_state,
            "train_ratio": config.training.train_ratio,
            "val_ratio": config.training.val_ratio,
            "test_ratio": config.training.test_ratio,
        }
        for key, value in overrides.items():
            if value is not None:
                params[key] = value
        return cls(**params)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a JSON-friendly dictionary."""
        raw = asdict(self)
        for key in (
            "predictions_output_file",
            "labels_output_file",
            "failed_events_file",
            "model_path",
            "dataset_path",
        ):
            raw[key] = str(raw[key])
        return raw
