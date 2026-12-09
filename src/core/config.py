"""Configuration management for DriftGuard."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Optional

from .exceptions import ConfigurationError

_VALID_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
_VALID_TASK_TYPES = {"classification", "regression"}
_VALID_STREAM_MODES = {"record", "batch"}
_VALID_STREAM_FORMATS = {"jsonl", "csv"}


@dataclass(slots=True)
class PathsConfig:
    """Filesystem paths used by DriftGuard."""

    reference_data_dir: Path = Path("data/reference")
    incoming_data_dir: Path = Path("data/incoming")
    models_dir: Path = Path("models")
    experiments_dir: Path = Path("experiments")
    logs_dir: Path = Path("logs")


@dataclass(slots=True)
class LoggingConfig:
    """Logging behavior configuration."""

    level: str = "INFO"
    log_to_file: bool = True
    log_file_name: str = "driftguard.log"
    max_bytes: int = 5 * 1024 * 1024
    backup_count: int = 3


@dataclass(slots=True)
class DataConfig:
    """Dataset ingestion and validation configuration."""

    dataset_name: str = "ibm_telco_churn"
    reference_file: Path = Path("data/reference/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    target_column: str = "Churn"
    id_column: Optional[str] = "customerID"
    strict_schema: bool = True
    allow_missing_total_charges: bool = True


@dataclass(slots=True)
class ModelConfig:
    """Target model integration configuration."""

    adapter_type: str = "sklearn"
    model_name: str = "baseline_churn_model"
    model_path: Path = Path("models/baseline_model.joblib")
    task_type: str = "classification"


@dataclass(slots=True)
class MonitoringConfig:
    """Thresholds and window sizes for monitoring detectors."""

    window_size: int = 200
    reference_window_size: int = 1000
    data_drift_threshold: float = 0.05
    psi_threshold: float = 0.25
    prediction_drift_threshold: float = 0.05
    missing_rate_threshold: float = 0.05
    performance_drop_threshold: float = 0.05
    min_sample_size: int = 30
    min_effect_size: float = 0.10
    invalid_rate_threshold: float = 0.05


@dataclass(slots=True)
class AlertingConfig:
    """Escalation and statistical reliability parameters for multi-signal alerting."""

    min_signals_for_escalation: int = 2
    min_label_coverage_for_performance: float = 0.2
    enable_retraining_recommendations: bool = True
    fdr_alpha: float = 0.05
    min_labeled_samples_for_performance: int = 30
    min_class_samples_for_performance: int = 15
    min_degraded_metrics_for_alert: int = 2
    ci_confidence_level: float = 0.95
    bootstrap_resamples: int = 400
    persistence_windows_for_warning: int = 1
    persistence_windows_for_critical: int = 2
    recovery_windows_required: int = 1
    suppress_duplicate_ongoing: bool = True
    use_watch_escalation: bool = False
    alert_history_db_path: Path = Path("data/incoming/driftguard_alerts.db")


@dataclass(slots=True)
class TrainingConfig:
    """Reproducible baseline model training and selection configuration."""

    random_state: int = 42
    train_ratio: float = 0.6
    val_ratio: float = 0.2
    test_ratio: float = 0.2
    selection_metric: str = "roc_auc"
    save_all_models: bool = True


@dataclass(slots=True)
class StreamingConfig:
    """Streaming ingestion and prediction output configuration."""

    delivery_mode: str = "batch"
    batch_size: int = 25
    arrival_interval_seconds: float = 0.01
    max_records: Optional[int] = 200
    loop: bool = False
    output_format: str = "jsonl"
    predictions_output_file: Path = Path("data/incoming/stream_predictions.jsonl")
    labels_output_file: Path = Path("data/incoming/stream_labels.jsonl")
    failed_events_file: Path = Path("data/incoming/stream_failed_events.jsonl")
    replay_held_out_only: bool = True


@dataclass(slots=True)
class LabelsConfig:
    """Delayed and partial ground-truth label management configuration."""

    store_db_path: Path = Path("data/incoming/driftguard_labels.db")
    min_labeled_samples: int = 30
    min_label_coverage: float = 0.2
    evaluation_window_size: int = 100
    positive_label: Any = 1


@dataclass(slots=True)
class LiveConfig:
    """Isolated live streaming and real-time monitoring configuration."""

    live_data_dir: Path = Path("data/live")
    predictions_output_file: Path = Path("data/live/stream_predictions.jsonl")
    labels_output_file: Path = Path("data/live/stream_labels.jsonl")
    failed_events_file: Path = Path("data/live/stream_failed_events.jsonl")
    labels_db_path: Path = Path("data/live/driftguard_labels.db")
    alerts_db_path: Path = Path("data/live/driftguard_alerts.db")
    monitoring_state_file: Path = Path("data/live/live_monitoring_state.jsonl")
    pipeline_id: str = "live_telco_pipeline"
    model_id: str = "baseline_churn_model_live"
    default_mode: str = "finite"
    batch_size: int = 50
    monitoring_window_size: int = 50
    arrival_interval_seconds: float = 0.5
    max_records: Optional[int] = 200
    label_delay_batches: int = 1
    label_arrival_ratio: float = 0.85
    out_of_order_labels: bool = True


@dataclass(slots=True)
class SimulationConfig:
    """Central configuration defaults for interactive DriftGuard simulation and label queueing."""

    dataset_locked: bool = True
    default_chunk_size: int = 200
    default_drift_type: str = "sudden"
    default_drift_start_window: int = 3
    default_drifted_feature: str = "MonthlyCharges"
    default_drift_magnitude: float = 1.5
    default_label_delay_windows: int = 5
    default_label_availability_rate: float = 0.10
    default_speed_seconds: float = 0.25
    default_loop: bool = False


@dataclass(slots=True)
class DriftGuardConfig:
    """Top-level configuration container for DriftGuard."""

    project_name: str = "DriftGuard"
    environment: str = "development"
    project_root: Path = field(default_factory=Path.cwd)
    paths: PathsConfig = field(default_factory=PathsConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    streaming: StreamingConfig = field(default_factory=StreamingConfig)
    labels: LabelsConfig = field(default_factory=LabelsConfig)
    monitoring: MonitoringConfig = field(default_factory=MonitoringConfig)
    alerting: AlertingConfig = field(default_factory=AlertingConfig)
    live: LiveConfig = field(default_factory=LiveConfig)
    simulation: SimulationConfig = field(default_factory=SimulationConfig)

    def to_dict(self) -> dict[str, Any]:
        """Convert configuration to a JSON-serializable dictionary."""
        raw = asdict(self)
        raw["project_root"] = str(self.project_root)
        for key, value in raw["paths"].items():
            raw["paths"][key] = str(value)
        raw["data"]["reference_file"] = str(self.data.reference_file)
        raw["model"]["model_path"] = str(self.model.model_path)
        for key in (
            "predictions_output_file",
            "labels_output_file",
            "failed_events_file",
        ):
            raw["streaming"][key] = str(raw["streaming"][key])
        raw["labels"]["store_db_path"] = str(raw["labels"]["store_db_path"])
        raw["alerting"]["alert_history_db_path"] = str(
            raw["alerting"]["alert_history_db_path"]
        )
        for key in (
            "live_data_dir",
            "predictions_output_file",
            "labels_output_file",
            "failed_events_file",
            "labels_db_path",
            "alerts_db_path",
            "monitoring_state_file",
        ):
            raw["live"][key] = str(raw["live"][key])
        return raw


class ConfigManager:
    """Loads, validates, resolves, and persists DriftGuard configurations."""

    def __init__(self, project_root: Optional[Path | str] = None) -> None:
        self.project_root = (
            Path(project_root).resolve() if project_root is not None else Path.cwd().resolve()
        )

    def load(self, config_path: Path | str) -> DriftGuardConfig:
        """Load and validate a configuration file from JSON (or YAML if PyYAML is installed)."""
        path = Path(config_path)
        if not path.is_absolute():
            path = (self.project_root / path).resolve()

        if not path.exists():
            raise ConfigurationError(f"Configuration file not found: {path}")
        if not path.is_file():
            raise ConfigurationError(f"Configuration path is not a file: {path}")

        raw_data = self._read_raw_config(path)
        return self.from_dict(raw_data)

    def from_dict(self, raw_data: dict[str, Any]) -> DriftGuardConfig:
        """Build and validate a DriftGuardConfig instance from a dictionary."""
        if not isinstance(raw_data, dict):
            raise ConfigurationError("Configuration payload must be a JSON/mapping object.")

        try:
            paths_raw = raw_data.get("paths", {})
            logging_raw = raw_data.get("logging", {})
            data_raw = raw_data.get("data", {})
            model_raw = raw_data.get("model", {})
            training_raw = raw_data.get("training", {})
            streaming_raw = raw_data.get("streaming", {})
            monitoring_raw = raw_data.get("monitoring", {})
            alerting_raw = raw_data.get("alerting", {})

            paths_cfg = PathsConfig(
                reference_data_dir=self._resolve_path(
                    paths_raw.get("reference_data_dir", "data/reference")
                ),
                incoming_data_dir=self._resolve_path(
                    paths_raw.get("incoming_data_dir", "data/incoming")
                ),
                models_dir=self._resolve_path(paths_raw.get("models_dir", "models")),
                experiments_dir=self._resolve_path(
                    paths_raw.get("experiments_dir", "experiments")
                ),
                logs_dir=self._resolve_path(paths_raw.get("logs_dir", "logs")),
            )

            logging_cfg = LoggingConfig(
                level=str(logging_raw.get("level", "INFO")).upper(),
                log_to_file=bool(logging_raw.get("log_to_file", True)),
                log_file_name=str(logging_raw.get("log_file_name", "driftguard.log")),
                max_bytes=int(logging_raw.get("max_bytes", 5 * 1024 * 1024)),
                backup_count=int(logging_raw.get("backup_count", 3)),
            )

            data_cfg = DataConfig(
                dataset_name=str(data_raw.get("dataset_name", "ibm_telco_churn")),
                reference_file=self._resolve_path(
                    data_raw.get(
                        "reference_file",
                        "data/reference/WA_Fn-UseC_-Telco-Customer-Churn.csv",
                    )
                ),
                target_column=str(data_raw.get("target_column", "Churn")),
                id_column=data_raw.get("id_column", "customerID"),
                strict_schema=bool(data_raw.get("strict_schema", True)),
                allow_missing_total_charges=bool(
                    data_raw.get("allow_missing_total_charges", True)
                ),
            )

            model_cfg = ModelConfig(
                adapter_type=str(model_raw.get("adapter_type", "sklearn")).lower(),
                model_name=str(model_raw.get("model_name", "baseline_churn_model")),
                model_path=self._resolve_path(
                    model_raw.get("model_path", "models/baseline_model.joblib")
                ),
                task_type=str(model_raw.get("task_type", "classification")).lower(),
            )

            training_cfg = TrainingConfig(
                random_state=int(training_raw.get("random_state", 42)),
                train_ratio=float(training_raw.get("train_ratio", 0.6)),
                val_ratio=float(training_raw.get("val_ratio", 0.2)),
                test_ratio=float(training_raw.get("test_ratio", 0.2)),
                selection_metric=str(
                    training_raw.get("selection_metric", "roc_auc")
                ).lower(),
                save_all_models=bool(training_raw.get("save_all_models", True)),
            )

            raw_max_records = streaming_raw.get("max_records", 200)
            streaming_cfg = StreamingConfig(
                delivery_mode=str(streaming_raw.get("delivery_mode", "batch")).lower(),
                batch_size=int(streaming_raw.get("batch_size", 25)),
                arrival_interval_seconds=float(
                    streaming_raw.get("arrival_interval_seconds", 0.01)
                ),
                max_records=int(raw_max_records) if raw_max_records is not None else None,
                loop=bool(streaming_raw.get("loop", False)),
                output_format=str(streaming_raw.get("output_format", "jsonl")).lower(),
                predictions_output_file=self._resolve_path(
                    streaming_raw.get(
                        "predictions_output_file",
                        "data/incoming/stream_predictions.jsonl",
                    )
                ),
                labels_output_file=self._resolve_path(
                    streaming_raw.get(
                        "labels_output_file",
                        "data/incoming/stream_labels.jsonl",
                    )
                ),
                failed_events_file=self._resolve_path(
                    streaming_raw.get(
                        "failed_events_file",
                        "data/incoming/stream_failed_events.jsonl",
                    )
                ),
                replay_held_out_only=bool(
                    streaming_raw.get("replay_held_out_only", True)
                ),
            )

            labels_raw = raw_data.get("labels", {})
            labels_cfg = LabelsConfig(
                store_db_path=self._resolve_path(
                    labels_raw.get("store_db_path", "data/incoming/driftguard_labels.db")
                ),
                min_labeled_samples=int(labels_raw.get("min_labeled_samples", 30)),
                min_label_coverage=float(labels_raw.get("min_label_coverage", 0.2)),
                evaluation_window_size=int(
                    labels_raw.get("evaluation_window_size", 100)
                ),
                positive_label=labels_raw.get("positive_label", 1),
            )

            monitoring_cfg = MonitoringConfig(
                window_size=int(monitoring_raw.get("window_size", 200)),
                reference_window_size=int(
                    monitoring_raw.get("reference_window_size", 1000)
                ),
                data_drift_threshold=float(
                    monitoring_raw.get("data_drift_threshold", 0.05)
                ),
                psi_threshold=float(monitoring_raw.get("psi_threshold", 0.25)),
                prediction_drift_threshold=float(
                    monitoring_raw.get("prediction_drift_threshold", 0.05)
                ),
                missing_rate_threshold=float(
                    monitoring_raw.get("missing_rate_threshold", 0.05)
                ),
                performance_drop_threshold=float(
                    monitoring_raw.get("performance_drop_threshold", 0.05)
                ),
                min_sample_size=int(monitoring_raw.get("min_sample_size", 30)),
                min_effect_size=float(monitoring_raw.get("min_effect_size", 0.10)),
                invalid_rate_threshold=float(
                    monitoring_raw.get("invalid_rate_threshold", 0.05)
                ),
            )

            alerting_cfg = AlertingConfig(
                min_signals_for_escalation=int(
                    alerting_raw.get("min_signals_for_escalation", 2)
                ),
                min_label_coverage_for_performance=float(
                    alerting_raw.get("min_label_coverage_for_performance", 0.2)
                ),
                enable_retraining_recommendations=bool(
                    alerting_raw.get("enable_retraining_recommendations", True)
                ),
                fdr_alpha=float(alerting_raw.get("fdr_alpha", 0.05)),
                min_labeled_samples_for_performance=int(
                    alerting_raw.get("min_labeled_samples_for_performance", 30)
                ),
                min_class_samples_for_performance=int(
                    alerting_raw.get("min_class_samples_for_performance", 15)
                ),
                min_degraded_metrics_for_alert=int(
                    alerting_raw.get("min_degraded_metrics_for_alert", 2)
                ),
                ci_confidence_level=float(
                    alerting_raw.get("ci_confidence_level", 0.95)
                ),
                bootstrap_resamples=int(alerting_raw.get("bootstrap_resamples", 400)),
                persistence_windows_for_warning=int(
                    alerting_raw.get("persistence_windows_for_warning", 1)
                ),
                persistence_windows_for_critical=int(
                    alerting_raw.get("persistence_windows_for_critical", 2)
                ),
                recovery_windows_required=int(
                    alerting_raw.get("recovery_windows_required", 1)
                ),
                suppress_duplicate_ongoing=bool(
                    alerting_raw.get("suppress_duplicate_ongoing", True)
                ),
                use_watch_escalation=bool(
                    alerting_raw.get("use_watch_escalation", False)
                ),
                alert_history_db_path=self._resolve_path(
                    alerting_raw.get(
                        "alert_history_db_path",
                        "data/incoming/driftguard_alerts.db",
                    )
                ),
            )

            live_raw = raw_data.get("live", {})
            raw_live_max = live_raw.get("max_records", 200)
            live_cfg = LiveConfig(
                live_data_dir=self._resolve_path(live_raw.get("live_data_dir", "data/live")),
                predictions_output_file=self._resolve_path(
                    live_raw.get("predictions_output_file", "data/live/stream_predictions.jsonl")
                ),
                labels_output_file=self._resolve_path(
                    live_raw.get("labels_output_file", "data/live/stream_labels.jsonl")
                ),
                failed_events_file=self._resolve_path(
                    live_raw.get("failed_events_file", "data/live/stream_failed_events.jsonl")
                ),
                labels_db_path=self._resolve_path(
                    live_raw.get("labels_db_path", "data/live/driftguard_labels.db")
                ),
                alerts_db_path=self._resolve_path(
                    live_raw.get("alerts_db_path", "data/live/driftguard_alerts.db")
                ),
                monitoring_state_file=self._resolve_path(
                    live_raw.get("monitoring_state_file", "data/live/live_monitoring_state.jsonl")
                ),
                pipeline_id=str(live_raw.get("pipeline_id", "live_telco_pipeline")),
                model_id=str(live_raw.get("model_id", "baseline_churn_model_live")),
                default_mode=str(live_raw.get("default_mode", "finite")).lower(),
                batch_size=int(live_raw.get("batch_size", 50)),
                monitoring_window_size=int(live_raw.get("monitoring_window_size", 50)),
                arrival_interval_seconds=float(live_raw.get("arrival_interval_seconds", 0.5)),
                max_records=int(raw_live_max) if raw_live_max is not None else None,
                label_delay_batches=int(live_raw.get("label_delay_batches", 1)),
                label_arrival_ratio=float(live_raw.get("label_arrival_ratio", 0.85)),
                out_of_order_labels=bool(live_raw.get("out_of_order_labels", True)),
            )

            sim_raw = raw_data.get("simulation", {})
            sim_cfg = SimulationConfig(
                dataset_locked=bool(sim_raw.get("dataset_locked", True)),
                default_chunk_size=int(sim_raw.get("default_chunk_size", 200)),
                default_drift_type=str(sim_raw.get("default_drift_type", "sudden")).lower(),
                default_drift_start_window=int(sim_raw.get("default_drift_start_window", 3)),
                default_drifted_feature=str(sim_raw.get("default_drifted_feature", "MonthlyCharges")),
                default_drift_magnitude=float(sim_raw.get("default_drift_magnitude", 1.5)),
                default_label_delay_windows=int(sim_raw.get("default_label_delay_windows", 5)),
                default_label_availability_rate=float(sim_raw.get("default_label_availability_rate", 0.10)),
                default_speed_seconds=float(sim_raw.get("default_speed_seconds", 0.25)),
                default_loop=bool(sim_raw.get("default_loop", False)),
            )

            config = DriftGuardConfig(
                project_name=str(raw_data.get("project_name", "DriftGuard")),
                environment=str(raw_data.get("environment", "development")),
                project_root=self.project_root,
                paths=paths_cfg,
                logging=logging_cfg,
                data=data_cfg,
                model=model_cfg,
                training=training_cfg,
                streaming=streaming_cfg,
                labels=labels_cfg,
                monitoring=monitoring_cfg,
                alerting=alerting_cfg,
                live=live_cfg,
                simulation=sim_cfg,
            )
        except (TypeError, ValueError) as exc:
            raise ConfigurationError(f"Invalid configuration field value: {exc}") from exc

        self.validate(config)
        return config

    def validate(self, config: DriftGuardConfig) -> None:
        """Validate configuration invariants and constraints."""
        if config.logging.level not in _VALID_LOG_LEVELS:
            raise ConfigurationError(
                f"Invalid logging level '{config.logging.level}'. "
                f"Expected one of: {sorted(_VALID_LOG_LEVELS)}."
            )
        if config.logging.max_bytes <= 0:
            raise ConfigurationError("logging.max_bytes must be positive.")
        if config.logging.backup_count < 0:
            raise ConfigurationError("logging.backup_count must be non-negative.")

        if not config.data.target_column.strip():
            raise ConfigurationError("data.target_column cannot be empty.")

        if config.model.task_type not in _VALID_TASK_TYPES:
            raise ConfigurationError(
                f"Invalid model.task_type '{config.model.task_type}'. "
                f"Expected one of: {sorted(_VALID_TASK_TYPES)}."
            )

        if config.monitoring.window_size <= 0:
            raise ConfigurationError("monitoring.window_size must be positive.")
        if config.monitoring.reference_window_size <= 0:
            raise ConfigurationError("monitoring.reference_window_size must be positive.")

        for field_name in (
            "data_drift_threshold",
            "prediction_drift_threshold",
            "missing_rate_threshold",
            "performance_drop_threshold",
            "min_effect_size",
            "invalid_rate_threshold",
        ):
            value = getattr(config.monitoring, field_name)
            if not (0.0 < value <= 1.0):
                raise ConfigurationError(
                    f"monitoring.{field_name} must be within (0.0, 1.0], got {value}."
                )
        if config.monitoring.psi_threshold <= 0.0:
            raise ConfigurationError(
                f"monitoring.psi_threshold must be positive, got {config.monitoring.psi_threshold}."
            )
        if config.monitoring.min_sample_size < 1:
            raise ConfigurationError("monitoring.min_sample_size must be at least 1.")

        if config.alerting.min_signals_for_escalation < 1:
            raise ConfigurationError(
                "alerting.min_signals_for_escalation must be at least 1."
            )
        if not (0.0 <= config.alerting.min_label_coverage_for_performance <= 1.0):
            raise ConfigurationError(
                "alerting.min_label_coverage_for_performance must be within [0.0, 1.0]."
            )
        if not (0.0 < config.alerting.fdr_alpha <= 1.0):
            raise ConfigurationError("alerting.fdr_alpha must be within (0.0, 1.0].")
        if config.alerting.min_labeled_samples_for_performance < 1:
            raise ConfigurationError(
                "alerting.min_labeled_samples_for_performance must be at least 1."
            )
        if config.alerting.min_class_samples_for_performance < 1:
            raise ConfigurationError(
                "alerting.min_class_samples_for_performance must be at least 1."
            )
        if config.alerting.min_degraded_metrics_for_alert < 1:
            raise ConfigurationError(
                "alerting.min_degraded_metrics_for_alert must be at least 1."
            )
        if not (0.5 <= config.alerting.ci_confidence_level < 1.0):
            raise ConfigurationError(
                "alerting.ci_confidence_level must be within [0.5, 1.0)."
            )
        if config.alerting.bootstrap_resamples < 50:
            raise ConfigurationError("alerting.bootstrap_resamples must be at least 50.")
        if config.alerting.persistence_windows_for_warning < 1:
            raise ConfigurationError(
                "alerting.persistence_windows_for_warning must be at least 1."
            )
        if config.alerting.persistence_windows_for_critical < 1:
            raise ConfigurationError(
                "alerting.persistence_windows_for_critical must be at least 1."
            )
        if config.alerting.recovery_windows_required < 1:
            raise ConfigurationError(
                "alerting.recovery_windows_required must be at least 1."
            )

        valid_selection_metrics = {"roc_auc", "f1_score", "accuracy", "precision", "recall"}
        if config.training.selection_metric not in valid_selection_metrics:
            raise ConfigurationError(
                f"Invalid training.selection_metric '{config.training.selection_metric}'. "
                f"Expected one of: {sorted(valid_selection_metrics)}."
            )
        ratio_sum = (
            config.training.train_ratio
            + config.training.val_ratio
            + config.training.test_ratio
        )
        if min(
            config.training.train_ratio,
            config.training.val_ratio,
            config.training.test_ratio,
        ) <= 0.0 or abs(ratio_sum - 1.0) > 1e-5:
            raise ConfigurationError(
                "training split ratios (train_ratio, val_ratio, test_ratio) "
                "must be positive and sum to 1.0."
            )

        if config.streaming.delivery_mode not in _VALID_STREAM_MODES:
            raise ConfigurationError(
                f"Invalid streaming.delivery_mode '{config.streaming.delivery_mode}'. "
                f"Expected one of: {sorted(_VALID_STREAM_MODES)}."
            )
        if config.streaming.batch_size < 1:
            raise ConfigurationError("streaming.batch_size must be at least 1.")
        if config.streaming.arrival_interval_seconds < 0.0:
            raise ConfigurationError(
                "streaming.arrival_interval_seconds cannot be negative."
            )
        if (
            config.streaming.max_records is not None
            and config.streaming.max_records < 1
        ):
            raise ConfigurationError("streaming.max_records must be >= 1 when specified.")
        if config.streaming.output_format not in _VALID_STREAM_FORMATS:
            raise ConfigurationError(
                f"Invalid streaming.output_format '{config.streaming.output_format}'. "
                f"Expected one of: {sorted(_VALID_STREAM_FORMATS)}."
            )

        if config.labels.min_labeled_samples < 1:
            raise ConfigurationError("labels.min_labeled_samples must be at least 1.")
        if not (0.0 <= config.labels.min_label_coverage <= 1.0):
            raise ConfigurationError("labels.min_label_coverage must be within [0.0, 1.0].")
        if config.labels.evaluation_window_size < 1:
            raise ConfigurationError("labels.evaluation_window_size must be at least 1.")

        if config.live.default_mode not in {"finite", "continuous"}:
            raise ConfigurationError(
                f"Invalid live.default_mode '{config.live.default_mode}'. Expected 'finite' or 'continuous'."
            )
        if config.live.batch_size < 1 or config.live.monitoring_window_size < 1:
            raise ConfigurationError("live.batch_size and live.monitoring_window_size must be >= 1.")
        if config.live.arrival_interval_seconds < 0.0:
            raise ConfigurationError("live.arrival_interval_seconds cannot be negative.")
        if config.live.label_delay_batches < 0:
            raise ConfigurationError("live.label_delay_batches cannot be negative.")
        if not (0.0 <= config.live.label_arrival_ratio <= 1.0):
            raise ConfigurationError("live.label_arrival_ratio must be within [0.0, 1.0].")

        if config.simulation.default_chunk_size < 1:
            raise ConfigurationError("simulation.default_chunk_size must be at least 1.")
        if config.simulation.default_drift_type not in {"sudden", "gradual", "none"}:
            raise ConfigurationError(
                f"Invalid simulation.default_drift_type '{config.simulation.default_drift_type}'."
            )
        if config.simulation.default_label_delay_windows < 0:
            raise ConfigurationError("simulation.default_label_delay_windows cannot be negative.")
        if not (0.0 <= config.simulation.default_label_availability_rate <= 1.0):
            raise ConfigurationError(
                "simulation.default_label_availability_rate must be within [0.0, 1.0]."
            )

    def save(self, config: DriftGuardConfig, output_path: Path | str) -> Path:
        """Persist a DriftGuardConfig instance as formatted JSON."""
        path = Path(output_path)
        if not path.is_absolute():
            path = (self.project_root / path).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(config.to_dict(), handle, indent=2)
        return path

    def _resolve_path(self, raw_path: str | Path) -> Path:
        path = Path(raw_path)
        if path.is_absolute():
            return path
        return (self.project_root / path).resolve()

    @staticmethod
    def _read_raw_config(path: Path) -> dict[str, Any]:
        suffix = path.suffix.lower()
        try:
            content = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ConfigurationError(f"Failed to read configuration file '{path}': {exc}") from exc

        if suffix == ".json":
            try:
                loaded = json.loads(content)
            except json.JSONDecodeError as exc:
                raise ConfigurationError(
                    f"Invalid JSON in configuration file '{path}': {exc}"
                ) from exc
            return loaded

        if suffix in {".yaml", ".yml"}:
            try:
                import yaml  # type: ignore[import-untyped]
            except ImportError as exc:
                raise ConfigurationError(
                    "YAML configuration requested, but PyYAML is not installed. "
                    "Use JSON or install PyYAML."
                ) from exc
            try:
                loaded = yaml.safe_load(content)
            except Exception as exc:  # noqa: BLE001
                raise ConfigurationError(
                    f"Invalid YAML in configuration file '{path}': {exc}"
                ) from exc
            return loaded if loaded is not None else {}

        raise ConfigurationError(
            f"Unsupported configuration file format '{suffix}'. Supported: .json, .yaml, .yml."
        )
