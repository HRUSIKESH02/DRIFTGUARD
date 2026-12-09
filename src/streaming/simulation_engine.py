"""Interactive window-by-window multi-model simulation engine with drift injection and LabelQueue."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import random
import shutil
import threading
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence
import uuid

import numpy as np
import pandas as pd

from ..adapters import create_adapter
from ..core.config import DriftGuardConfig
from ..core.exceptions import DriftGuardError
from ..core.logger import get_logger
from ..data.telco_loader import TelcoChurnDataLoader, build_telco_churn_schema
from ..evaluation.metrics import ClassificationMetrics
from ..training.preprocessing import clean_telco_dataframe, prepare_telco_features_and_target
from ..training.splitter import stratified_train_val_test_split
from .consumer import StreamingConsumer
from .event_schema import BatchProcessingResult, ProcessedStreamEvent, StreamEvent, utc_now_iso
from .stream_config import StreamConfig

if TYPE_CHECKING:
    from ..alerts import AlertEscalationEngine, AlertHistoryStore
    from ..labels import (
        DelayedLabelPerformanceEvaluator,
        PerformanceMonitor,
        SQLiteLabelStore,
    )
    from ..monitoring import (
        DataDriftDetector,
        DataQualityMonitor,
        PredictionDriftDetector,
    )

logger = get_logger("streaming.simulation")


def _prepare_model_features(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = clean_telco_dataframe(df)
    drop_cols = [col for col in ("customerID", "Churn") if col in cleaned.columns]
    return cleaned.drop(columns=drop_cols)


@dataclass(slots=True)
class DriftInjectionConfig:
    """Configuration for controllable synthetic drift injection during replay simulation."""

    drift_type: str = "sudden"  # "none" | "sudden" | "gradual" | "quality"
    drift_start_window: int = 3
    drifted_feature: str = "MonthlyCharges"
    drift_magnitude: float = 1.5
    inject_quality_noise: bool = False

    def __post_init__(self) -> None:
        self.drift_type = str(self.drift_type).strip().lower()
        if self.drift_type not in {"none", "sudden", "gradual", "quality"}:
            raise ValueError("drift_type must be 'none', 'sudden', 'gradual', or 'quality'.")
        if self.drift_start_window < 1:
            raise ValueError("drift_start_window must be >= 1.")
        if self.drift_magnitude < 0.1:
            raise ValueError("drift_magnitude must be >= 0.1.")


class DriftInjector:
    """Applies sudden or gradual feature drift on window copies without mutating reference data."""

    def __init__(
        self,
        config: DriftInjectionConfig,
        total_windows: int,
        reference_df: Optional[pd.DataFrame] = None,
        seed: int = 42,
    ) -> None:
        self.config = config
        self.total_windows = max(1, int(total_windows))
        self.reference_df = reference_df
        self._rng = random.Random(seed)

    def effective_multiplier(self, window_idx: int) -> float:
        """Compute exact multiplier for 1-based simulation window index."""
        if self.config.drift_type == "none" or window_idx < self.config.drift_start_window:
            return 1.0
        if self.config.drift_type == "sudden":
            return float(self.config.drift_magnitude)
        span = max(1, self.total_windows - self.config.drift_start_window + 1)
        progress = min(1.0, float(window_idx - self.config.drift_start_window + 1) / float(span))
        return float(1.0 + (self.config.drift_magnitude - 1.0) * progress)

    def inject(
        self,
        window_df: pd.DataFrame,
        window_idx: int,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Return a copied DataFrame with optional drift or data-quality noise applied."""
        out = window_df.copy()
        mult = self.effective_multiplier(window_idx)
        is_quality_mode = self.config.drift_type == "quality" or self.config.inject_quality_noise
        active = (
            self.config.drift_type != "none"
            and window_idx >= self.config.drift_start_window
            and (abs(mult - 1.0) > 1e-6 or is_quality_mode)
        )
        col = self.config.drifted_feature

        if active and is_quality_mode and "TotalCharges" in out.columns:
            # Corrupt ~18% of TotalCharges entries as missing (passes allow_missing schema & triggers DataQualityMonitor)
            indices = list(out.index)
            n_corrupt = max(1, int(round(len(indices) * min(0.35, 0.12 * max(1.0, mult)))))
            chosen = self._rng.sample(indices, min(len(indices), n_corrupt))
            out.loc[chosen, "TotalCharges"] = None
        elif active and col in out.columns:
            num_series = pd.to_numeric(out[col], errors="coerce")
            is_numeric = (
                pd.api.types.is_numeric_dtype(window_df[col])
                and not pd.api.types.is_bool_dtype(window_df[col])
            ) or col in {"tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"}
            if is_numeric:
                scaled = num_series.astype(float) * mult
                if col == "tenure":
                    scaled = scaled.round().clip(lower=0)
                elif col == "SeniorCitizen":
                    scaled = scaled.clip(lower=0, upper=1).round()
                else:
                    scaled = scaled.round(2)
                out[col] = scaled
            else:
                # Categorical shift: steer proportion toward highest-risk / secondary category
                shift_share = min(0.95, max(0.15, (mult - 1.0) * 0.6))
                ref_vals = (
                    self.reference_df[col].dropna().astype(str).value_counts()
                    if self.reference_df is not None and col in self.reference_df.columns
                    else out[col].dropna().astype(str).value_counts()
                )
                target_cat = str(ref_vals.index[-1]) if len(ref_vals.index) > 0 else "Month-to-month"
                if col == "Contract":
                    target_cat = "Month-to-month"
                elif col == "PaymentMethod":
                    target_cat = "Electronic check"
                elif col == "InternetService":
                    target_cat = "Fiber optic"
                indices = list(out.index)
                n_flip = int(round(len(indices) * shift_share))
                if n_flip > 0:
                    chosen = self._rng.sample(indices, min(len(indices), n_flip))
                    out.loc[chosen, col] = target_cat

        ground_truth = {
            "window_index": int(window_idx),
            "is_drift_injected": bool(active),
            "drift_type": self.config.drift_type,
            "drift_start_window": int(self.config.drift_start_window),
            "drifted_feature": col,
            "target_magnitude": float(self.config.drift_magnitude),
            "effective_multiplier": float(mult),
        }
        return out, ground_truth


class LabelQueue:
    """Model-independent delayed and partial ground-truth label queue."""

    def __init__(
        self,
        delay_windows: int = 5,
        availability_rate: float = 0.10,
        out_of_order: bool = True,
        seed: int = 42,
    ) -> None:
        self.delay_windows = max(0, int(delay_windows))
        self.availability_rate = float(np.clip(float(availability_rate), 0.0, 1.0))
        self.out_of_order = bool(out_of_order)
        self._rng = random.Random(seed)
        self._queue: list[tuple[int, dict[str, Any]]] = []
        self.total_enqueued: int = 0
        self.total_released: int = 0
        self.last_arrival_window: Optional[int] = None

    def enqueue_window(
        self,
        window_idx: int,
        events: Sequence[ProcessedStreamEvent],
        labels_by_id: Mapping[str, Any],
    ) -> int:
        """Schedule sampled ground-truth labels for future arrival after `delay_windows`."""
        if not events or self.availability_rate <= 0.0:
            return 0

        eligible = [ev for ev in events if ev.event_id in labels_by_id]
        if not eligible:
            return 0

        sample_count = int(round(len(eligible) * self.availability_rate))
        if self.availability_rate > 0.0 and sample_count == 0 and len(eligible) >= 1:
            sample_count = 1
        sampled = (
            self._rng.sample(eligible, min(len(eligible), sample_count))
            if sample_count < len(eligible)
            else list(eligible)
        )

        now_dt = datetime.now(timezone.utc)
        for ev in sampled:
            jitter = self._rng.randint(0, 1) if (self.out_of_order and self.delay_windows > 0) else 0
            due_win = int(window_idx + self.delay_windows + jitter)
            arrival_ts = (now_dt + timedelta(seconds=max(0.1, float(due_win - window_idx + 1)))).isoformat()
            self._queue.append(
                (
                    due_win,
                    {
                        "event_id": ev.event_id,
                        "ground_truth_label": labels_by_id[ev.event_id],
                        "arrival_timestamp": arrival_ts,
                        "source": "simulation_label_queue",
                        "source_window": int(window_idx),
                        "due_window": due_win,
                    },
                )
            )
            self.total_enqueued += 1
        return len(sampled)

    def pop_due(self, current_window: int) -> list[dict[str, Any]]:
        """Release all labels whose scheduled arrival window is <= `current_window`."""
        due: list[dict[str, Any]] = []
        remaining: list[tuple[int, dict[str, Any]]] = []
        for due_win, payload in self._queue:
            if due_win <= current_window:
                due.append(payload)
            else:
                remaining.append((due_win, payload))
        self._queue = remaining
        if self.out_of_order and len(due) > 1:
            self._rng.shuffle(due)
        if due:
            self.total_released += len(due)
            self.last_arrival_window = int(current_window)
        return due

    @property
    def queued_count(self) -> int:
        return len(self._queue)


@dataclass(slots=True)
class SimulationModelSlot:
    """Isolated runtime pipeline and stores for a single model inside the simulator."""

    model_name: str
    display_name: str
    version: str
    adapter_type: str
    pipeline_id: str
    model_dir: Path
    predictions_file: Path
    labels_file: Path
    failed_events_file: Path
    monitoring_state_file: Path
    labels_db_path: Path
    alerts_db_path: Path
    consumer: StreamingConsumer
    label_store: "SQLiteLabelStore"
    alert_history_store: "AlertHistoryStore"
    data_drift_detector: "DataDriftDetector"
    prediction_drift_detector: "PredictionDriftDetector"
    data_quality_monitor: "DataQualityMonitor"
    evaluator: "DelayedLabelPerformanceEvaluator"
    performance_monitor: "PerformanceMonitor"
    escalation_engine: "AlertEscalationEngine"
    label_queue: LabelQueue
    history: list[dict[str, Any]] = field(default_factory=list)


class InteractiveMultiModelSimulator:
    """Window-by-window DriftGuard multi-model simulation controller with safe Start/Pause/Resume/Reset."""

    def __init__(
        self,
        config: DriftGuardConfig,
        selected_models: Optional[Sequence[str]] = None,
        chunk_size: Optional[int] = None,
        drift_type: Optional[str] = None,
        drift_start_window: Optional[int] = None,
        drifted_feature: Optional[str] = None,
        drift_magnitude: Optional[float] = None,
        label_delay_windows: Optional[int] = None,
        label_availability_rate: Optional[float] = None,
        speed_seconds: Optional[float] = None,
        loop: Optional[bool] = None,
        out_of_order_labels: bool = True,
        registry_path: Optional[Path] = None,
        multi_model_dir: Optional[Path] = None,
        pipeline_id: str = "stage1_simulation",
        random_state: Optional[int] = None,
        clear_storage_on_init: bool = True,
    ) -> None:
        self.config = config
        self.run_id = uuid.uuid4().hex[:8]
        self.pipeline_id = str(pipeline_id).strip() or "stage1_simulation"
        self.seed = int(random_state if random_state is not None else config.training.random_state)

        sim_cfg = config.simulation
        self.chunk_size = int(chunk_size if chunk_size is not None else sim_cfg.default_chunk_size)
        self.drift_type = str(drift_type if drift_type is not None else sim_cfg.default_drift_type).lower()
        self.drift_start_window = int(
            drift_start_window if drift_start_window is not None else sim_cfg.default_drift_start_window
        )
        self.drifted_feature = str(
            drifted_feature if drifted_feature is not None else sim_cfg.default_drifted_feature
        )
        self.drift_magnitude = float(
            drift_magnitude if drift_magnitude is not None else sim_cfg.default_drift_magnitude
        )
        self.label_delay_windows = int(
            label_delay_windows if label_delay_windows is not None else sim_cfg.default_label_delay_windows
        )
        self.label_availability_rate = float(
            label_availability_rate
            if label_availability_rate is not None
            else sim_cfg.default_label_availability_rate
        )
        self.speed_seconds = float(
            speed_seconds if speed_seconds is not None else sim_cfg.default_speed_seconds
        )
        self.loop = bool(loop if loop is not None else sim_cfg.default_loop)
        self.out_of_order_labels = bool(out_of_order_labels)

        if self.chunk_size < 1:
            raise ValueError("chunk_size must be >= 1.")

        self.registry_path = Path(
            registry_path
            if registry_path is not None
            else Path(config.paths.models_dir) / "registry" / "registry.json"
        )
        if not self.registry_path.exists():
            raise DriftGuardError(
                f"Multi-model registry not found at '{self.registry_path}'. "
                "Register trained models first."
            )

        self.multi_model_dir = Path(
            multi_model_dir
            if multi_model_dir is not None
            else Path(config.project_root) / "data" / "multi_model"
        )
        self.multi_model_dir.mkdir(parents=True, exist_ok=True)
        self._selected_models = list(selected_models) if selected_models else None

        self.status: str = "READY"  # READY | RUNNING | PAUSED | COMPLETED
        self.current_window: int = 0
        self.total_windows: int = 0
        self._step_lock = threading.Lock()
        self._executed_window_indices: set[int] = set()
        self._reference_df: Optional[pd.DataFrame] = None
        self._replay_chunks: list[pd.DataFrame] = []
        self._drift_injector: Optional[DriftInjector] = None
        self.slots: dict[str, SimulationModelSlot] = {}
        self.window_timeline: list[dict[str, Any]] = []

        self._initialize_session(clear_storage=clear_storage_on_init)

    def __enter__(self) -> "InteractiveMultiModelSimulator":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close all per-model SQLite stores cleanly."""
        for slot in self.slots.values():
            try:
                slot.label_store.close()
            except Exception:
                pass
            try:
                slot.alert_history_store.close()
            except Exception:
                pass

    def start(self) -> None:
        if self.status == "COMPLETED" and not self.loop:
            return
        self.status = "RUNNING"

    def pause(self) -> None:
        if self.status == "RUNNING":
            self.status = "PAUSED"

    def resume(self) -> None:
        if self.status in {"PAUSED", "READY"}:
            self.status = "RUNNING"

    def reset(self) -> None:
        """Reset simulation window counter and clear isolated simulation session storage."""
        self.close()
        self.run_id = uuid.uuid4().hex[:8]
        self.status = "READY"
        self.current_window = 0
        self._executed_window_indices.clear()
        self.window_timeline.clear()
        self._initialize_session(clear_storage=True)

    def _clear_slot_directory(self, model_dir: Path) -> None:
        if not model_dir.exists():
            return
        for item in model_dir.iterdir():
            if item.is_file():
                try:
                    item.unlink()
                except OSError:
                    pass
            elif item.is_dir():
                shutil.rmtree(item, ignore_errors=True)

    def _initialize_session(self, clear_storage: bool) -> None:
        from ..alerts import AlertEscalationEngine, AlertHistoryStore
        from ..labels import (
            DelayedLabelPerformanceEvaluator,
            PerformanceMonitor,
            SQLiteLabelStore,
        )
        from ..monitoring import (
            DataDriftDetector,
            DataQualityMonitor,
            PredictionDriftDetector,
        )

        reg_data = json.loads(self.registry_path.read_text(encoding="utf-8"))
        models_map: dict[str, Any] = dict(reg_data.get("models") or {})
        if not models_map:
            raise DriftGuardError(f"Model registry '{self.registry_path}' contains no trained models.")

        loader = TelcoChurnDataLoader(
            file_path=self.config.data.reference_file,
            strict_schema=self.config.data.strict_schema,
            require_target=True,
            allow_missing_total_charges=self.config.data.allow_missing_total_charges,
        )
        full_df, _ = loader.load_and_validate()
        X_all, y_all = prepare_telco_features_and_target(
            df=full_df,
            target_column=self.config.data.target_column,
            id_column=self.config.data.id_column,
        )
        split = stratified_train_val_test_split(
            X=X_all,
            y=y_all,
            train_size=self.config.training.train_ratio,
            val_size=self.config.training.val_ratio,
            test_size=self.config.training.test_ratio,
            random_state=self.config.training.random_state,
        )
        self._reference_df = full_df.loc[split.X_train.index].copy()
        held_out_df = full_df.loc[split.X_test.index].copy().reset_index(drop=True)

        # Partition held-out replay pool into clean chunk_size windows without tiny (<min_sample_size) tails
        chunks: list[pd.DataFrame] = []
        n_rows = len(held_out_df)
        for start in range(0, n_rows, self.chunk_size):
            end = min(start + self.chunk_size, n_rows)
            chunk = held_out_df.iloc[start:end].copy()
            if len(chunks) > 0 and len(chunk) < self.config.monitoring.min_sample_size:
                break
            chunks.append(chunk)
        self._replay_chunks = chunks
        self.total_windows = max(1, len(chunks))

        self._drift_injector = DriftInjector(
            config=DriftInjectionConfig(
                drift_type=self.drift_type,
                drift_start_window=self.drift_start_window,
                drifted_feature=self.drifted_feature,
                drift_magnitude=self.drift_magnitude,
            ),
            total_windows=self.total_windows,
            reference_df=self._reference_df,
            seed=self.seed,
        )

        incoming_schema = build_telco_churn_schema(
            require_target=False,
            allow_missing_total_charges=self.config.data.allow_missing_total_charges,
        )

        self.slots = {}
        selected_set = set(self._selected_models) if self._selected_models else None
        for idx, (model_key, info) in enumerate(models_map.items()):
            if selected_set is not None and model_key not in selected_set:
                continue

            model_dir = self.multi_model_dir / model_key
            if clear_storage:
                self._clear_slot_directory(model_dir)
            model_dir.mkdir(parents=True, exist_ok=True)

            preds_file = model_dir / "stream_predictions.jsonl"
            labels_file = model_dir / "stream_labels.jsonl"
            failed_file = model_dir / "stream_failed_events.jsonl"
            state_file = model_dir / "monitoring_state.jsonl"
            labels_db = model_dir / "driftguard_labels.db"
            alerts_db = model_dir / "driftguard_alerts.db"

            adapter_type = str(info["adapter_type"])
            raw_art = Path(str(info["artifact_path"]))
            artifact_path = raw_art if raw_art.is_absolute() else (self.config.project_root / raw_art)
            adapter = create_adapter(adapter_type=adapter_type, model_name=model_key)
            adapter.load_model(artifact_path)

            slot_stream_cfg = StreamConfig(
                delivery_mode="batch",
                batch_size=self.chunk_size,
                arrival_interval_seconds=0.0,
                max_records=None,
                loop=False,
                output_format="jsonl",
                predictions_output_file=preds_file,
                labels_output_file=labels_file,
                failed_events_file=failed_file,
                overwrite_output=False,
                replay_held_out_only=True,
                adapter_type=adapter_type,
                model_name=model_key,
                model_path=artifact_path,
                dataset_path=self.config.data.reference_file,
                target_column=self.config.data.target_column,
                id_column=self.config.data.id_column,
                strict_schema=self.config.data.strict_schema,
                allow_missing_total_charges=self.config.data.allow_missing_total_charges,
                random_state=self.config.training.random_state,
                train_ratio=self.config.training.train_ratio,
                val_ratio=self.config.training.val_ratio,
                test_ratio=self.config.training.test_ratio,
            )

            consumer = StreamingConsumer(
                model_adapter=adapter,
                config=slot_stream_cfg,
                schema=incoming_schema,
            )
            label_store = SQLiteLabelStore(db_path=labels_db)
            alert_store = AlertHistoryStore(
                db_path=alerts_db,
                pipeline_id=self.pipeline_id,
                model_id=model_key,
            )

            dd_det = DataDriftDetector(
                reference_data=self._reference_df,
                schema=incoming_schema,
                ignore_columns=(self.config.data.target_column,),
                p_value_threshold=self.config.monitoring.data_drift_threshold,
                practical_threshold=self.config.monitoring.min_effect_size,
                min_sample_size=self.config.monitoring.min_sample_size,
                psi_threshold=self.config.monitoring.psi_threshold,
            )
            pd_det = PredictionDriftDetector(
                p_value_threshold=self.config.monitoring.prediction_drift_threshold,
                practical_threshold=self.config.monitoring.min_effect_size,
                min_sample_size=self.config.monitoring.min_sample_size,
            )
            pd_det.fit_from_adapter(adapter, self._reference_df, feature_preparer=_prepare_model_features)
            dq_mon = DataQualityMonitor(
                schema=incoming_schema,
                missing_rate_threshold=self.config.monitoring.missing_rate_threshold,
                invalid_rate_threshold=self.config.monitoring.invalid_rate_threshold,
                min_sample_size=self.config.monitoring.min_sample_size,
            )

            vm = info["validation_metrics"]
            baseline_cls = ClassificationMetrics(
                accuracy=float(vm["accuracy"]),
                precision=float(vm["precision"]),
                recall=float(vm["recall"]),
                f1_score=float(vm["f1_score"]),
                roc_auc=float(vm["roc_auc"]) if vm.get("roc_auc") is not None else None,
                confusion_matrix=vm["confusion_matrix"],
                sample_count=int(vm["sample_count"]),
                positive_rate=float(vm["positive_rate"]),
            )
            evaluator = DelayedLabelPerformanceEvaluator(
                min_sample_size=self.config.alerting.min_labeled_samples_for_performance
            )
            perf_mon = PerformanceMonitor(
                evaluator=evaluator,
                baseline_metrics=baseline_cls,
                performance_drop_threshold=self.config.monitoring.performance_drop_threshold,
                min_sample_size=self.config.alerting.min_labeled_samples_for_performance,
                min_label_coverage=self.config.alerting.min_label_coverage_for_performance,
            )
            version = str(info.get("latest_version", "v1"))
            esc_engine = AlertEscalationEngine(
                config=self.config.alerting,
                history_store=alert_store,
                pipeline_id=self.pipeline_id,
                model_id=model_key,
                model_version=version,
            )
            lbl_queue = LabelQueue(
                delay_windows=self.label_delay_windows,
                availability_rate=self.label_availability_rate,
                out_of_order=self.out_of_order_labels,
                seed=self.seed + idx + 1,
            )

            self.slots[model_key] = SimulationModelSlot(
                model_name=model_key,
                display_name=str(info.get("display_name", model_key)),
                version=version,
                adapter_type=adapter_type,
                pipeline_id=self.pipeline_id,
                model_dir=model_dir,
                predictions_file=preds_file,
                labels_file=labels_file,
                failed_events_file=failed_file,
                monitoring_state_file=state_file,
                labels_db_path=labels_db,
                alerts_db_path=alerts_db,
                consumer=consumer,
                label_store=label_store,
                alert_history_store=alert_store,
                data_drift_detector=dd_det,
                prediction_drift_detector=pd_det,
                data_quality_monitor=dq_mon,
                evaluator=evaluator,
                performance_monitor=perf_mon,
                escalation_engine=esc_engine,
                label_queue=lbl_queue,
            )

        if not self.slots:
            raise DriftGuardError("No selected registered models matched models in registry.")

    def _build_raw_batch(
        self,
        chunk_df: pd.DataFrame,
        window_idx: int,
    ) -> tuple[list[StreamEvent], dict[str, Any]]:
        """Apply drift injection cleanly on a window slice and produce StreamEvent records + ground truth."""
        assert self._drift_injector is not None
        drifted_df, drift_gt = self._drift_injector.inject(chunk_df, window_idx)
        now_iso = utc_now_iso()
        target_col = self.config.data.target_column
        id_col = self.config.data.id_column or "customerID"

        raw_batch: list[StreamEvent] = []
        for pos, (_, row) in enumerate(drifted_df.iterrows()):
            payload = {
                col: (None if pd.isna(row[col]) else row[col])
                for col in drifted_df.columns
            }
            orig_id = str(payload.get(id_col) or f"row_{pos}")
            unique_event_id = f"sim_{self.run_id}_w{window_idx:04d}_{pos:04d}_{orig_id}"
            true_label = payload.pop(target_col, None)
            if isinstance(true_label, str):
                true_label_bin = 1 if true_label.strip().lower() in {"yes", "1", "true"} else 0
            elif true_label is not None:
                true_label_bin = int(true_label)
            else:
                true_label_bin = None

            raw_batch.append(
                StreamEvent(
                    event_id=unique_event_id,
                    event_timestamp=now_iso,
                    features=payload,
                    ground_truth_label=true_label_bin,
                    source_index=pos,
                )
            )
        return raw_batch, drift_gt

    def step_next_window(self) -> Optional[dict[str, Any]]:
        """Execute exactly one window safely across all selected models; guarded against duplicates."""
        from ..labels import StoredPredictionRecord

        with self._step_lock:
            if self.status not in {"RUNNING", "READY"}:
                return None

            next_win = self.current_window + 1
            if next_win > self.total_windows:
                if self.loop:
                    # Wrap replay chunk index cleanly while incrementing simulation window counter
                    pass
                else:
                    self.status = "COMPLETED"
                    self.build_and_save_summary()
                    return None

            if next_win in self._executed_window_indices:
                return None

            self.status = "RUNNING"
            chunk_pos = (next_win - 1) % len(self._replay_chunks)
            base_chunk = self._replay_chunks[chunk_pos]
            raw_batch, drift_gt = self._build_raw_batch(base_chunk, next_win)

            labels_by_id = {
                evt.event_id: evt.ground_truth_label
                for evt in raw_batch
                if evt.ground_truth_label is not None
            }

            window_records: dict[str, dict[str, Any]] = {}
            for model_key, slot in self.slots.items():
                res = slot.consumer.process_batch(raw_batch, persist=False)
                if res.processed or res.failed:
                    slot.consumer._persist_batch(
                        BatchProcessingResult(processed=res.processed, failed=res.failed, labels=[])
                    )

                if res.processed:
                    stored = [
                        StoredPredictionRecord.from_processed_event(
                            evt, id_column=self.config.data.id_column
                        )
                        for evt in res.processed
                    ]
                    slot.label_store.register_predictions_batch(
                        stored, id_column=self.config.data.id_column
                    )
                    slot.label_queue.enqueue_window(
                        window_idx=next_win,
                        events=res.processed,
                        labels_by_id=labels_by_id,
                    )

                due_labels = slot.label_queue.pop_due(current_window=next_win)
                if due_labels:
                    slot.label_store.submit_labels_batch(
                        due_labels, source="simulation_label_queue"
                    )
                    with slot.labels_file.open("a", encoding="utf-8") as handle:
                        for item in due_labels:
                            handle.write(
                                json.dumps(
                                    {
                                        "event_id": item["event_id"],
                                        "arrival_timestamp": item["arrival_timestamp"],
                                        "target_column": self.config.data.target_column,
                                        "ground_truth_label": item["ground_truth_label"],
                                        "source": item["source"],
                                        "arrival_window": next_win,
                                    },
                                    allow_nan=False,
                                )
                                + "\n"
                            )

                events = res.processed
                window_df = pd.DataFrame([e.customer_features for e in events])
                preds_arr = np.asarray([e.prediction for e in events])
                probs_list = [e.prediction_probability for e in events]
                probs_arr = (
                    np.asarray(probs_list, dtype=float)
                    if all(p is not None for p in probs_list)
                    else None
                )

                win_id = f"{slot.model_name}_win_{next_win:04d}"
                dd_rep = slot.data_drift_detector.detect(window_df, batch_id=win_id)
                pd_rep = slot.prediction_drift_detector.detect(
                    incoming_predictions=preds_arr,
                    incoming_probabilities=probs_arr,
                    batch_id=win_id,
                )
                dq_rep = slot.data_quality_monitor.detect(window_df, batch_id=win_id)

                avail = slot.label_store.get_availability_report(
                    coverage_threshold=self.config.alerting.min_label_coverage_for_performance
                )
                matched = slot.label_store.get_matched_records()
                eval_met = slot.evaluator.evaluate_records(
                    matched_records=matched, pending_count=avail.pending_labels
                )
                perf_rep = slot.performance_monitor.detect(
                    matched_records=matched, availability_report=avail, batch_id=win_id
                )
                alert = slot.escalation_engine.evaluate_window(
                    batch_id=win_id,
                    data_drift_report=dd_rep,
                    prediction_drift_report=pd_rep,
                    data_quality_report=dq_rep,
                    availability_report=avail,
                    performance_report=perf_rep,
                    performance_metrics=eval_met,
                    model_version=slot.version,
                )

                with slot.predictions_file.open("r", encoding="utf-8") as pf:
                    total_preds_persisted = sum(1 for l in pf if l.strip())

                state_record = {
                    "window_id": win_id,
                    "window_index": int(next_win),
                    "total_windows": int(self.total_windows),
                    "timestamp": utc_now_iso(),
                    "source": "simulation_replayed_stream",
                    "pipeline_id": slot.pipeline_id,
                    "model_id": slot.model_name,
                    "display_name": slot.display_name,
                    "model_version": slot.version,
                    "adapter_type": slot.adapter_type,
                    "mode": "simulated",
                    "is_simulated": True,
                    "is_replayed_test_data": True,
                    "replay_notice": (
                        f"SIMULATED / REPLAYED HELD-OUT DATA — Window {next_win}/{self.total_windows} "
                        f"(drift={drift_gt['drift_type']}, feature={drift_gt['drifted_feature']}, "
                        f"multiplier={drift_gt['effective_multiplier']:.2f}x)."
                    ),
                    "drift_ground_truth": drift_gt,
                    "label_queue": {
                        "delay_windows": self.label_delay_windows,
                        "availability_rate": self.label_availability_rate,
                        "due_released_in_window": len(due_labels),
                        "queued_labels": slot.label_queue.queued_count,
                        "last_label_arrival_window": slot.label_queue.last_arrival_window,
                    },
                    "window_events_count": len(events),
                    "failed_in_window": len(res.failed),
                    "total_predictions_persisted": total_preds_persisted,
                    "data_drift": dd_rep.to_dict(),
                    "prediction_drift": pd_rep.to_dict(),
                    "data_quality": dq_rep.to_dict(),
                    "availability_report": avail.to_dict(),
                    "evaluation_metrics": eval_met.to_dict(),
                    "performance_monitor": perf_rep.to_dict(),
                    "alert": alert.to_dict(),
                }
                with slot.monitoring_state_file.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(state_record, allow_nan=False) + "\n")
                slot.history.append(state_record)
                window_records[model_key] = state_record

            self._executed_window_indices.add(next_win)
            self.current_window = next_win
            self.window_timeline.append(
                {
                    "window_index": next_win,
                    "drift_injected": drift_gt["is_drift_injected"],
                    "effective_multiplier": drift_gt["effective_multiplier"],
                    "labels_released": any(
                        r["label_queue"]["due_released_in_window"] > 0 for r in window_records.values()
                    ),
                }
            )
            if not self.loop and self.current_window >= self.total_windows:
                self.status = "COMPLETED"

            self.build_and_save_summary()
            return {
                "window_index": next_win,
                "total_windows": self.total_windows,
                "status": self.status,
                "drift_ground_truth": drift_gt,
                "models": window_records,
            }

    def build_and_save_summary(self) -> dict[str, Any]:
        """Persist current cumulative multi-model simulation summary JSON."""
        model_summaries: list[dict[str, Any]] = []
        for model_key, slot in self.slots.items():
            latest = slot.history[-1] if slot.history else None
            avail = (latest or {}).get("availability_report") or {}
            eval_met = (latest or {}).get("evaluation_metrics") or {}
            dd = (latest or {}).get("data_drift") or {}
            pd_sig = (latest or {}).get("prediction_drift") or {}
            dq = (latest or {}).get("data_quality") or {}
            alert = (latest or {}).get("alert") or {}
            lq = (latest or {}).get("label_queue") or {}

            sufficient = bool(avail.get("coverage_sufficient") and eval_met.get("sufficient_samples"))
            model_summaries.append(
                {
                    "model_name": model_key,
                    "display_name": slot.display_name,
                    "version": slot.version,
                    "adapter_type": slot.adapter_type,
                    "windows_evaluated": len(slot.history),
                    "total_predictions_persisted": (latest or {}).get("total_predictions_persisted", 0),
                    "total_failed_persisted": 0,
                    "labels_matched": avail.get("labels_received", 0),
                    "pending_labels": avail.get("pending_labels", 0),
                    "label_coverage_pct": avail.get("label_coverage_pct", 0.0),
                    "evidence_sufficient": sufficient,
                    "accuracy": eval_met.get("accuracy") if sufficient else None,
                    "precision": eval_met.get("precision") if sufficient else None,
                    "recall": eval_met.get("recall") if sufficient else None,
                    "f1_score": eval_met.get("f1_score") if sufficient else None,
                    "roc_auc": eval_met.get("roc_auc") if sufficient else None,
                    "data_drift_detected": bool(dd.get("detected", False)),
                    "prediction_drift_detected": bool(pd_sig.get("detected", False)),
                    "prediction_drift_score": pd_sig.get("summary_score"),
                    "data_quality_detected": bool(dq.get("detected", False)),
                    "latest_alert_status": alert.get("status", "UNAVAILABLE"),
                    "latest_alert_severity": alert.get("severity", "none"),
                    "last_label_arrival_window": lq.get("last_label_arrival_window"),
                    "storage_dir": str(slot.model_dir),
                }
            )

        summary = {
            "updated_at": utc_now_iso(),
            "mode": "simulated",
            "simulation_status": self.status,
            "current_window": self.current_window,
            "total_windows": self.total_windows,
            "pipeline_id": self.pipeline_id,
            "is_simulated": True,
            "is_replayed_test_data": True,
            "drift_config": {
                "drift_type": self.drift_type,
                "drift_start_window": self.drift_start_window,
                "drifted_feature": self.drifted_feature,
                "drift_magnitude": self.drift_magnitude,
            },
            "label_queue_config": {
                "delay_windows": self.label_delay_windows,
                "availability_rate": self.label_availability_rate,
                "out_of_order_labels": self.out_of_order_labels,
            },
            "models": model_summaries,
        }
        summary_file = self.multi_model_dir / "multi_model_monitoring_summary.json"
        summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
