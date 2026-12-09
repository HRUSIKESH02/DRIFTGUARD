"""Multi-model streaming, isolated label storage, and independent monitoring runner.

Loads versioned models from `models/registry/registry.json` and maintains completely
isolated predictions, delayed SQLite labels, 5 monitoring signals, performance
history, and alert history per model under `data/multi_model/<model_name>/`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import random
import threading
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from ..adapters import create_adapter
from ..core.config import DriftGuardConfig
from ..core.exceptions import DriftGuardError
from ..core.logger import get_logger
from ..data.telco_loader import TelcoChurnDataLoader, build_telco_churn_schema
from ..evaluation.metrics import ClassificationMetrics
from ..training.preprocessing import (
    clean_telco_dataframe,
    prepare_telco_features_and_target,
)
from ..training.splitter import stratified_train_val_test_split
from .consumer import StreamingConsumer
from .event_schema import BatchProcessingResult, ProcessedStreamEvent, utc_now_iso
from .live_runner import _enforce_jsonl_retention, _unlink_live_artifact
from .producer import StreamingProducer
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

logger = get_logger("streaming.multi_model")


def _prepare_model_features(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = clean_telco_dataframe(df)
    drop_cols = [col for col in ("customerID", "Churn") if col in cleaned.columns]
    return cleaned.drop(columns=drop_cols)


def _count_jsonl_lines(path: Path) -> int:
    if not path.exists() or not path.is_file():
        return 0
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


@dataclass(slots=True)
class ModelMonitoringSlot:
    """Isolated runtime monitoring state, stores, and detectors for a single registered model."""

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
    window_buffer: list[ProcessedStreamEvent] = field(default_factory=list)
    failed_buffer: int = 0
    pending_scheduled_labels: list[tuple[int, dict[str, Any]]] = field(default_factory=list)
    window_counter: int = 0


class MultiModelMonitoringRunner:
    """Fans incoming batches out to all registered models with strict per-model isolation."""

    def __init__(
        self,
        config: DriftGuardConfig,
        registry_path: Optional[Path] = None,
        multi_model_dir: Optional[Path] = None,
        mode: str = "finite",
        batch_size: int = 50,
        window_size: int = 50,
        interval_seconds: float = 0.0,
        max_records: Optional[int] = 200,
        label_delay_batches: int = 1,
        label_arrival_ratio: float = 0.85,
        out_of_order_labels: bool = True,
        source_dataset: Optional[pd.DataFrame] = None,
        replay_held_out_only: bool = True,
        pipeline_id: str = "multi_model_telco",
        random_state: Optional[int] = None,
        selected_models: Optional[Sequence[str]] = None,
    ) -> None:
        self.config = config
        self.mode = mode.strip().lower()
        if self.mode not in {"finite", "continuous"}:
            raise ValueError("mode must be 'finite' or 'continuous'.")

        self.registry_path = Path(
            registry_path
            if registry_path is not None
            else Path(config.paths.models_dir) / "registry" / "registry.json"
        )
        if not self.registry_path.exists():
            raise DriftGuardError(
                f"Multi-model registry not found at '{self.registry_path}'. "
                "Train models first with --train-all-models."
            )

        self.multi_model_dir = Path(
            multi_model_dir
            if multi_model_dir is not None
            else Path(config.project_root) / "data" / "multi_model"
        )
        self.multi_model_dir.mkdir(parents=True, exist_ok=True)
        self._reset_sentinel = self.multi_model_dir / ".reset_requested"

        self.batch_size = int(batch_size)
        self.window_size = int(window_size)
        self.interval_seconds = float(interval_seconds)
        self.max_records = int(max_records) if (max_records is not None) else (200 if self.mode == "finite" else None)
        self.label_delay_batches = int(label_delay_batches)
        self.label_arrival_ratio = float(label_arrival_ratio)
        self.out_of_order_labels = bool(out_of_order_labels)
        self.replay_held_out_only = bool(replay_held_out_only)
        self.pipeline_id = str(pipeline_id).strip() or "multi_model_telco"
        self._source_dataset = source_dataset
        self._selected_models = set(selected_models) if selected_models else None
        self._rng = random.Random(
            int(random_state if random_state is not None else config.training.random_state)
        )
        self._stop_event = threading.Event()
        self._producer: Optional[StreamingProducer] = None

        self.stream_config = StreamConfig(
            delivery_mode="batch",
            batch_size=self.batch_size,
            arrival_interval_seconds=self.interval_seconds,
            max_records=self.max_records,
            loop=(self.mode == "continuous"),
            output_format="jsonl",
            overwrite_output=False,
            replay_held_out_only=self.replay_held_out_only,
            adapter_type=config.model.adapter_type,
            model_name=config.model.model_name,
            model_path=config.model.model_path,
            dataset_path=config.data.reference_file,
            target_column=config.data.target_column,
            id_column=config.data.id_column,
            strict_schema=config.data.strict_schema,
            allow_missing_total_charges=config.data.allow_missing_total_charges,
            random_state=config.training.random_state,
            train_ratio=config.training.train_ratio,
            val_ratio=config.training.val_ratio,
            test_ratio=config.training.test_ratio,
        )

        self.slots: dict[str, ModelMonitoringSlot] = {}
        self._init_slots()

    def __enter__(self) -> "MultiModelMonitoringRunner":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def stop(self) -> None:
        """Request graceful stop for producer and all model consumers."""
        self._stop_event.set()
        if self._producer is not None:
            self._producer.stop()
        for slot in self.slots.values():
            slot.consumer.stop()

    def close(self) -> None:
        """Close all isolated SQLite stores cleanly."""
        self.stop()
        for slot in self.slots.values():
            slot.label_store.close()
            slot.alert_history_store.close()

    def _init_slots(self) -> None:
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
            raise DriftGuardError(f"Registry at '{self.registry_path}' contains no trained models.")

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
        reference_df = full_df.loc[split.X_train.index].copy()
        incoming_schema = build_telco_churn_schema(
            require_target=False,
            allow_missing_total_charges=self.config.data.allow_missing_total_charges,
        )

        for model_key, info in models_map.items():
            if self._selected_models is not None and model_key not in self._selected_models:
                continue

            model_dir = self.multi_model_dir / model_key
            model_dir.mkdir(parents=True, exist_ok=True)
            preds_file = model_dir / "stream_predictions.jsonl"
            labels_file = model_dir / "stream_labels.jsonl"
            failed_file = model_dir / "stream_failed_events.jsonl"
            state_file = model_dir / "monitoring_state.jsonl"
            labels_db = model_dir / "driftguard_labels.db"
            alerts_db = model_dir / "driftguard_alerts.db"

            adapter_type = str(info["adapter_type"])
            artifact_path = Path(info["artifact_path"])
            adapter = create_adapter(adapter_type=adapter_type, model_name=model_key)
            adapter.load_model(artifact_path)

            slot_stream_cfg = StreamConfig(
                delivery_mode="batch",
                batch_size=self.batch_size,
                arrival_interval_seconds=self.interval_seconds,
                max_records=self.max_records,
                loop=(self.mode == "continuous"),
                output_format="jsonl",
                predictions_output_file=preds_file,
                labels_output_file=labels_file,
                failed_events_file=failed_file,
                overwrite_output=False,
                replay_held_out_only=self.replay_held_out_only,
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
                reference_data=reference_df,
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
            pd_det.fit_from_adapter(adapter, reference_df, feature_preparer=_prepare_model_features)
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
            esc_engine = AlertEscalationEngine(
                config=self.config.alerting,
                history_store=alert_store,
                pipeline_id=self.pipeline_id,
                model_id=model_key,
                model_version=str(info.get("latest_version", "v1")),
            )

            self.slots[model_key] = ModelMonitoringSlot(
                model_name=model_key,
                display_name=str(info.get("display_name", model_key)),
                version=str(info.get("latest_version", "v1")),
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
                window_counter=_count_jsonl_lines(state_file),
            )

        if not self.slots:
            raise DriftGuardError("No matching models found in registry to monitor.")

    def _schedule_slot_labels(
        self,
        slot: ModelMonitoringSlot,
        labels: Sequence[Any],
        pred_ts_map: Mapping[str, datetime],
        step_idx: int,
    ) -> None:
        if not labels or self.label_arrival_ratio <= 0.0:
            return
        for lbl in labels:
            if self._rng.random() > self.label_arrival_ratio:
                continue
            jitter = self._rng.randint(0, 1) if self.out_of_order_labels else 0
            due_step = step_idx + self.label_delay_batches + jitter
            pred_dt = pred_ts_map.get(lbl.event_id, datetime.now(timezone.utc))
            now_dt = datetime.now(timezone.utc)
            offset = max(0.05, (due_step - step_idx) * max(0.25, self.interval_seconds))
            arrival_dt = max(now_dt, pred_dt + timedelta(seconds=offset))
            slot.pending_scheduled_labels.append(
                (
                    due_step,
                    {
                        "event_id": lbl.event_id,
                        "ground_truth_label": lbl.ground_truth_label,
                        "arrival_timestamp": arrival_dt.isoformat(),
                        "source": "multi_model_delayed_label_feed",
                    },
                )
            )

    def _flush_slot_labels(self, slot: ModelMonitoringSlot, current_step: int) -> None:
        due: list[dict[str, Any]] = []
        remaining: list[tuple[int, dict[str, Any]]] = []
        for due_step, payload in slot.pending_scheduled_labels:
            if due_step <= current_step:
                due.append(payload)
            else:
                remaining.append((due_step, payload))
        slot.pending_scheduled_labels = remaining
        if not due:
            return
        if self.out_of_order_labels and len(due) > 1:
            self._rng.shuffle(due)
        slot.label_store.submit_labels_batch(due, source="multi_model_delayed_label_feed")
        slot.labels_file.parent.mkdir(parents=True, exist_ok=True)
        with slot.labels_file.open("a", encoding="utf-8") as handle:
            for item in due:
                handle.write(
                    json.dumps(
                        {
                            "event_id": item["event_id"],
                            "arrival_timestamp": item["arrival_timestamp"],
                            "target_column": self.config.data.target_column,
                            "ground_truth_label": item["ground_truth_label"],
                            "source": item["source"],
                        },
                        allow_nan=False,
                    )
                    + "\n"
                )

    def _evaluate_slot_window(
        self,
        slot: ModelMonitoringSlot,
        trigger_reason: str,
    ) -> dict[str, Any]:
        slot.window_counter += 1
        window_id = f"{slot.model_name}_win_{slot.window_counter:04d}"
        events = slot.window_buffer
        window_df = pd.DataFrame([e.customer_features for e in events])
        preds_arr = np.asarray([e.prediction for e in events])
        probs_list = [e.prediction_probability for e in events]
        probs_arr = (
            np.asarray(probs_list, dtype=float)
            if all(p is not None for p in probs_list)
            else None
        )

        dd_rep = slot.data_drift_detector.detect(window_df, batch_id=window_id)
        pd_rep = slot.prediction_drift_detector.detect(
            incoming_predictions=preds_arr,
            incoming_probabilities=probs_arr,
            batch_id=window_id,
        )
        dq_rep = slot.data_quality_monitor.detect(window_df, batch_id=window_id)

        avail = slot.label_store.get_availability_report(
            coverage_threshold=self.config.alerting.min_label_coverage_for_performance
        )
        matched = slot.label_store.get_matched_records()
        eval_met = slot.evaluator.evaluate_records(
            matched_records=matched, pending_count=avail.pending_labels
        )
        perf_rep = slot.performance_monitor.detect(
            matched_records=matched, availability_report=avail, batch_id=window_id
        )
        alert = slot.escalation_engine.evaluate_window(
            batch_id=window_id,
            data_drift_report=dd_rep,
            prediction_drift_report=pd_rep,
            data_quality_report=dq_rep,
            availability_report=avail,
            performance_report=perf_rep,
            performance_metrics=eval_met,
        )

        record = {
            "window_id": window_id,
            "timestamp": utc_now_iso(),
            "source": "multi_model_monitoring_pipeline",
            "pipeline_id": slot.pipeline_id,
            "model_id": slot.model_name,
            "display_name": slot.display_name,
            "model_version": slot.version,
            "adapter_type": slot.adapter_type,
            "mode": self.mode,
            "trigger_reason": trigger_reason,
            "is_replayed_test_data": self.replay_held_out_only,
            "replay_notice": (
                "Replayed held-out Telco test records evaluated independently per model."
                if self.replay_held_out_only
                else "Custom incoming batch evaluated independently per model."
            ),
            "window_events_count": len(events),
            "failed_in_window": slot.failed_buffer,
            "total_predictions_persisted": _count_jsonl_lines(slot.predictions_file),
            "total_failed_persisted": _count_jsonl_lines(slot.failed_events_file),
            "data_drift": dd_rep.to_dict(),
            "prediction_drift": pd_rep.to_dict(),
            "data_quality": dq_rep.to_dict(),
            "availability_report": avail.to_dict(),
            "evaluation_metrics": eval_met.to_dict(),
            "performance_monitor": perf_rep.to_dict(),
            "alert": alert.to_dict(),
        }
        with slot.monitoring_state_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, allow_nan=False) + "\n")
        if self.mode == "continuous":
            for path in (
                slot.monitoring_state_file,
                slot.predictions_file,
                slot.labels_file,
                slot.failed_events_file,
            ):
                _enforce_jsonl_retention(path)

        slot.window_buffer = []
        slot.failed_buffer = 0
        return record

    def _handle_pending_reset(self) -> bool:
        """Close per-model SQLite stores, delete accumulated logs, and re-open cleanly on reset."""
        if not self._reset_sentinel.exists():
            return False
        logger.info("Detected reset sentinel '%s'; resetting multi-model live storage.", self._reset_sentinel)
        self.close()

        summary_file = self.multi_model_dir / "multi_model_monitoring_summary.json"
        for slot in self.slots.values():
            for target in (
                slot.predictions_file,
                slot.labels_file,
                slot.failed_events_file,
                slot.monitoring_state_file,
                slot.labels_db_path,
                slot.alerts_db_path,
            ):
                try:
                    _unlink_live_artifact(target)
                except OSError as exc:
                    logger.warning("Could not delete '%s' during multi-model reset: %s", target, exc)

        for extra in (summary_file, self._reset_sentinel):
            try:
                _unlink_live_artifact(extra)
            except OSError:
                pass

        from ..alerts import AlertEscalationEngine, AlertHistoryStore
        from ..labels import SQLiteLabelStore

        for model_key, slot in self.slots.items():
            slot.label_store = SQLiteLabelStore(db_path=slot.labels_db_path)
            slot.alert_history_store = AlertHistoryStore(
                db_path=slot.alerts_db_path,
                pipeline_id=slot.pipeline_id,
                model_id=model_key,
            )
            slot.escalation_engine = AlertEscalationEngine(
                config=self.config.alerting,
                history_store=slot.alert_history_store,
                pipeline_id=slot.pipeline_id,
                model_id=model_key,
                model_version=slot.version,
            )
            slot.window_buffer = []
            slot.failed_buffer = 0
            slot.pending_scheduled_labels.clear()
            slot.window_counter = 0
        return True

    def close(self) -> None:
        """Close all per-model SQLite stores cleanly (essential for Windows file handles)."""
        for slot in self.slots.values():
            try:
                slot.label_store.close()
            except Exception:
                pass
            try:
                slot.alert_history_store.close()
            except Exception:
                pass

    def run(self, flush_remaining_labels_on_end: bool = True) -> dict[str, Any]:
        """Execute isolated multi-model streaming and monitoring across all registered models."""
        from ..labels import StoredPredictionRecord, parse_iso_timestamp

        self._stop_event.clear()
        self._producer = StreamingProducer(
            dataset=self._source_dataset,
            config=self.stream_config,
            target_column=self.config.data.target_column,
        )

        step_idx = 0
        total_events = 0
        try:
            for raw_batch in self._producer.emit_events():
                if self._stop_event.is_set():
                    self._producer.stop()
                    break
                if self._handle_pending_reset():
                    step_idx = 0
                    total_events = 0

                step_idx += 1
                total_events += len(raw_batch)

                for slot in self.slots.values():
                    res = slot.consumer.process_batch(raw_batch, persist=False)
                    if res.processed or res.failed:
                        slot.consumer._persist_batch(
                            BatchProcessingResult(
                                processed=res.processed, failed=res.failed, labels=[]
                            )
                        )
                    slot.failed_buffer += len(res.failed)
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
                        ts_map = {
                            evt.event_id: parse_iso_timestamp(evt.processing_timestamp)
                            for evt in res.processed
                        }
                        self._schedule_slot_labels(slot, res.labels, ts_map, step_idx)
                        slot.window_buffer.extend(res.processed)

                    self._flush_slot_labels(slot, step_idx)
                    if len(slot.window_buffer) >= self.window_size:
                        self._evaluate_slot_window(slot, trigger_reason="completed_window")

            # Flush pending delayed labels & trailing buffered records cleanly
            for slot in self.slots.values():
                if flush_remaining_labels_on_end and slot.pending_scheduled_labels:
                    self._flush_slot_labels(
                        slot, current_step=step_idx + self.label_delay_batches + 10
                    )
                if slot.window_buffer:
                    self._evaluate_slot_window(
                        slot,
                        trigger_reason="graceful_shutdown_flush"
                        if self._stop_event.is_set()
                        else "final_flush",
                    )

            return self.build_and_save_summary(total_events_in_run=total_events)
        finally:
            self.close()

    def build_and_save_summary(self, total_events_in_run: int = 0) -> dict[str, Any]:
        """Collect cumulative per-model monitoring results and save summary JSON."""
        model_summaries: list[dict[str, Any]] = []
        for model_key, slot in self.slots.items():
            avail = slot.label_store.get_availability_report(
                coverage_threshold=self.config.alerting.min_label_coverage_for_performance
            )
            matched = slot.label_store.get_matched_records()
            eval_met = slot.evaluator.evaluate_records(
                matched_records=matched, pending_count=avail.pending_labels
            )
            latest_alert = slot.alert_history_store.get_latest_alert(
                pipeline_id=slot.pipeline_id, model_id=model_key
            )
            latest_state = None
            if slot.monitoring_state_file.exists():
                lines = [
                    l for l in slot.monitoring_state_file.read_text(encoding="utf-8").splitlines() if l.strip()
                ]
                if lines:
                    latest_state = json.loads(lines[-1])

            sufficient = bool(avail.coverage_sufficient and eval_met.sufficient_samples)
            dd = (latest_state or {}).get("data_drift") or {}
            pd_sig = (latest_state or {}).get("prediction_drift") or {}
            dq = (latest_state or {}).get("data_quality") or {}

            model_summaries.append(
                {
                    "model_name": model_key,
                    "display_name": slot.display_name,
                    "version": slot.version,
                    "adapter_type": slot.adapter_type,
                    "windows_evaluated": slot.window_counter,
                    "total_predictions_persisted": _count_jsonl_lines(slot.predictions_file),
                    "total_failed_persisted": _count_jsonl_lines(slot.failed_events_file),
                    "labels_matched": avail.labels_received,
                    "pending_labels": avail.pending_labels,
                    "label_coverage_pct": avail.label_coverage_pct,
                    "evidence_sufficient": sufficient,
                    "accuracy": eval_met.accuracy if sufficient else None,
                    "precision": eval_met.precision if sufficient else None,
                    "recall": eval_met.recall if sufficient else None,
                    "f1_score": eval_met.f1_score if sufficient else None,
                    "roc_auc": eval_met.roc_auc if sufficient else None,
                    "data_drift_detected": bool(dd.get("detected", False)),
                    "prediction_drift_detected": bool(pd_sig.get("detected", False)),
                    "prediction_drift_score": pd_sig.get("summary_score"),
                    "data_quality_detected": bool(dq.get("detected", False)),
                    "latest_alert_status": (latest_alert or {}).get("status", "UNAVAILABLE"),
                    "latest_alert_severity": (latest_alert or {}).get("severity", "none"),
                    "storage_dir": str(slot.model_dir),
                }
            )

        summary = {
            "updated_at": utc_now_iso(),
            "mode": self.mode,
            "pipeline_id": self.pipeline_id,
            "total_events_in_run": total_events_in_run,
            "is_replayed_test_data": self.replay_held_out_only,
            "models": model_summaries,
        }
        summary_file = self.multi_model_dir / "multi_model_monitoring_summary.json"
        summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
