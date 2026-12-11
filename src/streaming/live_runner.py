"""End-to-end live streaming, delayed-label matching, and monitoring runner.

Reuses existing Phase 2-7 DriftGuard components (StreamingProducer, StreamingConsumer,
SQLiteLabelStore, DataDriftDetector, PredictionDriftDetector, DataQualityMonitor,
DelayedLabelPerformanceEvaluator, PerformanceMonitor, AlertEscalationEngine,
RootCauseAnalyzer, RecommendationEngine) while persisting strictly into isolated
append-only `data/live/` storage.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import random
import threading
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from ..adapters import create_adapter
from ..core.config import DriftGuardConfig

if TYPE_CHECKING:
    from ..alerts import Alert, AlertEscalationEngine, AlertHistoryStore
    from ..labels import (
        DelayedLabelPerformanceEvaluator,
        LabelAvailabilityReport,
        LabelBatchIngestionSummary,
        PerformanceMetricsResult,
        PerformanceMonitor,
        SQLiteLabelStore,
    )
    from ..monitoring import DetectorReport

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
from .dynamic_generator import DynamicLiveBatchGenerator
from .event_schema import BatchProcessingResult, GroundTruthRecord, ProcessedStreamEvent, utc_now_iso
from .producer import StreamingProducer
from .stream_config import StreamConfig

logger = get_logger("streaming.live_runner")


@dataclass(slots=True)
class LiveRunSummary:
    """Structured summary produced after a finite or interrupted live monitoring run."""

    mode: str
    pipeline_id: str
    model_id: str
    is_replayed_test_data: bool
    windows_evaluated: int
    total_events_received: int
    total_predictions_persisted: int
    total_failed_events: int
    labels_matched: int
    pending_labels: int
    label_coverage_pct: float
    latest_accuracy: Optional[float]
    latest_f1_score: Optional[float]
    latest_alert_status: Optional[str]
    stopped_early: bool
    live_state_file: str
    labels_db_path: str
    alerts_db_path: str
    window_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _prepare_model_features(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = clean_telco_dataframe(df)
    drop_cols = [col for col in ("customerID", "Churn") if col in cleaned.columns]
    return cleaned.drop(columns=drop_cols)


def _load_baseline_classification_metrics(experiments_dir: Path) -> ClassificationMetrics:
    eval_path = Path(experiments_dir) / "baseline_evaluation.json"
    if not eval_path.exists():
        raise DriftGuardError(
            f"Baseline evaluation file not found at '{eval_path}'. Run baseline training first."
        )
    raw = json.loads(eval_path.read_text(encoding="utf-8"))
    selected = raw.get("selected_model_name")
    for cand in raw.get("candidates", []):
        if cand.get("model_name") == selected:
            vm = cand["validation_metrics"]
            return ClassificationMetrics(
                accuracy=float(vm["accuracy"]),
                precision=float(vm["precision"]),
                recall=float(vm["recall"]),
                f1_score=float(vm["f1_score"]),
                roc_auc=float(vm["roc_auc"]) if vm.get("roc_auc") is not None else None,
                confusion_matrix=vm["confusion_matrix"],
                sample_count=int(vm["sample_count"]),
                positive_rate=float(vm["positive_rate"]),
            )
    raise DriftGuardError(f"Selected baseline model '{selected}' missing from {eval_path}.")


def _count_existing_jsonl_lines(path: Path) -> int:
    if not path.exists() or not path.is_file():
        return 0
    count = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                count += 1
    return count


def _enforce_jsonl_retention(path: Path, max_lines: int = 8000, keep_lines: int = 4000) -> None:
    """Keep append-only continuous JSONL logs bounded so disk usage never grows unboundedly."""
    try:
        if not path.exists() or not path.is_file():
            return
        # Fast size pre-check (~250 bytes min avg line) avoids opening small/test JSONLs
        if path.stat().st_size < max_lines * 200:
            return
        lines = [ln for ln in path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
        if len(lines) <= max_lines:
            return
        trimmed = lines[-keep_lines:]
        tmp_path = path.with_name(f"{path.name}.tmp")
        tmp_path.write_text("\n".join(trimmed) + "\n", encoding="utf-8")
        os.replace(tmp_path, path)
    except OSError as exc:
        logger.warning("Failed JSONL retention trim for '%s': %s", path, exc)


def _unlink_live_artifact(path: Path) -> None:
    for candidate in (
        path,
        Path(f"{path}-journal"),
        Path(f"{path}-wal"),
        Path(f"{path}-shm"),
    ):
        if candidate.exists():
            candidate.unlink()


class LiveMonitoringRunner:
    """Coordinates live append-only streaming, delayed label matching, and multi-signal monitoring."""

    def __init__(
        self,
        config: DriftGuardConfig,
        mode: Optional[str] = None,
        batch_size: Optional[int] = None,
        window_size: Optional[int] = None,
        interval_seconds: Optional[float] = None,
        max_records: Optional[int] = None,
        label_delay_batches: Optional[int] = None,
        label_arrival_ratio: Optional[float] = None,
        out_of_order_labels: Optional[bool] = None,
        source_dataset: Optional[pd.DataFrame] = None,
        replay_held_out_only: bool = True,
        random_state: Optional[int] = None,
        dynamic_stream: Optional[bool] = None,
    ) -> None:
        self.config = config
        live_cfg = config.live

        self.mode = str(mode or live_cfg.default_mode).strip().lower()
        if self.mode not in {"finite", "continuous"}:
            raise ValueError(f"Unsupported live mode '{self.mode}'. Expected 'finite' or 'continuous'.")

        self.batch_size = int(batch_size if batch_size is not None else live_cfg.batch_size)
        self.window_size = int(window_size if window_size is not None else live_cfg.monitoring_window_size)
        self.interval_seconds = float(
            interval_seconds if interval_seconds is not None else live_cfg.arrival_interval_seconds
        )
        if max_records is not None:
            self.max_records: Optional[int] = int(max_records)
        else:
            self.max_records = live_cfg.max_records if self.mode == "finite" else None

        self.label_delay_batches = int(
            label_delay_batches if label_delay_batches is not None else live_cfg.label_delay_batches
        )
        self.label_arrival_ratio = float(
            label_arrival_ratio if label_arrival_ratio is not None else live_cfg.label_arrival_ratio
        )
        self.out_of_order_labels = (
            bool(out_of_order_labels)
            if out_of_order_labels is not None
            else bool(live_cfg.out_of_order_labels)
        )
        self._seed = random_state
        self.dynamic_stream: bool = (
            False
            if source_dataset is not None
            else (bool(dynamic_stream) if dynamic_stream is not None else (self.mode == "continuous"))
        )
        self.replay_held_out_only = False if self.dynamic_stream else bool(replay_held_out_only)
        if self.dynamic_stream and random_state is None:
            self._rng = random.Random()
        else:
            self._rng = random.Random(
                int(random_state if random_state is not None else config.training.random_state)
            )
        self._dynamic_generator: Optional[DynamicLiveBatchGenerator] = None
        self._current_regime_name: Optional[str] = None

        self._stop_event = threading.Event()
        self._producer: Optional[StreamingProducer] = None
        self._consumer: Optional[StreamingConsumer] = None

        live_dir = Path(live_cfg.live_data_dir)
        live_dir.mkdir(parents=True, exist_ok=True)
        self.live_dir = live_dir
        self._reset_sentinel = self.live_dir / ".reset_requested"
        self.predictions_file = Path(live_cfg.predictions_output_file)
        self.labels_file = Path(live_cfg.labels_output_file)
        self.failed_events_file = Path(live_cfg.failed_events_file)
        self.monitoring_state_file = Path(live_cfg.monitoring_state_file)
        self.labels_db_path = Path(live_cfg.labels_db_path)
        self.alerts_db_path = Path(live_cfg.alerts_db_path)

        self.pipeline_id = str(live_cfg.pipeline_id).strip() or "live_telco_pipeline"
        self.model_id = str(live_cfg.model_id).strip() or "baseline_churn_model_live"

        self.stream_config = StreamConfig(
            delivery_mode="batch",
            batch_size=self.batch_size,
            arrival_interval_seconds=self.interval_seconds,
            max_records=self.max_records,
            loop=(self.mode == "continuous"),
            output_format="jsonl",
            predictions_output_file=self.predictions_file,
            labels_output_file=self.labels_file,
            failed_events_file=self.failed_events_file,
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

        # Initialize persistent SQLite stores & monitoring components cleanly
        from ..alerts import AlertHistoryStore
        from ..labels import SQLiteLabelStore

        self.label_store = SQLiteLabelStore(db_path=self.labels_db_path)
        self.alert_history_store = AlertHistoryStore(
            db_path=self.alerts_db_path,
            pipeline_id=self.pipeline_id,
            model_id=self.model_id,
        )

        self._source_dataset = source_dataset
        self._pending_scheduled_labels: list[tuple[int, dict[str, Any]]] = []
        self._window_counter = _count_existing_jsonl_lines(self.monitoring_state_file)

        self._init_detectors()

    def __enter__(self) -> "LiveMonitoringRunner":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close SQLite connections cleanly."""
        self.stop()
        if getattr(self, "label_store", None) is not None:
            self.label_store.close()
        if getattr(self, "alert_history_store", None) is not None:
            self.alert_history_store.close()

    def stop(self) -> None:
        """Request graceful stop for producer, consumer, and runner loops."""
        self._stop_event.set()
        if self._producer is not None:
            self._producer.stop()
        if self._consumer is not None:
            self._consumer.stop()

    @property
    def is_stopped(self) -> bool:
        return self._stop_event.is_set()

    def _init_detectors(self) -> None:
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

        self.adapter = create_adapter(
            adapter_type=self.config.model.adapter_type,
            model_name=self.config.model.model_name,
        )
        self.adapter.load_model(self.config.model.model_path)

        from ..alerts import AlertEscalationEngine
        from ..labels import DelayedLabelPerformanceEvaluator, PerformanceMonitor
        from ..monitoring import (
            DataDriftDetector,
            DataQualityMonitor,
            PredictionDriftDetector,
        )

        incoming_schema = build_telco_churn_schema(
            require_target=False,
            allow_missing_total_charges=self.config.data.allow_missing_total_charges,
        )
        self.data_drift_detector = DataDriftDetector(
            reference_data=reference_df,
            schema=incoming_schema,
            ignore_columns=(self.config.data.target_column,),
            p_value_threshold=self.config.monitoring.data_drift_threshold,
            practical_threshold=self.config.monitoring.min_effect_size,
            min_sample_size=self.config.monitoring.min_sample_size,
        )
        self.prediction_drift_detector = PredictionDriftDetector(
            p_value_threshold=self.config.monitoring.prediction_drift_threshold,
            practical_threshold=self.config.monitoring.min_effect_size,
            min_sample_size=self.config.monitoring.min_sample_size,
        )
        self.prediction_drift_detector.fit_from_adapter(
            self.adapter, reference_df, feature_preparer=_prepare_model_features
        )
        self.data_quality_monitor = DataQualityMonitor(
            schema=incoming_schema,
            missing_rate_threshold=self.config.monitoring.missing_rate_threshold,
            invalid_rate_threshold=self.config.monitoring.invalid_rate_threshold,
            min_sample_size=self.config.monitoring.min_sample_size,
        )

        baseline_metrics = _load_baseline_classification_metrics(self.config.paths.experiments_dir)
        self.evaluator = DelayedLabelPerformanceEvaluator(
            min_sample_size=self.config.alerting.min_labeled_samples_for_performance
        )
        self.performance_monitor = PerformanceMonitor(
            evaluator=self.evaluator,
            baseline_metrics=baseline_metrics,
            performance_drop_threshold=self.config.monitoring.performance_drop_threshold,
            min_sample_size=self.config.alerting.min_labeled_samples_for_performance,
            min_label_coverage=self.config.alerting.min_label_coverage_for_performance,
        )

        self.escalation_engine = AlertEscalationEngine(
            config=self.config.alerting,
            history_store=self.alert_history_store,
            pipeline_id=self.pipeline_id,
            model_id=self.model_id,
        )

        if self.dynamic_stream:
            held_out_df = full_df.loc[split.X_test.index].copy()
            X_hold_feat = _prepare_model_features(held_out_df)
            hold_preds = self.adapter.predict(X_hold_feat)
            _, y_hold_enc = prepare_telco_features_and_target(
                df=held_out_df,
                target_column=self.config.data.target_column,
                id_column=self.config.data.id_column,
            )
            correct_mask = np.asarray(hold_preds, dtype=int) == np.asarray(y_hold_enc, dtype=int)
            self._dynamic_generator = DynamicLiveBatchGenerator(
                source_pool=held_out_df,
                target_column=self.config.data.target_column,
                id_column=self.config.data.id_column,
                baseline_correct_mask=correct_mask,
                seed=self._seed,
            )

    def _matched_records_for_eval(self) -> list[Any]:
        """Fetch recent sliding-window matched labels for dynamic streams or full store for small finite tests."""
        eval_limit = (
            self.window_size
            if self.dynamic_stream
            else max(self.window_size, int(self.config.monitoring.window_size))
        )
        return self.label_store.get_matched_records(
            limit=eval_limit,
            newest_first=True,
        )

    def _schedule_delayed_labels(
        self,
        labels: Sequence[GroundTruthRecord],
        pred_ts_by_event: Mapping[str, datetime],
        current_step: int,
    ) -> None:
        """Schedule ground-truth labels cleanly with realistic partial arrival and delay."""
        if not labels or self.label_arrival_ratio <= 0.0:
            return

        selected = [
            lbl for lbl in labels if self._rng.random() <= self.label_arrival_ratio
        ]
        for lbl in selected:
            jitter = self._rng.randint(0, 1) if self.out_of_order_labels else 0
            due_step = current_step + self.label_delay_batches + jitter
            pred_dt = pred_ts_by_event.get(lbl.event_id, datetime.now(timezone.utc))
            now_dt = datetime.now(timezone.utc)
            # Guarantee non-negative arrival delay relative to prediction timestamp
            delay_offset = max(0.05, (due_step - current_step) * max(0.25, self.interval_seconds))
            arrival_dt = max(now_dt, pred_dt + timedelta(seconds=delay_offset))
            self._pending_scheduled_labels.append(
                (
                    due_step,
                    {
                        "event_id": lbl.event_id,
                        "ground_truth_label": lbl.ground_truth_label,
                        "arrival_timestamp": arrival_dt.isoformat(),
                        "source": "live_delayed_label_feed",
                    },
                )
            )

    def _flush_due_labels(self, current_step: int) -> LabelBatchIngestionSummary:
        """Deliver scheduled labels whose release step has arrived (optionally out-of-order)."""
        from ..labels import LabelBatchIngestionSummary

        due: list[dict[str, Any]] = []
        remaining: list[tuple[int, dict[str, Any]]] = []
        for due_step, payload in self._pending_scheduled_labels:
            if due_step <= current_step:
                due.append(payload)
            else:
                remaining.append((due_step, payload))
        self._pending_scheduled_labels = remaining

        if not due:
            return LabelBatchIngestionSummary(0, 0, 0, 0, 0, [])

        if self.out_of_order_labels and len(due) > 1:
            self._rng.shuffle(due)

        ingest_res = self.label_store.submit_labels_batch(due, source="live_delayed_label_feed")
        self._append_arrived_labels_jsonl(due)
        return ingest_res

    def _append_arrived_labels_jsonl(self, arrived_items: Sequence[Mapping[str, Any]]) -> None:
        if not arrived_items:
            return
        self.labels_file.parent.mkdir(parents=True, exist_ok=True)
        with self.labels_file.open("a", encoding="utf-8") as handle:
            for item in arrived_items:
                payload = {
                    "event_id": item.get("event_id"),
                    "arrival_timestamp": item.get("arrival_timestamp"),
                    "target_column": self.config.data.target_column,
                    "ground_truth_label": item.get("ground_truth_label"),
                    "source": item.get("source", "live_delayed_label_feed"),
                }
                handle.write(json.dumps(payload, allow_nan=False) + "\n")

    def submit_external_labels(
        self,
        submissions: Sequence[Mapping[str, Any]],
        evaluate_after: bool = True,
    ) -> tuple[LabelBatchIngestionSummary, Optional[dict[str, Any]]]:
        """Accept out-of-band delayed/out-of-order ground-truth labels and optionally re-evaluate."""
        ingest_summary = self.label_store.submit_labels_batch(
            submissions, source="live_external_labels"
        )
        self._append_arrived_labels_jsonl(submissions)
        if not evaluate_after:
            return ingest_summary, None

        self._window_counter += 1
        window_id = f"live_win_{self._window_counter:04d}"
        avail = self.label_store.get_availability_report(
            coverage_threshold=self.config.alerting.min_label_coverage_for_performance
        )
        matched = self._matched_records_for_eval()
        eval_metrics = self.evaluator.evaluate_records(
            matched_records=matched, pending_count=avail.pending_labels
        )
        perf_rep = self.performance_monitor.detect(
            matched_records=matched, availability_report=avail, batch_id=window_id
        )
        alert = self.escalation_engine.evaluate_window(
            batch_id=window_id,
            availability_report=avail,
            performance_report=perf_rep,
            performance_metrics=eval_metrics,
        )
        state_record = self._persist_window_state(
            window_id=window_id,
            window_events_count=0,
            failed_in_window=0,
            dd_report=None,
            pd_report=None,
            dq_report=None,
            availability_report=avail,
            eval_metrics=eval_metrics,
            performance_report=perf_rep,
            alert=alert,
            trigger_reason="external_label_arrival",
        )
        return ingest_summary, state_record

    def _evaluate_and_persist_window(
        self,
        window_events: Sequence[ProcessedStreamEvent],
        failed_in_window: int,
        trigger_reason: str,
    ) -> dict[str, Any]:
        self._window_counter += 1
        window_id = f"live_win_{self._window_counter:04d}"

        window_df = pd.DataFrame([evt.customer_features for evt in window_events])
        preds_arr = np.asarray([evt.prediction for evt in window_events])
        probs_list = [evt.prediction_probability for evt in window_events]
        probs_arr = (
            np.asarray(probs_list, dtype=float)
            if all(p is not None for p in probs_list)
            else None
        )

        dd_report = self.data_drift_detector.detect(window_df, batch_id=window_id)
        pd_report = self.prediction_drift_detector.detect(
            incoming_predictions=preds_arr,
            incoming_probabilities=probs_arr,
            batch_id=window_id,
        )
        dq_report = self.data_quality_monitor.detect(window_df, batch_id=window_id)

        avail = self.label_store.get_availability_report(
            coverage_threshold=self.config.alerting.min_label_coverage_for_performance
        )
        matched = self._matched_records_for_eval()
        eval_metrics = self.evaluator.evaluate_records(
            matched_records=matched, pending_count=avail.pending_labels
        )
        perf_report = self.performance_monitor.detect(
            matched_records=matched, availability_report=avail, batch_id=window_id
        )

        alert = self.escalation_engine.evaluate_window(
            batch_id=window_id,
            data_drift_report=dd_report,
            prediction_drift_report=pd_report,
            data_quality_report=dq_report,
            availability_report=avail,
            performance_report=perf_report,
            performance_metrics=eval_metrics,
        )

        return self._persist_window_state(
            window_id=window_id,
            window_events_count=len(window_events),
            failed_in_window=failed_in_window,
            dd_report=dd_report,
            pd_report=pd_report,
            dq_report=dq_report,
            availability_report=avail,
            eval_metrics=eval_metrics,
            performance_report=perf_report,
            alert=alert,
            trigger_reason=trigger_reason,
        )

    def _persist_window_state(
        self,
        window_id: str,
        window_events_count: int,
        failed_in_window: int,
        dd_report: Optional[DetectorReport],
        pd_report: Optional[DetectorReport],
        dq_report: Optional[DetectorReport],
        availability_report: LabelAvailabilityReport,
        eval_metrics: PerformanceMetricsResult,
        performance_report: DetectorReport,
        alert: Alert,
        trigger_reason: str,
    ) -> dict[str, Any]:
        if self.dynamic_stream:
            regime_txt = f" ({self._current_regime_name})" if self._current_regime_name else ""
            replay_notice = (
                f"Live randomized Telco customer stream with varying market & concept-drift regimes{regime_txt} "
                f"(sliding-window N={self.window_size})."
            )
        elif self.replay_held_out_only:
            replay_notice = "Live replay of held-out Telco test records (not genuinely new production customers)."
        else:
            replay_notice = "Live incoming customer records."
        record: dict[str, Any] = {
            "window_id": window_id,
            "timestamp": utc_now_iso(),
            "source": "live_monitoring_pipeline",
            "pipeline_id": self.pipeline_id,
            "model_id": self.model_id,
            "mode": self.mode,
            "trigger_reason": trigger_reason,
            "stream_regime": self._current_regime_name if self.dynamic_stream else None,
            "is_replayed_test_data": self.replay_held_out_only,
            "replay_notice": replay_notice,
            "window_events_count": window_events_count,
            "failed_in_window": failed_in_window,
            "total_predictions_persisted": _count_existing_jsonl_lines(self.predictions_file),
            "total_failed_persisted": _count_existing_jsonl_lines(self.failed_events_file),
            "data_drift": dd_report.to_dict() if dd_report is not None else None,
            "prediction_drift": pd_report.to_dict() if pd_report is not None else None,
            "data_quality": dq_report.to_dict() if dq_report is not None else None,
            "availability_report": availability_report.to_dict(),
            "evaluation_metrics": eval_metrics.to_dict(),
            "performance_monitor": performance_report.to_dict(),
            "alert": alert.to_dict(),
        }
        self.monitoring_state_file.parent.mkdir(parents=True, exist_ok=True)
        with self.monitoring_state_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, allow_nan=False) + "\n")
        if self.mode == "continuous":
            for path in (
                self.monitoring_state_file,
                self.predictions_file,
                self.labels_file,
                self.failed_events_file,
            ):
                _enforce_jsonl_retention(path)
        return record

    def _handle_pending_reset(self) -> bool:
        """Cleanly reset open SQLite stores & live JSONL files when UI requests reset."""
        if not self._reset_sentinel.exists():
            return False
        logger.info("Detected reset sentinel '%s'; resetting live storage cleanly.", self._reset_sentinel)
        try:
            self.label_store.close()
        except Exception:
            pass
        try:
            self.alert_history_store.close()
        except Exception:
            pass

        for target in (
            self.predictions_file,
            self.labels_file,
            self.failed_events_file,
            self.monitoring_state_file,
            self.labels_db_path,
            self.alerts_db_path,
            self._reset_sentinel,
        ):
            try:
                _unlink_live_artifact(target)
            except OSError as exc:
                logger.warning("Could not delete '%s' during reset: %s", target, exc)

        from ..alerts import AlertEscalationEngine, AlertHistoryStore
        from ..labels import SQLiteLabelStore

        self.label_store = SQLiteLabelStore(db_path=self.labels_db_path)
        self.alert_history_store = AlertHistoryStore(
            db_path=self.alerts_db_path,
            pipeline_id=self.pipeline_id,
            model_id=self.model_id,
        )
        self.escalation_engine = AlertEscalationEngine(
            config=self.config.alerting,
            history_store=self.alert_history_store,
            pipeline_id=self.pipeline_id,
            model_id=self.model_id,
        )
        self._pending_scheduled_labels.clear()
        self._window_counter = 0
        return True

    def _iter_dynamic_batches(self) -> Iterator[list[Any]]:
        """Generate varied randomized customer batches window-by-window for live continuous or dynamic runs."""
        assert self._dynamic_generator is not None
        emitted_total = 0
        window_df: Optional[pd.DataFrame] = None
        row_cursor = 0
        while not self._stop_event.is_set():
            if self.max_records is not None and emitted_total >= self.max_records:
                break
            if window_df is None or row_cursor >= len(window_df):
                synth_size = self.window_size
                if self.max_records is not None:
                    synth_size = min(synth_size, self.max_records - emitted_total)
                window_df, regime = self._dynamic_generator.generate_batch(
                    batch_size=max(1, synth_size),
                    window_index=self._window_counter,
                )
                self._current_regime_name = regime.name
                row_cursor = 0

            take = min(self.batch_size, len(window_df) - row_cursor)
            if self.max_records is not None:
                take = min(take, self.max_records - emitted_total)
            if take <= 0:
                break

            chunk_df = window_df.iloc[row_cursor : row_cursor + take]
            row_cursor += take
            emitted_total += len(chunk_df)
            helper = StreamingProducer(
                dataset=chunk_df,
                config=StreamConfig(
                    delivery_mode="batch",
                    batch_size=len(chunk_df),
                    arrival_interval_seconds=0.0,
                    max_records=len(chunk_df),
                    loop=False,
                    target_column=self.config.data.target_column,
                    id_column=self.config.data.id_column,
                ),
                target_column=self.config.data.target_column,
            )
            for batch in helper.emit_events():
                yield batch

            if self._stop_event.is_set():
                break
            if (self.max_records is None or emitted_total < self.max_records) and self.interval_seconds > 0.0:
                if self._stop_event.wait(timeout=self.interval_seconds):
                    break

    def run(self, flush_remaining_labels_on_end: bool = False) -> LiveRunSummary:
        """Execute live streaming + SQLite label matching + window monitoring cleanly."""
        self._stop_event.clear()
        if not self.dynamic_stream:
            self._producer = StreamingProducer(
                dataset=self._source_dataset,
                config=self.stream_config,
                target_column=self.config.data.target_column,
            )
        else:
            self._producer = None
        self._consumer = StreamingConsumer(
            model_adapter=self.adapter,
            config=self.stream_config,
            schema=build_telco_churn_schema(
                require_target=False,
                allow_missing_total_charges=self.config.data.allow_missing_total_charges,
            ),
        )

        total_received = 0
        total_processed = 0
        total_failed = 0
        window_ids: list[str] = []
        latest_state: Optional[dict[str, Any]] = None

        window_buffer: list[ProcessedStreamEvent] = []
        failed_buffer = 0
        step_idx = 0

        logger.info(
            "Starting LiveMonitoringRunner (mode=%s, dynamic=%s, batch_size=%d, window_size=%d, interval=%.2fs, max_records=%s, delay_batches=%d, label_ratio=%.2f).",
            self.mode,
            self.dynamic_stream,
            self.batch_size,
            self.window_size,
            self.interval_seconds,
            self.max_records,
            self.label_delay_batches,
            self.label_arrival_ratio,
        )

        batch_iter = (
            self._iter_dynamic_batches()
            if self.dynamic_stream
            else self._producer.emit_events()  # type: ignore[union-attr]
        )
        for raw_batch in batch_iter:
            if self._stop_event.is_set():
                self._producer.stop()
                break
            if self._handle_pending_reset():
                total_received = 0
                total_processed = 0
                total_failed = 0
                window_ids = []
                latest_state = None
                window_buffer = []
                failed_buffer = 0
                step_idx = 0

            step_idx += 1
            total_received += len(raw_batch)
            # Persist predictions and failed events immediately; delayed labels persist only on arrival
            batch_res = self._consumer.process_batch(raw_batch, persist=False)
            if batch_res.processed or batch_res.failed:
                self._consumer._persist_batch(
                    BatchProcessingResult(
                        processed=batch_res.processed,
                        failed=batch_res.failed,
                        labels=[],
                    )
                )
            total_processed += len(batch_res.processed)
            total_failed += len(batch_res.failed)
            failed_buffer += len(batch_res.failed)

            if batch_res.processed:
                from ..labels import StoredPredictionRecord, parse_iso_timestamp

                stored_recs = [
                    StoredPredictionRecord.from_processed_event(
                        evt, id_column=self.config.data.id_column
                    )
                    for evt in batch_res.processed
                ]
                self.label_store.register_predictions_batch(
                    stored_recs, id_column=self.config.data.id_column
                )
                pred_ts_map = {
                    evt.event_id: parse_iso_timestamp(evt.processing_timestamp)
                    for evt in batch_res.processed
                }
                self._schedule_delayed_labels(
                    labels=batch_res.labels,
                    pred_ts_by_event=pred_ts_map,
                    current_step=step_idx,
                )
                window_buffer.extend(batch_res.processed)

            # Flush any labels due at or before this step
            self._flush_due_labels(step_idx)

            if len(window_buffer) >= self.window_size:
                latest_state = self._evaluate_and_persist_window(
                    window_events=window_buffer,
                    failed_in_window=failed_buffer,
                    trigger_reason="completed_window",
                )
                window_ids.append(latest_state["window_id"])
                window_buffer = []
                failed_buffer = 0

        if flush_remaining_labels_on_end and self._pending_scheduled_labels:
            self._flush_due_labels(current_step=step_idx + self.label_delay_batches + 10)

        if window_buffer:
            latest_state = self._evaluate_and_persist_window(
                window_events=window_buffer,
                failed_in_window=failed_buffer,
                trigger_reason="final_flush" if not self._stop_event.is_set() else "graceful_shutdown_flush",
            )
            window_ids.append(latest_state["window_id"])

        avail = self.label_store.get_availability_report(
            coverage_threshold=self.config.alerting.min_label_coverage_for_performance
        )
        matched = self._matched_records_for_eval()
        eval_final = self.evaluator.evaluate_records(
            matched_records=matched, pending_count=avail.pending_labels
        )
        latest_alert = self.alert_history_store.get_latest_alert(
            pipeline_id=self.pipeline_id, model_id=self.model_id
        )

        return LiveRunSummary(
            mode=self.mode,
            pipeline_id=self.pipeline_id,
            model_id=self.model_id,
            is_replayed_test_data=self.replay_held_out_only,
            windows_evaluated=len(window_ids),
            total_events_received=total_received,
            total_predictions_persisted=total_processed,
            total_failed_events=total_failed,
            labels_matched=avail.labels_received,
            pending_labels=avail.pending_labels,
            label_coverage_pct=avail.label_coverage_pct,
            latest_accuracy=eval_final.accuracy if eval_final.sufficient_samples and avail.coverage_sufficient else None,
            latest_f1_score=eval_final.f1_score if eval_final.sufficient_samples and avail.coverage_sufficient else None,
            latest_alert_status=(latest_alert or {}).get("status"),
            stopped_early=(
                self._stop_event.is_set() or (self._producer.stopped_early if self._producer else False)
            ),
            live_state_file=str(self.monitoring_state_file),
            labels_db_path=str(self.labels_db_path),
            alerts_db_path=str(self.alerts_db_path),
            window_ids=window_ids,
        )
