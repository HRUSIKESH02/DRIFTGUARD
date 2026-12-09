"""Model-independent streaming consumer for DriftGuard."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import csv
import json
from pathlib import Path
import threading
import time
from typing import Any, Optional, Union

import numpy as np
import pandas as pd

from ..adapters import BaseModelAdapter, create_adapter
from ..core.config import DriftGuardConfig
from ..core.exceptions import (
    DriftGuardError,
    ModelAdapterError,
    SchemaValidationError,
)
from ..core.logger import get_logger
from ..core.results import DatasetSchema
from ..data.schema import SchemaValidator
from ..data.telco_loader import build_telco_churn_schema
from ..training.preprocessing import clean_telco_dataframe
from .event_schema import (
    BatchProcessingResult,
    FailedStreamEvent,
    GroundTruthRecord,
    ProcessedStreamEvent,
    StreamEvent,
    StreamRunSummary,
    sanitize_feature_dict,
    sanitize_scalar,
    utc_now_iso,
)
from .producer import StreamingProducer
from .stream_config import StreamConfig

logger = get_logger("streaming.consumer")

_PREDICTION_CSV_FIELDS = (
    "event_id",
    "event_timestamp",
    "processing_timestamp",
    "model_name",
    "adapter_type",
    "prediction",
    "prediction_probability",
    "class_probabilities",
    "customer_features",
)

_LABEL_CSV_FIELDS = (
    "event_id",
    "event_timestamp",
    "customer_id",
    "target_column",
    "ground_truth_label",
)

_FAILED_CSV_FIELDS = (
    "event_id",
    "event_timestamp",
    "processing_timestamp",
    "error_type",
    "error_message",
    "raw_features",
)


class StreamingConsumer:
    """Consumes incoming stream events, validates schemas, and scores via a BaseModelAdapter."""

    def __init__(
        self,
        model_adapter: BaseModelAdapter,
        config: Optional[StreamConfig] = None,
        schema: Optional[DatasetSchema] = None,
        preprocessor: Optional[Callable[[pd.DataFrame], pd.DataFrame]] = None,
    ) -> None:
        if not isinstance(model_adapter, BaseModelAdapter):
            raise TypeError(
                "StreamingConsumer requires a BaseModelAdapter instance, "
                f"got {type(model_adapter).__name__}."
            )
        if not model_adapter.is_loaded:
            raise ModelAdapterError(
                f"Model adapter '{model_adapter.model_name}' must be loaded before streaming."
            )

        self.model_adapter = model_adapter
        self.config = config or StreamConfig()
        self.schema = schema or build_telco_churn_schema(
            require_target=False,
            allow_missing_total_charges=self.config.allow_missing_total_charges,
        )
        self._validator = SchemaValidator(schema=self.schema, strict=True)
        self._preprocessor = preprocessor if preprocessor is not None else clean_telco_dataframe
        self._stop_event = threading.Event()
        self._positive_class_index = self._resolve_positive_class_index()

    @classmethod
    def from_config(
        cls,
        config: DriftGuardConfig,
        stream_config: Optional[StreamConfig] = None,
        **stream_overrides: Any,
    ) -> "StreamingConsumer":
        """Instantiate StreamingConsumer from project config by loading the saved model."""
        effective_stream_cfg = stream_config or StreamConfig.from_driftguard_config(
            config, **stream_overrides
        )
        adapter = create_adapter(
            adapter_type=effective_stream_cfg.adapter_type,
            model_name=effective_stream_cfg.model_name,
        )
        adapter.load_model(effective_stream_cfg.model_path)
        return cls(model_adapter=adapter, config=effective_stream_cfg)

    def stop(self) -> None:
        """Request graceful termination of an active consume_stream() loop."""
        self._stop_event.set()
        logger.info("Stop signal received by StreamingConsumer.")

    def validate_event(
        self,
        raw_event: Union[StreamEvent, dict[str, Any]],
    ) -> tuple[Optional[StreamEvent], Optional[FailedStreamEvent]]:
        """Validate a raw incoming event and return either a StreamEvent or FailedStreamEvent."""
        processing_ts = utc_now_iso()
        if isinstance(raw_event, StreamEvent):
            event = raw_event
        elif isinstance(raw_event, dict):
            try:
                event = StreamEvent.from_dict(raw_event)
            except (ValueError, TypeError) as exc:
                return None, FailedStreamEvent(
                    event_id=str(raw_event.get("event_id") or "unknown"),
                    event_timestamp=str(raw_event.get("event_timestamp") or processing_ts),
                    processing_timestamp=processing_ts,
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                    raw_features=(
                        raw_event.get("features")
                        if isinstance(raw_event.get("features"), dict)
                        else {}
                    ),
                )
        else:
            return None, FailedStreamEvent(
                event_id="unknown",
                event_timestamp=processing_ts,
                processing_timestamp=processing_ts,
                error_type=type(raw_event).__name__,
                error_message=(
                    f"Unsupported stream event type '{type(raw_event).__name__}'. "
                    "Expected StreamEvent or dict."
                ),
                raw_features={},
            )

        target_col = self.config.target_column
        cleaned_features = dict(event.features)
        ground_truth = event.ground_truth_label
        if target_col in cleaned_features:
            if ground_truth is None:
                ground_truth = sanitize_scalar(cleaned_features.pop(target_col))
            else:
                cleaned_features.pop(target_col)
            event = StreamEvent(
                event_id=event.event_id,
                event_timestamp=event.event_timestamp,
                features=cleaned_features,
                ground_truth_label=ground_truth,
                source_index=event.source_index,
            )

        try:
            row_df = pd.DataFrame([event.features])
            self._validator.validate(row_df)
        except (SchemaValidationError, DriftGuardError, ValueError, TypeError) as exc:
            logger.warning(
                "Invalid stream event '%s' skipped: %s",
                event.event_id,
                exc,
            )
            return None, FailedStreamEvent(
                event_id=event.event_id,
                event_timestamp=event.event_timestamp,
                processing_timestamp=processing_ts,
                error_type=type(exc).__name__,
                error_message=str(exc),
                raw_features=event.features,
            )

        return event, None

    def process_event(
        self,
        raw_event: Union[StreamEvent, dict[str, Any]],
        persist: bool = False,
    ) -> BatchProcessingResult:
        """Validate and score a single streaming event without crashing on bad input."""
        return self.process_batch([raw_event], persist=persist)

    def process_batch(
        self,
        events: Sequence[Union[StreamEvent, dict[str, Any]]],
        persist: bool = False,
    ) -> BatchProcessingResult:
        """Validate and score a batch of stream events, isolating invalid records."""
        result = BatchProcessingResult()
        if not events:
            return result

        valid_events: list[StreamEvent] = []
        for raw_item in events:
            valid_event, failed_event = self.validate_event(raw_item)
            if failed_event is not None:
                result.failed.append(failed_event)
            elif valid_event is not None:
                valid_events.append(valid_event)

        if valid_events:
            processed, runtime_failed, labels = self._score_valid_events(valid_events)
            result.processed.extend(processed)
            result.failed.extend(runtime_failed)
            result.labels.extend(labels)

        if persist:
            self._persist_batch(result)

        return result

    def consume_stream(
        self,
        producer: StreamingProducer,
        max_batches: Optional[int] = None,
        persist: bool = True,
    ) -> StreamRunSummary:
        """Continuously consume batches from producer, predict, and store structured output."""
        self._stop_event.clear()
        if persist and self.config.overwrite_output:
            self._prepare_output_files()

        records_received = 0
        records_processed = 0
        records_failed = 0
        batches_processed = 0
        prediction_counts: dict[str, int] = {}
        probability_sum = 0.0
        probability_count = 0

        start_time = time.perf_counter()

        for batch in producer.emit_events():
            if self._stop_event.is_set():
                producer.stop()
                break

            records_received += len(batch)
            batch_result = self.process_batch(batch, persist=persist)
            batches_processed += 1
            records_processed += len(batch_result.processed)
            records_failed += len(batch_result.failed)

            for processed_event in batch_result.processed:
                pred_key = str(processed_event.prediction)
                prediction_counts[pred_key] = prediction_counts.get(pred_key, 0) + 1
                if processed_event.prediction_probability is not None:
                    probability_sum += processed_event.prediction_probability
                    probability_count += 1

            if max_batches is not None and batches_processed >= max_batches:
                producer.stop()
                break

        duration_seconds = round(time.perf_counter() - start_time, 6)
        mean_probability = (
            float(probability_sum / probability_count) if probability_count > 0 else None
        )

        preds_path = (
            str(self.config.predictions_output_file)
            if persist and records_processed > 0
            else None
        )
        labels_path = (
            str(self.config.labels_output_file)
            if persist and self.config.labels_output_file.exists()
            else None
        )
        failed_path = (
            str(self.config.failed_events_file)
            if persist and self.config.failed_events_file.exists()
            else None
        )

        summary = StreamRunSummary(
            records_received=records_received,
            records_processed=records_processed,
            records_failed=records_failed,
            batches_processed=batches_processed,
            duration_seconds=duration_seconds,
            prediction_counts=prediction_counts,
            mean_prediction_probability=mean_probability,
            predictions_output_path=preds_path,
            labels_output_path=labels_path,
            failed_events_output_path=failed_path,
            stopped_early=(
                producer.stopped_early
                or producer.is_stopped
                or self._stop_event.is_set()
            ),
        )
        logger.info(
            "StreamingConsumer finished: received=%d, processed=%d, failed=%d, duration=%.4fs.",
            summary.records_received,
            summary.records_processed,
            summary.records_failed,
            summary.duration_seconds,
        )
        return summary

    def _score_valid_events(
        self,
        events: Sequence[StreamEvent],
    ) -> tuple[list[ProcessedStreamEvent], list[FailedStreamEvent], list[GroundTruthRecord]]:
        """Run adapter prediction over validated events with per-record fallback isolation."""
        try:
            return self._score_chunk(events)
        except Exception as batch_exc:  # noqa: BLE001
            if len(events) == 1:
                event = events[0]
                return (
                    [],
                    [
                        FailedStreamEvent(
                            event_id=event.event_id,
                            event_timestamp=event.event_timestamp,
                            processing_timestamp=utc_now_iso(),
                            error_type=type(batch_exc).__name__,
                            error_message=str(batch_exc),
                            raw_features=event.features,
                        )
                    ],
                    [],
                )

            logger.warning(
                "Batch scoring failed (%s); falling back to single-record isolation.",
                batch_exc,
            )
            processed_all: list[ProcessedStreamEvent] = []
            failed_all: list[FailedStreamEvent] = []
            labels_all: list[GroundTruthRecord] = []
            for single in events:
                try:
                    p, f, lbl = self._score_chunk([single])
                    processed_all.extend(p)
                    failed_all.extend(f)
                    labels_all.extend(lbl)
                except Exception as single_exc:  # noqa: BLE001
                    failed_all.append(
                        FailedStreamEvent(
                            event_id=single.event_id,
                            event_timestamp=single.event_timestamp,
                            processing_timestamp=utc_now_iso(),
                            error_type=type(single_exc).__name__,
                            error_message=str(single_exc),
                            raw_features=single.features,
                        )
                    )
            return processed_all, failed_all, labels_all

    def _score_chunk(
        self,
        events: Sequence[StreamEvent],
    ) -> tuple[list[ProcessedStreamEvent], list[FailedStreamEvent], list[GroundTruthRecord]]:
        """Prepare model features for validated events and generate predictions."""
        raw_df = pd.DataFrame([event.features for event in events])
        model_input = self._prepare_model_input(raw_df)
        output = self.model_adapter.predict_with_proba(model_input)
        processing_ts = utc_now_iso()

        processed: list[ProcessedStreamEvent] = []
        labels: list[GroundTruthRecord] = []

        predictions_arr = np.asarray(output.predictions)
        probabilities_arr = (
            np.asarray(output.probabilities, dtype=float)
            if output.probabilities is not None
            else None
        )

        id_col = self.config.id_column
        for idx, event in enumerate(events):
            pred_scalar = sanitize_scalar(predictions_arr[idx])
            pred_prob: Optional[float] = None
            class_probs: Optional[list[float]] = None

            if probabilities_arr is not None:
                row_probs = probabilities_arr[idx]
                class_probs = [float(val) for val in np.atleast_1d(row_probs).tolist()]
                pred_prob = self._extract_scalar_probability(class_probs, pred_scalar)

            processed.append(
                ProcessedStreamEvent(
                    event_id=event.event_id,
                    event_timestamp=event.event_timestamp,
                    customer_features=sanitize_feature_dict(event.features),
                    prediction=pred_scalar,
                    prediction_probability=pred_prob,
                    processing_timestamp=processing_ts,
                    model_name=self.model_adapter.model_name,
                    adapter_type=self.model_adapter.adapter_type,
                    class_probabilities=class_probs,
                )
            )

            if event.ground_truth_label is not None:
                customer_id = (
                    sanitize_scalar(event.features.get(id_col))
                    if id_col and id_col in event.features
                    else None
                )
                labels.append(
                    GroundTruthRecord(
                        event_id=event.event_id,
                        event_timestamp=event.event_timestamp,
                        customer_id=str(customer_id) if customer_id is not None else None,
                        target_column=self.config.target_column,
                        ground_truth_label=event.ground_truth_label,
                    )
                )

        return processed, [], labels

    def _prepare_model_input(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply preprocessing cleaning and strip non-model identifier/target columns."""
        prepared = self._preprocessor(df)
        drop_cols = [
            col
            for col in (self.config.target_column, self.config.id_column)
            if col and col in prepared.columns
        ]
        expected_features = self.model_adapter.expected_features
        if expected_features is not None:
            drop_cols = [col for col in drop_cols if col not in expected_features]
        if drop_cols:
            prepared = prepared.drop(columns=drop_cols)
        return prepared

    def _resolve_positive_class_index(self) -> Optional[int]:
        """Determine positive class column index from model metadata when available."""
        metadata = self.model_adapter.get_metadata()
        classes = metadata.get("classes")
        if isinstance(classes, list) and len(classes) >= 2:
            if 1 in classes:
                return classes.index(1)
            if "Yes" in classes:
                return classes.index("Yes")
            if len(classes) == 2:
                return 1
        return None

    def _extract_scalar_probability(
        self,
        class_probs: list[float],
        prediction: Any,
    ) -> Optional[float]:
        """Extract positive-class (or predicted-class) probability scalar."""
        if not class_probs:
            return None
        if len(class_probs) == 1:
            return float(class_probs[0])
        if self._positive_class_index is not None and self._positive_class_index < len(class_probs):
            return float(class_probs[self._positive_class_index])
        if len(class_probs) == 2:
            return float(class_probs[1])
        metadata = self.model_adapter.get_metadata()
        classes = metadata.get("classes")
        if isinstance(classes, list) and prediction in classes:
            idx = classes.index(prediction)
            if idx < len(class_probs):
                return float(class_probs[idx])
        return float(max(class_probs))

    def _prepare_output_files(self) -> None:
        """Reset output targets before starting a fresh streaming run."""
        for target_path in (
            self.config.predictions_output_file,
            self.config.labels_output_file,
            self.config.failed_events_file,
        ):
            path = Path(target_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                path.unlink()

    def _persist_batch(self, batch_result: BatchProcessingResult) -> None:
        """Append processed predictions, separate ground-truth labels, and failed events."""
        fmt = self.config.output_format

        if batch_result.processed:
            if fmt == "jsonl":
                self._append_jsonl(
                    self.config.predictions_output_file,
                    [item.to_dict() for item in batch_result.processed],
                )
            else:
                self._append_csv(
                    self.config.predictions_output_file,
                    _PREDICTION_CSV_FIELDS,
                    [item.to_csv_row() for item in batch_result.processed],
                )

        if batch_result.labels:
            if fmt == "jsonl":
                self._append_jsonl(
                    self.config.labels_output_file,
                    [item.to_dict() for item in batch_result.labels],
                )
            else:
                self._append_csv(
                    self.config.labels_output_file,
                    _LABEL_CSV_FIELDS,
                    [item.to_dict() for item in batch_result.labels],
                )

        if batch_result.failed:
            if fmt == "jsonl":
                self._append_jsonl(
                    self.config.failed_events_file,
                    [item.to_dict() for item in batch_result.failed],
                )
            else:
                self._append_csv(
                    self.config.failed_events_file,
                    _FAILED_CSV_FIELDS,
                    [item.to_csv_row() for item in batch_result.failed],
                )

    @staticmethod
    def _append_jsonl(path: Path, records: Sequence[dict[str, Any]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            for row in records:
                handle.write(json.dumps(row, allow_nan=False) + "\n")

    @staticmethod
    def _append_csv(
        path: Path,
        fieldnames: tuple[str, ...],
        rows: Sequence[dict[str, Any]],
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not path.exists() or path.stat().st_size == 0
        with path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerows(rows)
