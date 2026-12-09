"""Configurable streaming data producer for DriftGuard."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
import threading
from typing import Any, Optional

import pandas as pd

from ..core.exceptions import StreamingError
from ..core.logger import get_logger
from ..data.telco_loader import TelcoChurnDataLoader
from ..training.preprocessing import prepare_telco_features_and_target
from ..training.splitter import stratified_train_val_test_split
from .event_schema import StreamEvent, generate_event_id, utc_now_iso
from .stream_config import StreamConfig

logger = get_logger("streaming.producer")


class StreamingProducer:
    """Emits customer records continuously in record-by-record or batch mode.

    When initialized from a dataset file with ``replay_held_out_only=True``,
    only the stratified held-out test split is replayed, preserving original
    feature values and ground-truth labels without modification.
    """

    def __init__(
        self,
        dataset: Optional[pd.DataFrame] = None,
        config: Optional[StreamConfig] = None,
        target_column: Optional[str] = None,
    ) -> None:
        self.config = config or StreamConfig()
        self.target_column = target_column or self.config.target_column
        self._stop_event = threading.Event()
        self._emitted_count = 0
        self._batches_emitted = 0
        self._stopped_early = False

        if dataset is not None:
            if not isinstance(dataset, pd.DataFrame) or dataset.empty:
                raise StreamingError(
                    "StreamingProducer requires a non-empty pandas DataFrame when dataset is provided."
                )
            self._source_df = dataset.copy()
        else:
            self._source_df = self._load_source_dataframe(self.config)

    @property
    def record_count(self) -> int:
        """Number of records available in the replay buffer."""
        return int(len(self._source_df))

    @property
    def emitted_count(self) -> int:
        """Total number of StreamEvent instances emitted so far."""
        return self._emitted_count

    @property
    def batches_emitted(self) -> int:
        """Total number of emitted event batches (or single-record chunks)."""
        return self._batches_emitted

    @property
    def is_stopped(self) -> bool:
        """Return True if graceful stop has been requested."""
        return self._stop_event.is_set()

    @property
    def stopped_early(self) -> bool:
        """Return True if emission stopped via stop() before exhausting the configured run."""
        return self._stopped_early

    def stop(self) -> None:
        """Signal the producer to stop cleanly after the current step."""
        self._stop_event.set()
        logger.info("Stop signal received by StreamingProducer.")

    def reset(self) -> None:
        """Clear stop state and counters so the producer can be streamed again."""
        self._stop_event.clear()
        self._emitted_count = 0
        self._batches_emitted = 0
        self._stopped_early = False

    def emit_events(self) -> Iterator[list[StreamEvent]]:
        """Yield lists of StreamEvent instances according to configured delivery mode."""
        self._emitted_count = 0
        self._batches_emitted = 0
        self._stopped_early = False

        total_rows = len(self._source_df)
        if total_rows == 0:
            return

        step_size = self.config.effective_batch_size
        interval = self.config.arrival_interval_seconds
        max_records = self.config.max_records

        logger.info(
            "Starting StreamingProducer (mode=%s, batch_size=%d, interval=%.4fs, "
            "available_records=%d, max_records=%s, loop=%s).",
            self.config.delivery_mode,
            step_size,
            interval,
            total_rows,
            max_records if max_records is not None else "all",
            self.config.loop,
        )

        cursor = 0
        while not self._stop_event.is_set():
            if max_records is not None and self._emitted_count >= max_records:
                break

            if cursor >= total_rows:
                if not self.config.loop:
                    break
                cursor = 0

            remaining_in_budget = (
                max_records - self._emitted_count
                if max_records is not None
                else step_size
            )
            take = min(step_size, total_rows - cursor, remaining_in_budget)
            if take <= 0:
                break

            chunk_df = self._source_df.iloc[cursor : cursor + take]
            batch_events = [
                self._row_to_event(row_dict=row, source_index=int(idx) if isinstance(idx, (int,)) else pos)
                for pos, (idx, row) in enumerate(
                    zip(chunk_df.index, chunk_df.to_dict(orient="records"))
                )
            ]

            cursor += take
            self._emitted_count += len(batch_events)
            self._batches_emitted += 1
            yield batch_events

            if self._stop_event.is_set():
                self._stopped_early = True
                break

            has_more_budget = max_records is None or self._emitted_count < max_records
            has_more_rows = cursor < total_rows or self.config.loop
            if interval > 0.0 and has_more_budget and has_more_rows:
                interrupted = self._stop_event.wait(timeout=interval)
                if interrupted:
                    self._stopped_early = True
                    break

        if self._stop_event.is_set() and (
            max_records is None or self._emitted_count < max_records
        ):
            self._stopped_early = True

        logger.info(
            "StreamingProducer finished: emitted=%d records across %d batches (stopped_early=%s).",
            self._emitted_count,
            self._batches_emitted,
            self._stopped_early,
        )

    def iter_records(self) -> Iterator[StreamEvent]:
        """Yield individual StreamEvent records one by one."""
        for batch in self.emit_events():
            for event in batch:
                yield event

    def _row_to_event(self, row_dict: dict[str, Any], source_index: int) -> StreamEvent:
        """Convert one dataset row dict into a StreamEvent without altering features or labels."""
        ground_truth = row_dict.get(self.target_column) if self.target_column in row_dict else None
        features = {
            key: value
            for key, value in row_dict.items()
            if key != self.target_column
        }
        return StreamEvent(
            event_id=generate_event_id(),
            event_timestamp=utc_now_iso(),
            features=features,
            ground_truth_label=ground_truth,
            source_index=source_index,
        )

    @staticmethod
    def _load_source_dataframe(config: StreamConfig) -> pd.DataFrame:
        """Load dataset via TelcoChurnDataLoader and optionally slice held-out test records."""
        loader = TelcoChurnDataLoader(
            file_path=Path(config.dataset_path),
            strict_schema=config.strict_schema,
            require_target=config.replay_held_out_only,
            allow_missing_total_charges=config.allow_missing_total_charges,
        )
        df, _ = loader.load_and_validate()

        if not config.replay_held_out_only:
            return df

        X, y = prepare_telco_features_and_target(
            df=df,
            target_column=config.target_column,
            id_column=config.id_column,
        )
        split = stratified_train_val_test_split(
            X=X,
            y=y,
            train_size=config.train_ratio,
            val_size=config.val_ratio,
            test_size=config.test_ratio,
            random_state=config.random_state,
        )
        held_out = df.loc[split.X_test.index].copy()
        logger.info(
            "Prepared %d untouched held-out test records from %s for streaming replay.",
            len(held_out),
            config.dataset_path,
        )
        return held_out
