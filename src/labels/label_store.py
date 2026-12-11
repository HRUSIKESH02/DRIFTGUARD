"""SQLite-backed persistent store for delayed and partial ground-truth labels."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import json
from pathlib import Path
import sqlite3
from statistics import mean, median
import threading
from typing import Any, Optional, Union

from ..core.exceptions import DriftGuardError
from ..core.logger import get_logger
from ..streaming.event_schema import (
    GroundTruthRecord,
    ProcessedStreamEvent,
    sanitize_scalar,
    utc_now_iso,
)
from .label_schema import (
    LabelAvailabilityReport,
    LabelBatchIngestionSummary,
    LabelIngestOutcome,
    LabelSubmissionResult,
    MatchedLabeledRecord,
    StoredPredictionRecord,
    parse_iso_timestamp,
)

logger = get_logger("labels.store")

_DEFAULT_BINARY_LABEL_MAPPING: dict[Any, Any] = {
    "No": 0,
    "Yes": 1,
    "no": 0,
    "yes": 1,
    0: 0,
    1: 1,
    "0": 0,
    "1": 1,
}


class SQLiteLabelStore:
    """Persistent store linking asynchronous ground-truth labels to predictions via event_id.

    Predictions and matched ground-truth labels reside in separate relational tables.
    Supports out-of-order arrivals, strict duplicate suppression, invalid label
    filtering, unknown event_id tracking, and full state recovery across restarts.
    """

    def __init__(
        self,
        db_path: Union[str, Path] = Path("data/incoming/driftguard_labels.db"),
        label_mapping: Optional[Mapping[Any, Any]] = None,
        allowed_labels: Optional[Sequence[Any]] = None,
        allow_negative_delay: bool = False,
        default_binary_mapping: bool = True,
    ) -> None:
        self._db_target = str(db_path)
        if self._db_target != ":memory:":
            resolved = Path(db_path)
            resolved.parent.mkdir(parents=True, exist_ok=True)
            self._db_target = str(resolved)

        if label_mapping is not None:
            self.label_mapping: Optional[dict[Any, Any]] = dict(label_mapping)
        elif default_binary_mapping and allowed_labels is None:
            self.label_mapping = dict(_DEFAULT_BINARY_LABEL_MAPPING)
        else:
            self.label_mapping = None

        self.allowed_labels = tuple(allowed_labels) if allowed_labels is not None else None
        self.allow_negative_delay = bool(allow_negative_delay)

        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            self._db_target,
            check_same_thread=False,
            timeout=30.0,
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self._init_schema()

    def __enter__(self) -> "SQLiteLabelStore":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying SQLite connection safely."""
        if getattr(self, "_conn", None) is not None:
            self._conn.close()
            self._conn = None  # type: ignore[assignment]

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    event_id TEXT PRIMARY KEY,
                    prediction_timestamp TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    adapter_type TEXT NOT NULL,
                    prediction_json TEXT NOT NULL,
                    prediction_probability REAL,
                    class_probabilities_json TEXT,
                    customer_id TEXT,
                    metadata_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS matched_labels (
                    event_id TEXT PRIMARY KEY,
                    raw_label_json TEXT NOT NULL,
                    encoded_label_json TEXT NOT NULL,
                    label_arrival_timestamp TEXT NOT NULL,
                    delay_seconds REAL NOT NULL,
                    source TEXT NOT NULL,
                    recorded_at TEXT NOT NULL,
                    FOREIGN KEY (event_id) REFERENCES predictions(event_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS label_events_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    raw_label_json TEXT,
                    arrival_timestamp TEXT NOT NULL,
                    recorded_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_predictions_ts
                    ON predictions(prediction_timestamp);
                CREATE INDEX IF NOT EXISTS idx_matched_arrival_ts
                    ON matched_labels(label_arrival_timestamp);
                CREATE INDEX IF NOT EXISTS idx_log_outcome
                    ON label_events_log(outcome);
                """
            )

    def clear(self) -> None:
        """Remove all stored predictions, matched labels, and event logs."""
        with self._conn:
            self._conn.execute("DELETE FROM matched_labels;")
            self._conn.execute("DELETE FROM label_events_log;")
            self._conn.execute("DELETE FROM predictions;")

    def register_prediction(
        self,
        record: Union[StoredPredictionRecord, ProcessedStreamEvent],
        id_column: Optional[str] = "customerID",
        overwrite_existing: bool = False,
    ) -> bool:
        """Persist a prediction record; returns True if inserted, False if duplicate."""
        if isinstance(record, ProcessedStreamEvent):
            stored = StoredPredictionRecord.from_processed_event(
                record, id_column=id_column
            )
        elif isinstance(record, StoredPredictionRecord):
            stored = record
        else:
            raise TypeError(
                f"Expected StoredPredictionRecord or ProcessedStreamEvent, got {type(record).__name__}."
            )

        # Validate prediction timestamp format eagerly.
        pred_dt = parse_iso_timestamp(stored.prediction_timestamp)
        pred_ts_iso = pred_dt.isoformat()
        now_iso = utc_now_iso()

        sql = (
            """
            INSERT OR REPLACE INTO predictions (
                event_id, prediction_timestamp, model_name, adapter_type,
                prediction_json, prediction_probability, class_probabilities_json,
                customer_id, metadata_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """
            if overwrite_existing
            else """
            INSERT OR IGNORE INTO predictions (
                event_id, prediction_timestamp, model_name, adapter_type,
                prediction_json, prediction_probability, class_probabilities_json,
                customer_id, metadata_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """
        )
        params = (
            stored.event_id,
            pred_ts_iso,
            stored.model_name,
            stored.adapter_type,
            json.dumps(sanitize_scalar(stored.prediction)),
            stored.prediction_probability,
            json.dumps(stored.class_probabilities)
            if stored.class_probabilities is not None
            else None,
            stored.customer_id,
            json.dumps(stored.metadata),
            now_iso,
        )
        with self._conn:
            cur = self._conn.execute(sql, params)
            return cur.rowcount > 0

    def register_predictions_batch(
        self,
        records: Iterable[Union[StoredPredictionRecord, ProcessedStreamEvent]],
        id_column: Optional[str] = "customerID",
    ) -> int:
        """Persist multiple prediction records efficiently and return inserted count."""
        inserted = 0
        for rec in records:
            if self.register_prediction(rec, id_column=id_column):
                inserted += 1
        return inserted

    def submit_label(
        self,
        event_id: str,
        label: Any,
        arrival_timestamp: Optional[Union[str, Any]] = None,
        source: str = "ground_truth",
    ) -> LabelSubmissionResult:
        """Associate an incoming ground-truth label with its stored prediction."""
        now_iso = utc_now_iso()
        arrival_raw = arrival_timestamp if arrival_timestamp is not None else now_iso

        try:
            arrival_dt = parse_iso_timestamp(arrival_raw)
            arrival_iso = arrival_dt.isoformat()
        except (ValueError, TypeError) as exc:
            return self._record_rejected_label(
                event_id=str(event_id),
                outcome=LabelIngestOutcome.INVALID_LABEL,
                reason=f"Invalid label arrival timestamp: {exc}",
                raw_label=label,
                arrival_iso=now_iso,
                recorded_at=now_iso,
            )

        if not isinstance(event_id, str) or not event_id.strip():
            return self._record_rejected_label(
                event_id=str(event_id),
                outcome=LabelIngestOutcome.UNKNOWN_EVENT_ID,
                reason="Empty or non-string event_id.",
                raw_label=label,
                arrival_iso=arrival_iso,
                recorded_at=now_iso,
            )

        pred_row = self._conn.execute(
            "SELECT event_id, prediction_timestamp FROM predictions WHERE event_id = ?",
            (event_id,),
        ).fetchone()

        if pred_row is None:
            return self._record_rejected_label(
                event_id=event_id,
                outcome=LabelIngestOutcome.UNKNOWN_EVENT_ID,
                reason=f"No prediction found for event_id '{event_id}'.",
                raw_label=label,
                arrival_iso=arrival_iso,
                recorded_at=now_iso,
            )

        is_valid, encoded_label, error_reason = self._validate_and_encode_label(label)
        if not is_valid:
            return self._record_rejected_label(
                event_id=event_id,
                outcome=LabelIngestOutcome.INVALID_LABEL,
                reason=error_reason,
                raw_label=label,
                arrival_iso=arrival_iso,
                recorded_at=now_iso,
            )

        existing_match = self._conn.execute(
            "SELECT event_id FROM matched_labels WHERE event_id = ?",
            (event_id,),
        ).fetchone()
        if existing_match is not None:
            return self._record_rejected_label(
                event_id=event_id,
                outcome=LabelIngestOutcome.DUPLICATE,
                reason=f"Duplicate label ignored for already-labeled event_id '{event_id}'.",
                raw_label=label,
                arrival_iso=arrival_iso,
                recorded_at=now_iso,
            )

        pred_dt = parse_iso_timestamp(pred_row["prediction_timestamp"])
        delay_seconds = float((arrival_dt - pred_dt).total_seconds())
        if not self.allow_negative_delay and delay_seconds < 0.0:
            return self._record_rejected_label(
                event_id=event_id,
                outcome=LabelIngestOutcome.INVALID_LABEL,
                reason=(
                    f"Label arrival timestamp ({arrival_iso}) precedes prediction timestamp "
                    f"({pred_dt.isoformat()}) by {abs(delay_seconds):.3f}s."
                ),
                raw_label=label,
                arrival_iso=arrival_iso,
                recorded_at=now_iso,
            )

        sanitized_raw = sanitize_scalar(label)
        sanitized_encoded = sanitize_scalar(encoded_label)

        with self._conn:
            self._conn.execute(
                """
                INSERT INTO matched_labels (
                    event_id, raw_label_json, encoded_label_json,
                    label_arrival_timestamp, delay_seconds, source, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    json.dumps(sanitized_raw),
                    json.dumps(sanitized_encoded),
                    arrival_iso,
                    delay_seconds,
                    source,
                    now_iso,
                ),
            )

        return LabelSubmissionResult(
            event_id=event_id,
            outcome=LabelIngestOutcome.MATCHED,
            arrival_timestamp=arrival_iso,
            encoded_label=sanitized_encoded,
            raw_label=sanitized_raw,
            delay_seconds=delay_seconds,
            reason="Matched and persisted ground-truth label.",
        )

    def submit_labels_batch(
        self,
        submissions: Iterable[Union[GroundTruthRecord, Mapping[str, Any], tuple[str, Any, Optional[str]]]],
        source: str = "ground_truth",
    ) -> LabelBatchIngestionSummary:
        """Process a batch of arriving labels and summarize outcomes."""
        results: list[LabelSubmissionResult] = []
        counts = {
            LabelIngestOutcome.MATCHED: 0,
            LabelIngestOutcome.DUPLICATE: 0,
            LabelIngestOutcome.UNKNOWN_EVENT_ID: 0,
            LabelIngestOutcome.INVALID_LABEL: 0,
        }

        for item in submissions:
            if isinstance(item, GroundTruthRecord):
                res = self.submit_label(
                    event_id=item.event_id,
                    label=item.ground_truth_label,
                    arrival_timestamp=None,
                    source=source,
                )
            elif isinstance(item, Mapping):
                res = self.submit_label(
                    event_id=str(item.get("event_id", "")),
                    label=item.get("ground_truth_label", item.get("label")),
                    arrival_timestamp=item.get("arrival_timestamp")
                    or item.get("label_arrival_timestamp"),
                    source=str(item.get("source", source)),
                )
            elif isinstance(item, tuple) and len(item) >= 2:
                arrival = item[2] if len(item) > 2 else None
                res = self.submit_label(
                    event_id=str(item[0]),
                    label=item[1],
                    arrival_timestamp=arrival,
                    source=source,
                )
            else:
                raise DriftGuardError(
                    f"Unsupported label submission item type '{type(item).__name__}'."
                )

            counts[res.outcome] += 1
            results.append(res)

        return LabelBatchIngestionSummary(
            total_submitted=len(results),
            matched=counts[LabelIngestOutcome.MATCHED],
            duplicate=counts[LabelIngestOutcome.DUPLICATE],
            unknown_event_id=counts[LabelIngestOutcome.UNKNOWN_EVENT_ID],
            invalid_label=counts[LabelIngestOutcome.INVALID_LABEL],
            results=results,
        )

    def get_matched_records(
        self,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        limit: Optional[int] = None,
        order_by: str = "prediction_timestamp",
        newest_first: bool = False,
    ) -> list[MatchedLabeledRecord]:
        """Retrieve matched prediction+label records optionally filtered by prediction time.

        When ``newest_first=True`` and ``limit`` is provided, fetches the latest ``limit``
        matched records first and returns them in ascending chronological order.
        """
        valid_order_cols = {
            "prediction_timestamp": (
                "p.prediction_timestamp DESC, m.rowid DESC"
                if newest_first
                else "p.prediction_timestamp ASC"
            ),
            "label_arrival_timestamp": (
                "m.label_arrival_timestamp DESC, m.rowid DESC"
                if newest_first
                else "m.label_arrival_timestamp ASC"
            ),
        }
        order_sql = valid_order_cols.get(order_by)
        if order_sql is None:
            raise ValueError(
                f"Invalid order_by '{order_by}'. Expected one of {sorted(valid_order_cols)}."
            )

        clauses: list[str] = []
        params: list[Any] = []
        if start_time is not None:
            clauses.append("p.prediction_timestamp >= ?")
            params.append(parse_iso_timestamp(start_time).isoformat())
        if end_time is not None:
            clauses.append("p.prediction_timestamp <= ?")
            params.append(parse_iso_timestamp(end_time).isoformat())

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        limit_sql = f"LIMIT {int(limit)}" if limit is not None else ""

        query = f"""
            SELECT
                p.event_id,
                p.prediction_timestamp,
                m.label_arrival_timestamp,
                m.delay_seconds,
                p.model_name,
                p.adapter_type,
                p.prediction_json,
                m.encoded_label_json,
                m.raw_label_json,
                p.prediction_probability,
                p.class_probabilities_json,
                p.customer_id,
                m.source
            FROM matched_labels m
            INNER JOIN predictions p ON m.event_id = p.event_id
            {where_sql}
            ORDER BY {order_sql}
            {limit_sql}
        """
        rows = self._conn.execute(query, params).fetchall()
        matched: list[MatchedLabeledRecord] = []
        for row in rows:
            matched.append(
                MatchedLabeledRecord(
                    event_id=row["event_id"],
                    prediction_timestamp=row["prediction_timestamp"],
                    label_arrival_timestamp=row["label_arrival_timestamp"],
                    delay_seconds=float(row["delay_seconds"]),
                    model_name=row["model_name"],
                    adapter_type=row["adapter_type"],
                    prediction=json.loads(row["prediction_json"]),
                    encoded_label=json.loads(row["encoded_label_json"]),
                    raw_label=json.loads(row["raw_label_json"]),
                    prediction_probability=row["prediction_probability"],
                    class_probabilities=(
                        json.loads(row["class_probabilities_json"])
                        if row["class_probabilities_json"] is not None
                        else None
                    ),
                    customer_id=row["customer_id"],
                    source=row["source"],
                )
            )
        if newest_first:
            matched.reverse()
        return matched

    def get_pending_predictions(self) -> list[StoredPredictionRecord]:
        """Return predictions that do not yet have a matched valid ground-truth label."""
        rows = self._conn.execute(
            """
            SELECT
                p.event_id,
                p.prediction_timestamp,
                p.model_name,
                p.adapter_type,
                p.prediction_json,
                p.prediction_probability,
                p.class_probabilities_json,
                p.customer_id,
                p.metadata_json
            FROM predictions p
            LEFT JOIN matched_labels m ON p.event_id = m.event_id
            WHERE m.event_id IS NULL
            ORDER BY p.prediction_timestamp ASC
            """
        ).fetchall()

        pending: list[StoredPredictionRecord] = []
        for row in rows:
            pending.append(
                StoredPredictionRecord(
                    event_id=row["event_id"],
                    prediction_timestamp=row["prediction_timestamp"],
                    model_name=row["model_name"],
                    adapter_type=row["adapter_type"],
                    prediction=json.loads(row["prediction_json"]),
                    prediction_probability=row["prediction_probability"],
                    class_probabilities=(
                        json.loads(row["class_probabilities_json"])
                        if row["class_probabilities_json"] is not None
                        else None
                    ),
                    customer_id=row["customer_id"],
                    metadata=json.loads(row["metadata_json"]),
                )
            )
        return pending

    def get_availability_report(self, coverage_threshold: float = 0.2) -> LabelAvailabilityReport:
        """Compute persisted label coverage, pending counts, rejections, and delay statistics."""
        if not (0.0 <= coverage_threshold <= 1.0):
            raise ValueError("coverage_threshold must be within [0.0, 1.0].")

        total_predictions = int(
            self._conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        )
        labels_received = int(
            self._conn.execute("SELECT COUNT(*) FROM matched_labels").fetchone()[0]
        )
        pending_labels = max(0, total_predictions - labels_received)

        coverage_ratio = (
            float(labels_received / total_predictions) if total_predictions > 0 else 0.0
        )
        coverage_pct = coverage_ratio * 100.0

        log_rows = self._conn.execute(
            "SELECT outcome, COUNT(*) AS cnt FROM label_events_log GROUP BY outcome"
        ).fetchall()
        outcome_counts = {row["outcome"]: int(row["cnt"]) for row in log_rows}

        duplicate_labels = outcome_counts.get(LabelIngestOutcome.DUPLICATE.value, 0)
        invalid_labels = outcome_counts.get(LabelIngestOutcome.INVALID_LABEL.value, 0)
        unknown_event_ids = outcome_counts.get(LabelIngestOutcome.UNKNOWN_EVENT_ID.value, 0)
        total_attempts = (
            labels_received + duplicate_labels + invalid_labels + unknown_event_ids
        )

        delay_rows = self._conn.execute(
            "SELECT delay_seconds FROM matched_labels ORDER BY delay_seconds ASC"
        ).fetchall()
        delays = [float(row["delay_seconds"]) for row in delay_rows]

        avg_delay = float(mean(delays)) if delays else None
        med_delay = float(median(delays)) if delays else None
        min_delay = float(min(delays)) if delays else None
        max_delay = float(max(delays)) if delays else None

        coverage_sufficient = bool(
            total_predictions > 0 and coverage_ratio >= coverage_threshold
        )

        if total_predictions == 0:
            explanation = "No predictions registered in store yet."
        elif coverage_sufficient:
            delay_msg = (
                f"mean_delay={avg_delay:.2f}s, median_delay={med_delay:.2f}s"
                if avg_delay is not None and med_delay is not None
                else "no delays recorded"
            )
            explanation = (
                f"Label coverage {coverage_pct:.1f}% ({labels_received}/{total_predictions}) "
                f"meets threshold {coverage_threshold * 100:.1f}%; pending={pending_labels}, "
                f"{delay_msg}."
            )
        else:
            explanation = (
                f"Partial label coverage {coverage_pct:.1f}% ({labels_received}/{total_predictions}) "
                f"is below threshold {coverage_threshold * 100:.1f}%; {pending_labels} record(s) still pending."
            )

        return LabelAvailabilityReport(
            total_predictions=total_predictions,
            labels_received=labels_received,
            pending_labels=pending_labels,
            label_coverage_ratio=coverage_ratio,
            label_coverage_pct=coverage_pct,
            duplicate_labels=duplicate_labels,
            invalid_labels=invalid_labels,
            unknown_event_ids=unknown_event_ids,
            total_label_attempts=total_attempts,
            average_delay_seconds=avg_delay,
            median_delay_seconds=med_delay,
            min_delay_seconds=min_delay,
            max_delay_seconds=max_delay,
            coverage_threshold=coverage_threshold,
            coverage_sufficient=coverage_sufficient,
            explanation=explanation,
        )

    def _validate_and_encode_label(self, raw_label: Any) -> tuple[bool, Any, str]:
        """Validate non-null ground-truth label and apply optional domain/mapping."""
        value = sanitize_scalar(raw_label)
        if value is None:
            return False, None, "Ground-truth label is missing/None/NaN."
        if isinstance(value, bool):
            if self.label_mapping is None or value not in self.label_mapping:
                return False, None, f"Boolean label '{value}' is not accepted."
        if isinstance(value, (dict, list, tuple, set)):
            return False, None, f"Non-scalar label type '{type(value).__name__}' is invalid."
        if isinstance(value, str) and not value.strip():
            return False, None, "Ground-truth label is a blank string."

        if isinstance(value, str):
            value = value.strip()

        if self.label_mapping is not None:
            if value not in self.label_mapping:
                return (
                    False,
                    None,
                    f"Label {value!r} is outside allowed mapping keys {list(self.label_mapping.keys())}.",
                )
            encoded = self.label_mapping[value]
        elif self.allowed_labels is not None:
            if value not in self.allowed_labels:
                return (
                    False,
                    None,
                    f"Label {value!r} is outside allowed labels {list(self.allowed_labels)}.",
                )
            encoded = value
        else:
            encoded = value

        return True, encoded, ""

    def _record_rejected_label(
        self,
        event_id: str,
        outcome: LabelIngestOutcome,
        reason: str,
        raw_label: Any,
        arrival_iso: str,
        recorded_at: str,
    ) -> LabelSubmissionResult:
        sanitized_raw = sanitize_scalar(raw_label)
        try:
            raw_json = json.dumps(sanitized_raw)
        except TypeError:
            raw_json = json.dumps(str(sanitized_raw))

        with self._conn:
            self._conn.execute(
                """
                INSERT INTO label_events_log (
                    event_id, outcome, reason, raw_label_json, arrival_timestamp, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (event_id, outcome.value, reason, raw_json, arrival_iso, recorded_at),
            )
        logger.debug("Label submission %s for event '%s': %s", outcome.value, event_id, reason)
        return LabelSubmissionResult(
            event_id=event_id,
            outcome=outcome,
            arrival_timestamp=arrival_iso,
            raw_label=sanitized_raw,
            reason=reason,
        )
