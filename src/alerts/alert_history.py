"""SQLite-backed temporal window tracker and persistent alert history manager."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Optional, Union

from .alert_schema import AggregatedSignalsBundle, Alert, AlertStatus


class AlertHistoryStore:
    """Persists monitoring window signal states and historical Alert decisions.

    All history, streak counts, and transitions are partitioned by `(pipeline_id, model_id)`
    so multiple monitored models or pipelines never interfere with one another.
    """

    def __init__(
        self,
        db_path: Union[str, Path] = Path("data/incoming/driftguard_alerts.db"),
        pipeline_id: str = "default",
        model_id: str = "default",
    ) -> None:
        self.pipeline_id = str(pipeline_id).strip() or "default"
        self.model_id = str(model_id).strip() or "default"
        self._db_target = str(db_path)
        if self._db_target != ":memory:":
            resolved = Path(db_path)
            resolved.parent.mkdir(parents=True, exist_ok=True)
            self._db_target = str(resolved)

        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            self._db_target,
            check_same_thread=False,
            timeout=30.0,
        )
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def __enter__(self) -> "AlertHistoryStore":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close the SQLite connection cleanly."""
        if getattr(self, "_conn", None) is not None:
            self._conn.close()
            self._conn = None  # type: ignore[assignment]

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS window_history (
                    window_seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    pipeline_id TEXT NOT NULL DEFAULT 'default',
                    model_id TEXT NOT NULL DEFAULT 'default',
                    batch_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    candidate_status TEXT NOT NULL,
                    final_status TEXT NOT NULL,
                    active_signals_json TEXT NOT NULL,
                    clean_for_recovery INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS alert_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    alert_id TEXT UNIQUE NOT NULL,
                    pipeline_id TEXT NOT NULL DEFAULT 'default',
                    model_id TEXT NOT NULL DEFAULT 'default',
                    batch_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    status TEXT NOT NULL,
                    previous_status TEXT,
                    transition TEXT,
                    severity TEXT NOT NULL,
                    is_duplicate_ongoing INTEGER NOT NULL,
                    consecutive_windows_in_state INTEGER NOT NULL,
                    triggering_signals_json TEXT NOT NULL,
                    missing_evidence_json TEXT NOT NULL,
                    requires_retraining_review INTEGER NOT NULL,
                    payload_json TEXT NOT NULL
                );
                """
            )
            self._migrate_namespace_columns("window_history")
            self._migrate_namespace_columns("alert_history")
            self._conn.executescript(
                """
                CREATE INDEX IF NOT EXISTS idx_window_namespace_seq
                    ON window_history(pipeline_id, model_id, window_seq);
                CREATE INDEX IF NOT EXISTS idx_alert_namespace_id
                    ON alert_history(pipeline_id, model_id, id);
                """
            )

    def _migrate_namespace_columns(self, table_name: str) -> None:
        """Safely migrate legacy SQLite tables lacking pipeline_id / model_id columns."""
        cols = {
            row["name"]
            for row in self._conn.execute(f"PRAGMA table_info({table_name})").fetchall()
        }
        if "pipeline_id" not in cols:
            self._conn.execute(
                f"ALTER TABLE {table_name} ADD COLUMN pipeline_id TEXT NOT NULL DEFAULT 'default';"
            )
        if "model_id" not in cols:
            self._conn.execute(
                f"ALTER TABLE {table_name} ADD COLUMN model_id TEXT NOT NULL DEFAULT 'default';"
            )

    def _ns(
        self,
        pipeline_id: Optional[str] = None,
        model_id: Optional[str] = None,
    ) -> tuple[str, str]:
        p = str(pipeline_id).strip() if pipeline_id is not None else self.pipeline_id
        m = str(model_id).strip() if model_id is not None else self.model_id
        return p or "default", m or "default"

    def clear(
        self,
        pipeline_id: Optional[str] = None,
        model_id: Optional[str] = None,
        clear_all_namespaces: bool = False,
    ) -> None:
        """Delete recorded window and alert history rows for one namespace or all."""
        with self._conn:
            if clear_all_namespaces:
                self._conn.execute("DELETE FROM alert_history;")
                self._conn.execute("DELETE FROM window_history;")
            else:
                p, m = self._ns(pipeline_id, model_id)
                self._conn.execute(
                    "DELETE FROM alert_history WHERE pipeline_id = ? AND model_id = ?;",
                    (p, m),
                )
                self._conn.execute(
                    "DELETE FROM window_history WHERE pipeline_id = ? AND model_id = ?;",
                    (p, m),
                )

    def get_latest_alert(
        self,
        pipeline_id: Optional[str] = None,
        model_id: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        """Return the most recently persisted alert payload for a namespace, if any."""
        p, m = self._ns(pipeline_id, model_id)
        row = self._conn.execute(
            """
            SELECT payload_json FROM alert_history
            WHERE pipeline_id = ? AND model_id = ?
            ORDER BY id DESC LIMIT 1
            """,
            (p, m),
        ).fetchone()
        if row is None:
            return None
        return json.loads(row["payload_json"])

    def get_trailing_signal_streaks(
        self,
        signal_names: tuple[str, ...],
        pipeline_id: Optional[str] = None,
        model_id: Optional[str] = None,
    ) -> dict[str, int]:
        """Count unbounded trailing consecutive windows each signal was active."""
        p, m = self._ns(pipeline_id, model_id)
        streaks = {name: 0 for name in signal_names}
        still_active = set(signal_names)

        cursor = self._conn.execute(
            """
            SELECT active_signals_json FROM window_history
            WHERE pipeline_id = ? AND model_id = ?
            ORDER BY window_seq DESC
            """,
            (p, m),
        )
        for row in cursor:
            active = set(json.loads(row["active_signals_json"]))
            broken: list[str] = []
            for name in still_active:
                if name in active:
                    streaks[name] += 1
                else:
                    broken.append(name)
            for name in broken:
                still_active.remove(name)
            if not still_active:
                break
        cursor.close()
        return streaks

    def get_trailing_clean_windows(
        self,
        pipeline_id: Optional[str] = None,
        model_id: Optional[str] = None,
    ) -> int:
        """Count unbounded trailing consecutive clean windows eligible for recovery."""
        p, m = self._ns(pipeline_id, model_id)
        count = 0
        cursor = self._conn.execute(
            """
            SELECT clean_for_recovery FROM window_history
            WHERE pipeline_id = ? AND model_id = ?
            ORDER BY window_seq DESC
            """,
            (p, m),
        )
        for row in cursor:
            if int(row["clean_for_recovery"]) == 1:
                count += 1
            else:
                break
        cursor.close()
        return count

    def record_window_and_alert(
        self,
        bundle: AggregatedSignalsBundle,
        candidate_status: AlertStatus,
        alert: Alert,
        active_signals: list[str],
        clean_for_recovery: bool,
    ) -> None:
        """Persist window telemetry and the resulting Alert decision atomically."""
        p, m = self._ns(bundle.pipeline_id, bundle.model_id)
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO window_history (
                    pipeline_id, model_id, batch_id, timestamp,
                    candidate_status, final_status, active_signals_json, clean_for_recovery
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    p,
                    m,
                    bundle.batch_id,
                    alert.timestamp.isoformat(),
                    candidate_status.value,
                    alert.status.value,
                    json.dumps(sorted(active_signals)),
                    1 if clean_for_recovery else 0,
                ),
            )
            self._conn.execute(
                """
                INSERT INTO alert_history (
                    alert_id, pipeline_id, model_id, batch_id, timestamp,
                    status, previous_status, transition, severity, is_duplicate_ongoing,
                    consecutive_windows_in_state, triggering_signals_json,
                    missing_evidence_json, requires_retraining_review, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    alert.alert_id,
                    p,
                    m,
                    alert.batch_id,
                    alert.timestamp.isoformat(),
                    alert.status.value,
                    alert.previous_status.value if alert.previous_status else None,
                    alert.transition,
                    alert.severity.value,
                    1 if alert.is_duplicate_ongoing else 0,
                    int(alert.consecutive_windows_in_state),
                    json.dumps(alert.triggering_signals),
                    json.dumps(alert.missing_or_insufficient_evidence),
                    1 if alert.requires_retraining_review else 0,
                    json.dumps(alert.to_dict()),
                ),
            )

    def list_alerts(
        self,
        include_duplicates: bool = True,
        limit: Optional[int] = None,
        pipeline_id: Optional[str] = None,
        model_id: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Retrieve persisted alert payloads for a namespace ordered chronologically."""
        p, m = self._ns(pipeline_id, model_id)
        dup_clause = "" if include_duplicates else "AND is_duplicate_ongoing = 0"
        limit_sql = f"LIMIT {int(limit)}" if limit is not None else ""
        rows = self._conn.execute(
            f"""
            SELECT payload_json FROM alert_history
            WHERE pipeline_id = ? AND model_id = ? {dup_clause}
            ORDER BY id ASC {limit_sql}
            """,
            (p, m),
        ).fetchall()
        return [json.loads(row["payload_json"]) for row in rows]

    def list_transitions(
        self,
        pipeline_id: Optional[str] = None,
        model_id: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Return chronological state transitions recorded for a namespace."""
        p, m = self._ns(pipeline_id, model_id)
        rows = self._conn.execute(
            """
            SELECT batch_id, timestamp, previous_status, status, transition, severity
            FROM alert_history
            WHERE pipeline_id = ? AND model_id = ? AND transition IS NOT NULL
            ORDER BY id ASC
            """,
            (p, m),
        ).fetchall()
        return [
            {
                "batch_id": row["batch_id"],
                "timestamp": row["timestamp"],
                "previous_status": row["previous_status"],
                "status": row["status"],
                "transition": row["transition"],
                "severity": row["severity"],
            }
            for row in rows
        ]
