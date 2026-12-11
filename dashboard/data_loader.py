"""Read-only data loading and transformation layer for the DriftGuard dashboard & API.

Strictly reads actual live (`data/live/`) and historical Phase 2-7 outputs
(JSON, JSONL, CSV, SQLite) without modifying historical artifacts or fabricating metrics.
Live storage takes precedence automatically whenever live monitoring data exists.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.adapters import create_adapter
from src.alerts import benjamini_hochberg_adjust
from src.core import DriftGuardConfig, get_logger
from src.data import TelcoChurnDataLoader
from src.evaluation import compute_f1_drift_impact, summarize_cross_model_drift_impact
from src.labels import DelayedLabelPerformanceEvaluator, SQLiteLabelStore
from src.training import (
    clean_telco_dataframe,
    prepare_telco_features_and_target,
    stratified_train_val_test_split,
)

from .config import DashboardPaths, PROJECT_ROOT, resolve_dashboard_paths

logger = get_logger("dashboard.data_loader")

_FULL_READ_BYTE_LIMIT = 2 * 1024 * 1024  # 2 MB: small fixtures/tests always read 100% verbatim
_GLOBAL_REFERENCE_CACHE: dict[tuple[str, str, float, float], dict[str, Any]] = {}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _file_provenance(path: Path, role: str) -> dict[str, Any]:
    exists = path.exists()
    mtime_iso: Optional[str] = None
    size_bytes = 0
    if exists and path.is_file():
        stat = path.stat()
        size_bytes = int(stat.st_size)
        mtime_iso = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()
    return {
        "role": role,
        "path": str(path),
        "exists": exists,
        "size_bytes": size_bytes,
        "last_modified": mtime_iso,
    }


def _safe_read_json(path: Path) -> tuple[Optional[dict[str, Any]], list[str]]:
    warnings: list[str] = []
    if not path.exists():
        warnings.append(f"Missing JSON file: {path}")
        return None, warnings
    try:
        raw = path.read_text(encoding="utf-8").strip()
        if not raw:
            warnings.append(f"Empty JSON file: {path}")
            return None, warnings
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            warnings.append(f"Expected JSON object in {path}, got {type(parsed).__name__}.")
            return None, warnings
        return parsed, warnings
    except (OSError, json.JSONDecodeError) as exc:
        warnings.append(f"Failed to parse JSON file {path}: {exc}")
        return None, warnings


def _file_sig(path: Path) -> tuple[int, int]:
    """Return lightweight (mtime_ns, size) signature for automatic cache invalidation on file change."""
    try:
        st = path.stat()
        return (int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return (0, -1)


def _count_jsonl_lines(path: Path) -> int:
    """Fast buffered line count for large append-only JSONL logs without JSON deserialization."""
    total = 0
    ends_with_nl = True
    last_nonempty = False
    try:
        with path.open("rb") as handle:
            while True:
                chunk = handle.read(4 * 1024 * 1024)
                if not chunk:
                    break
                total += chunk.count(b"\n")
                ends_with_nl = chunk.endswith(b"\n")
                last_nonempty = bool(chunk.strip())
        if not ends_with_nl and last_nonempty:
            total += 1
    except OSError:
        return 0
    return total


def _safe_read_jsonl(
    path: Path,
    missing_ok: bool = False,
    max_tail_lines: Optional[int] = None,
) -> tuple[list[dict[str, Any]], int, list[str]]:
    warnings: list[str] = []
    rows: list[dict[str, Any]] = []
    corrupted = 0
    if not path.exists():
        if not missing_ok:
            warnings.append(f"Missing JSONL file: {path}")
        return rows, corrupted, warnings
    try:
        file_size = path.stat().st_size
        if max_tail_lines is not None and max_tail_lines > 0 and file_size > _FULL_READ_BYTE_LIMIT:
            tail_bytes = max(4 * 1024 * 1024, max_tail_lines * 16384)
            with path.open("rb") as handle:
                start_pos = max(0, file_size - tail_bytes)
                handle.seek(start_pos)
                raw_bytes = handle.read()
            raw_lines = raw_bytes.decode("utf-8", errors="replace").splitlines()
            if start_pos > 0 and raw_lines:
                raw_lines = raw_lines[1:]  # drop partial first line at seek boundary
            candidate_lines = [ln.strip() for ln in raw_lines if ln.strip()][-max_tail_lines:]
            for idx, stripped in enumerate(candidate_lines, start=1):
                try:
                    item = json.loads(stripped)
                    if isinstance(item, dict):
                        rows.append(item)
                    else:
                        corrupted += 1
                except json.JSONDecodeError:
                    corrupted += 1
                    logger.warning("Corrupted JSONL tail line %d in %s skipped.", idx, path)
            if corrupted > 0:
                warnings.append(f"Skipped {corrupted} corrupted/non-object JSONL line(s) in {path.name}.")
            return rows, corrupted, warnings

        with path.open("r", encoding="utf-8") as handle:
            for line_no, raw_line in enumerate(handle, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    item = json.loads(stripped)
                    if isinstance(item, dict):
                        rows.append(item)
                    else:
                        corrupted += 1
                except json.JSONDecodeError:
                    corrupted += 1
                    logger.warning("Corrupted JSONL line %d in %s skipped.", line_no, path)
        if corrupted > 0:
            warnings.append(f"Skipped {corrupted} corrupted/non-object JSONL line(s) in {path.name}.")
    except OSError as exc:
        warnings.append(f"Failed to read JSONL file {path}: {exc}")
    return rows, corrupted, warnings


def _connect_sqlite_readonly(db_path: Path) -> Optional[sqlite3.Connection]:
    if not db_path.exists() or not db_path.is_file():
        return None
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _parse_iso_dt(value: Any) -> Optional[datetime]:
    if not value:
        return None
    text = str(value).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def _is_numerical_method(method: str) -> bool:
    m = method.lower()
    return any(tok in m for tok in ("kolmogorov", "ks", "wasserstein", "psi", "numeric"))


def _compute_fdr_adjusted_checks(raw_checks: list[dict[str, Any]], alpha: float) -> list[dict[str, Any]]:
    """Apply DriftGuard's exact BH-FDR adjustment across raw Phase 4 feature checks."""
    p_indices: list[int] = []
    p_values: list[float] = []
    for idx, chk in enumerate(raw_checks):
        pval = chk.get("p_value")
        status = str(chk.get("status", ""))
        if pval is not None and status != "insufficient_samples":
            p_indices.append(idx)
            p_values.append(float(pval))

    q_map: dict[int, float] = {}
    if p_values:
        q_vals = benjamini_hochberg_adjust(p_values)
        for orig_idx, qv in zip(p_indices, q_vals):
            q_map[orig_idx] = float(qv)

    enriched: list[dict[str, Any]] = []
    for idx, chk in enumerate(raw_checks):
        q_val = q_map.get(idx)
        pract_sig = bool(chk.get("practically_significant"))
        raw_det = bool(chk.get("detected"))
        fdr_det = bool(
            q_val is not None
            and q_val < alpha
            and pract_sig
            and str(chk.get("status")) != "insufficient_samples"
        )
        method = str(chk.get("statistical_method", ""))
        ftype = "numerical" if _is_numerical_method(method) else "categorical"
        enriched.append(
            {
                "feature_name": str(chk.get("signal_name", "")),
                "feature_type": ftype,
                "statistical_method": method,
                "test_statistic": chk.get("test_statistic"),
                "effect_size": chk.get("effect_size"),
                "p_value": chk.get("p_value"),
                "fdr_q_value": q_val,
                "configured_threshold": chk.get("configured_threshold", alpha),
                "practical_threshold": chk.get("practical_threshold"),
                "sample_size": chk.get("sample_size", 0),
                "reference_sample_size": chk.get("reference_sample_size"),
                "raw_detected": raw_det,
                "fdr_detected": fdr_det,
                "status": str(chk.get("status", "unknown")),
                "severity": str(chk.get("severity", "none")),
                "explanation": str(chk.get("explanation", "")),
                "metadata": dict(chk.get("metadata") or {}),
            }
        )
    return enriched


class DriftGuardDashboardDataLoader:
    """Strictly read-only facade prioritizing live storage (`data/live/`) or isolated multi-model storage."""

    def __init__(
        self,
        project_root: Path = PROJECT_ROOT,
        config_path: Path = Path("configs/default_config.json"),
        selected_model_id: Optional[str] = None,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.config_path = config_path
        self.config: DriftGuardConfig
        self.paths: DashboardPaths
        self.config, base_paths = resolve_dashboard_paths(
            project_root=self.project_root,
            config_path=config_path,
        )
        self.selected_model_id: Optional[str] = None
        self.selected_model_entry: Optional[dict[str, Any]] = None
        self._adapter_type: str = self.config.model.adapter_type
        self._model_name: str = self.config.model.model_name
        self.paths = base_paths

        clean_model_id = (selected_model_id or "").strip()
        if clean_model_id and clean_model_id.lower() != "default":
            reg_data, _ = _safe_read_json(base_paths.models_registry_json)
            models_map = (reg_data or {}).get("models") or {}
            entry = models_map.get(clean_model_id)
            if isinstance(entry, dict):
                self.selected_model_id = clean_model_id
                self.selected_model_entry = entry
                self._adapter_type = str(entry.get("adapter_type", self.config.model.adapter_type))
                self._model_name = clean_model_id
                raw_art = Path(str(entry.get("artifact_path", base_paths.model_path)))
                resolved_art = raw_art if raw_art.is_absolute() else (self.project_root / raw_art)
                model_live_dir = base_paths.multi_model_dir / clean_model_id
                self.paths = replace(
                    base_paths,
                    model_path=resolved_art,
                    live_data_dir=model_live_dir,
                    live_predictions_file=model_live_dir / "stream_predictions.jsonl",
                    live_labels_file=model_live_dir / "stream_labels.jsonl",
                    live_failed_events_file=model_live_dir / "stream_failed_events.jsonl",
                    live_monitoring_state_file=model_live_dir / "monitoring_state.jsonl",
                    live_labels_db=model_live_dir / "driftguard_labels.db",
                    live_alerts_db=model_live_dir / "driftguard_alerts.db",
                )
        self._reference_cache: Optional[dict[str, Any]] = None
        self._live_states_cache: Optional[tuple[tuple[int, int], list[dict[str, Any]], list[str]]] = None
        self._stream_events_cache: dict[bool, tuple[tuple[tuple[int, int], ...], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], str, list[str]]] = {}
        self._stream_counts_cache: dict[bool, tuple[int, int, int]] = {}
        self._sqlite_alerts_cache: Optional[tuple[tuple[tuple[int, int], ...], list[dict[str, Any]], list[str]]] = None
        self._direct_sqlite_cache: Optional[dict[str, Any]] = None
        self._direct_sqlite_sig: tuple[int, int] = (0, -1)
        self._json_cache: dict[Path, tuple[tuple[int, int], Optional[dict[str, Any]], list[str]]] = {}

    def list_available_models(self) -> list[dict[str, Any]]:
        """List registered models from `models/registry/registry.json`."""
        reg_data, _ = _safe_read_json(self.paths.models_registry_json)
        eval_data, _ = _safe_read_json(self.paths.multi_model_evaluation_json)
        best_name = (eval_data or {}).get("best_validation_model_name")
        models_map = (reg_data or {}).get("models") or {}
        out: list[dict[str, Any]] = []
        for m_name, entry in models_map.items():
            if not isinstance(entry, dict):
                continue
            out.append(
                {
                    "model_name": m_name,
                    "display_name": str(entry.get("display_name", m_name)),
                    "version": str(entry.get("latest_version", "v1")),
                    "adapter_type": str(entry.get("adapter_type", "sklearn")),
                    "estimator_class": str(entry.get("estimator_class", "")),
                    "is_best_validation_model": (m_name == best_name),
                }
            )
        return out

    def _read_json_cached(self, path: Path) -> tuple[Optional[dict[str, Any]], list[str]]:
        sig = _file_sig(path)
        cached = self._json_cache.get(path)
        if cached is None or cached[0] != sig:
            data, warn = _safe_read_json(path)
            self._json_cache[path] = (sig, data, warn)
            return data, list(warn)
        return cached[1], list(cached[2])

    def _load_live_states(self) -> tuple[list[dict[str, Any]], list[str]]:
        """Read persisted per-window live monitoring state snapshots in chronological order (tail-bounded)."""
        sig = _file_sig(self.paths.live_monitoring_state_file)
        if self._live_states_cache is None or self._live_states_cache[0] != sig:
            rows, _, warnings = _safe_read_jsonl(
                self.paths.live_monitoring_state_file,
                missing_ok=True,
                max_tail_lines=200,
            )
            self._live_states_cache = (sig, rows, warnings)
        return self._live_states_cache[1], list(self._live_states_cache[2])

    def is_live_active(self) -> bool:
        """Return True whenever isolated live monitoring storage (`data/live/`) has recorded data."""
        if self.paths.live_monitoring_state_file.exists() and self.paths.live_monitoring_state_file.stat().st_size > 0:
            return True
        if self.paths.live_predictions_file.exists() and self.paths.live_predictions_file.stat().st_size > 0:
            return True
        conn = _connect_sqlite_readonly(self.paths.live_labels_db)
        if conn is not None:
            try:
                tables = {
                    r["name"]
                    for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                }
                if "predictions" in tables:
                    cnt = int(conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0])
                    return cnt > 0
            except Exception:
                return False
            finally:
                conn.close()
        return False

    def _load_reference_artifacts(
        self,
    ) -> tuple[Optional[pd.DataFrame], Optional[np.ndarray], Optional[np.ndarray], list[str]]:
        """Reconstruct exact reference train split + baseline predictions without mutating files."""
        warnings: list[str] = []
        if self._reference_cache is not None:
            return (
                self._reference_cache["ref_df"],
                self._reference_cache["ref_preds"],
                self._reference_cache["ref_probs"],
                list(self._reference_cache["warnings"]),
            )

        ref_file = self.paths.reference_dataset
        if not ref_file.exists():
            warnings.append(f"Reference dataset not found at {ref_file}; raw reference distributions unavailable.")
            return None, None, None, warnings

        model_file = self.paths.model_path
        ref_mtime = ref_file.stat().st_mtime if ref_file.exists() else 0.0
        model_mtime = model_file.stat().st_mtime if model_file.exists() else 0.0
        global_key = (str(ref_file), str(model_file), ref_mtime, model_mtime)
        if global_key in _GLOBAL_REFERENCE_CACHE:
            cached = _GLOBAL_REFERENCE_CACHE[global_key]
            self._reference_cache = cached
            return cached["ref_df"], cached["ref_preds"], cached["ref_probs"], list(cached["warnings"])

        try:
            loader = TelcoChurnDataLoader(
                file_path=ref_file,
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
            ref_df = clean_telco_dataframe(full_df.loc[split.X_train.index].copy())
        except Exception as exc:  # pragma: no cover - defensive guard
            warnings.append(f"Could not reconstruct reference split: {exc}")
            return None, None, None, warnings

        ref_preds: Optional[np.ndarray] = None
        ref_probs: Optional[np.ndarray] = None
        model_file = self.paths.model_path
        if model_file.exists():
            try:
                adapter = create_adapter(
                    adapter_type=self._adapter_type,
                    model_name=self._model_name,
                )
                adapter.load_model(model_file)
                feat_df = ref_df.drop(
                    columns=[c for c in (self.config.data.id_column, self.config.data.target_column) if c in ref_df.columns]
                )
                if adapter.supports_probabilities():
                    out = adapter.predict_with_proba(feat_df)
                    ref_preds = np.asarray(out.predictions).reshape(-1)
                    probs = np.asarray(out.probabilities, dtype=float)
                    ref_probs = probs[:, 1] if probs.ndim == 2 and probs.shape[1] > 1 else probs.reshape(-1)
                else:
                    out = adapter.predict(feat_df)
                    ref_preds = np.asarray(out.predictions).reshape(-1)
            except Exception as exc:  # pragma: no cover - defensive guard
                warnings.append(f"Could not generate reference predictions from model: {exc}")
        else:
            warnings.append(f"Baseline model file missing at {model_file}; reference prediction distribution unavailable.")

        self._reference_cache = {
            "ref_df": ref_df,
            "ref_preds": ref_preds,
            "ref_probs": ref_probs,
            "warnings": list(warnings),
        }
        _GLOBAL_REFERENCE_CACHE[global_key] = self._reference_cache
        return ref_df, ref_preds, ref_probs, warnings

    def _load_stream_events(
        self,
        prefer_live: bool = True,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], str, list[str]]:
        """Load live (`data/live/`) or fallback historical (`data/incoming/` or snapshot) stream JSONL."""
        live_active_files = prefer_live and self.paths.live_predictions_file.exists()
        if live_active_files:
            sig = (
                _file_sig(self.paths.live_predictions_file),
                _file_sig(self.paths.live_labels_file),
                _file_sig(self.paths.live_failed_events_file),
            )
        else:
            sig = (
                _file_sig(self.paths.stream_predictions_file),
                _file_sig(self.paths.stream_labels_file),
                _file_sig(self.paths.stream_failed_events_file),
            )

        cached = self._stream_events_cache.get(prefer_live)
        if cached is not None and cached[0] == sig:
            return cached[1], cached[2], cached[3], cached[4], list(cached[5])

        warnings: list[str] = []
        if live_active_files:
            p_path = self.paths.live_predictions_file
            l_path = self.paths.live_labels_file
            f_path = self.paths.live_failed_events_file
            preds, _, p_warn = _safe_read_jsonl(p_path, max_tail_lines=1000)
            labels, _, l_warn = _safe_read_jsonl(l_path, missing_ok=True, max_tail_lines=1000)
            failed, _, f_warn = _safe_read_jsonl(f_path, missing_ok=True, max_tail_lines=500)
            warnings.extend(p_warn + l_warn + f_warn)
            p_total = _count_jsonl_lines(p_path) if p_path.stat().st_size > _FULL_READ_BYTE_LIMIT else len(preds)
            l_total = _count_jsonl_lines(l_path) if (l_path.exists() and l_path.stat().st_size > _FULL_READ_BYTE_LIMIT) else len(labels)
            f_total = _count_jsonl_lines(f_path) if (f_path.exists() and f_path.stat().st_size > _FULL_READ_BYTE_LIMIT) else len(failed)
            self._stream_events_cache[prefer_live] = (sig, preds, labels, failed, "LIVE", warnings)
            self._stream_counts_cache[prefer_live] = (p_total, l_total, f_total)
            return preds, labels, failed, "LIVE", list(warnings)

        preds_path = self.paths.stream_predictions_file
        if not preds_path.exists():
            fallback = self.paths.project_root / "experiments" / "phase4_inputs" / "baseline_stream" / "stream_predictions.jsonl"
            if fallback.exists():
                preds_path = fallback
                warnings.append(f"Using preserved snapshot predictions file: {fallback}")

        labels_path = self.paths.stream_labels_file
        if not labels_path.exists():
            fallback_lbl = self.paths.project_root / "experiments" / "phase4_inputs" / "baseline_stream" / "stream_labels.jsonl"
            if fallback_lbl.exists():
                labels_path = fallback_lbl

        preds, _, p_warn = _safe_read_jsonl(preds_path)
        labels, _, l_warn = _safe_read_jsonl(labels_path, missing_ok=True)
        failed, _, f_warn = _safe_read_jsonl(self.paths.stream_failed_events_file, missing_ok=True)
        warnings.extend(p_warn + l_warn + f_warn)
        self._stream_events_cache[prefer_live] = (sig, preds, labels, failed, "HISTORICAL EXPERIMENT", warnings)
        self._stream_counts_cache[prefer_live] = (len(preds), len(labels), len(failed))
        return preds, labels, failed, "HISTORICAL EXPERIMENT", list(warnings)

    def _evaluate_live_sqlite_directly(self) -> Optional[dict[str, Any]]:
        """Read-only fallback evaluating live `data/live/driftguard_labels.db` directly if DB exists."""
        db_path = self.paths.live_labels_db
        sig = _file_sig(db_path)
        if self._direct_sqlite_sig == sig and sig != (0, -1):
            return self._direct_sqlite_cache
        self._direct_sqlite_sig = sig
        if not db_path.exists() or not db_path.is_file():
            return None
        try:
            # Open read-only check first to avoid empty schema writes on arbitrary files
            ro_conn = _connect_sqlite_readonly(db_path)
            if ro_conn is None:
                return None
            try:
                tables = {
                    r["name"]
                    for r in ro_conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                }
                if "predictions" not in tables or "matched_labels" not in tables:
                    return None
                pred_cnt = int(ro_conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0])
                if pred_cnt == 0:
                    return None
            finally:
                ro_conn.close()

            with SQLiteLabelStore(db_path=db_path) as store:
                avail = store.get_availability_report(
                    coverage_threshold=self.config.alerting.min_label_coverage_for_performance
                )
                matched = store.get_matched_records()
                evaluator = DelayedLabelPerformanceEvaluator(
                    min_sample_size=self.config.alerting.min_labeled_samples_for_performance
                )
                metrics = evaluator.evaluate_records(
                    matched_records=matched,
                    pending_count=avail.pending_labels,
                )
                self._direct_sqlite_cache = {
                    "availability_report": avail.to_dict(),
                    "evaluation_metrics": metrics.to_dict(),
                }
                return self._direct_sqlite_cache
        except Exception as exc:  # pragma: no cover - defensive guard
            logger.warning("Failed direct read-only live label DB evaluation: %s", exc)
            return None

    def _read_sqlite_alerts(self) -> tuple[list[dict[str, Any]], list[str]]:
        db_sources: list[tuple[Path, str]] = [
            (self.paths.live_alerts_db, "live_sqlite_alert_store"),
        ]
        if self.selected_model_id is None:
            db_sources.append((self.paths.legacy_alerts_db, "legacy_sqlite_alert_store"))
        sig = tuple(_file_sig(p) for p, _ in db_sources)
        if self._sqlite_alerts_cache is not None and self._sqlite_alerts_cache[0] == sig:
            return self._sqlite_alerts_cache[1], list(self._sqlite_alerts_cache[2])
        warnings: list[str] = []
        records: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for db_path, source_label in db_sources:
            conn = _connect_sqlite_readonly(db_path)
            if conn is None:
                continue
            try:
                tables = {
                    row["name"]
                    for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                }
                if "alert_history" not in tables:
                    continue
                rows = conn.execute("SELECT * FROM alert_history ORDER BY id DESC LIMIT 250").fetchall()
                for row in rows:
                    payload = json.loads(row["payload_json"])
                    norm = self._normalize_alert_record(payload, source=source_label)
                    if norm["alert_id"] and norm["alert_id"] not in seen_ids:
                        records.append(norm)
                        seen_ids.add(norm["alert_id"])
            except Exception as exc:
                warnings.append(f"Failed reading SQLite alert history ({db_path.name}): {exc}")
            finally:
                conn.close()
        self._sqlite_alerts_cache = (sig, records, warnings)
        return records, list(warnings)

    def _normalize_alert_record(
        self,
        payload: dict[str, Any],
        source: str,
        fallback_description: str = "",
    ) -> dict[str, Any]:
        diag = payload.get("diagnostic_report")
        if not isinstance(diag, dict):
            diag = payload if "primary_diagnosis" in payload else None

        status = str(payload.get("status") or (diag or {}).get("status") or "UNAVAILABLE")
        severity = str(payload.get("severity") or (diag or {}).get("severity") or "none")
        timestamp = str(payload.get("timestamp") or (diag or {}).get("timestamp") or "")
        pipeline_id = str(payload.get("pipeline_id") or (diag or {}).get("pipeline_id") or "default")
        model_id = str(payload.get("model_id") or (diag or {}).get("model_id") or "default")
        alert_id = str(payload.get("alert_id") or (diag or {}).get("alert_id") or "")
        batch_id = str(payload.get("batch_id") or (diag or {}).get("batch_id") or "")

        primary_signal = (diag or {}).get("primary_contributing_signal")
        if not primary_signal:
            triggers = payload.get("triggering_signals") or []
            primary_signal = triggers[0] if triggers else None

        evidence_quality = str((diag or {}).get("evidence_quality") or "unavailable")
        requires_review = bool(
            payload.get("requires_retraining_review", (diag or {}).get("requires_retraining_review", False))
        )

        return {
            "alert_id": alert_id,
            "batch_id": batch_id,
            "timestamp": timestamp,
            "pipeline_id": pipeline_id,
            "model_id": model_id,
            "status": status,
            "severity": severity,
            "primary_contributing_signal": primary_signal,
            "secondary_contributing_signals": list((diag or {}).get("secondary_contributing_signals") or []),
            "evidence_quality": evidence_quality,
            "requires_retraining_review": requires_review,
            "description": fallback_description or (diag or {}).get("primary_diagnosis", ""),
            "diagnostic_report": diag,
            "source": source,
        }

    def load_drift_data(self, window_id: Optional[str] = None) -> dict[str, Any]:
        """Load feature drift reports prioritizing live windows over historical Phase 4 experiments."""
        warnings: list[str] = []
        sources = [
            _file_provenance(self.paths.live_monitoring_state_file, "live_monitoring_state"),
            _file_provenance(self.paths.phase4_experiments_json, "phase4_drift_experiments"),
            _file_provenance(self.paths.reference_dataset, "reference_dataset"),
            _file_provenance(self.paths.live_predictions_file, "live_stream_predictions"),
        ]

        live_states, live_warn = self._load_live_states()
        warnings.extend(live_warn)
        live_drift_exps = [
            {
                "experiment_id": f"live:{st['window_id']}",
                "title": f"[LIVE] {st['window_id']} ({st.get('trigger_reason', 'window')})",
                "data_source": "live_monitoring_pipeline",
                "data_mode": "LIVE",
                "notes": st.get("replay_notice", "Live streaming monitoring window."),
                "window_events_count": st.get("window_events_count", 0),
                "data_drift": st.get("data_drift"),
            }
            for st in reversed(live_states)
            if st.get("data_drift") is not None
        ]

        p4_data, p4_warn = _safe_read_json(self.paths.phase4_experiments_json)
        warnings.extend(p4_warn)
        hist_exps = [
            {
                **e,
                "data_mode": "HISTORICAL EXPERIMENT",
            }
            for e in (p4_data or {}).get("experiments") or []
        ]

        experiments = live_drift_exps + hist_exps
        alpha = float(
            ((p4_data or {}).get("monitoring_config") or {}).get(
                "data_drift_threshold", self.config.monitoring.data_drift_threshold
            )
        )
        available_windows = [str(e.get("experiment_id", "")) for e in experiments if e.get("experiment_id")]

        selected_exp: Optional[dict[str, Any]] = None
        if experiments:
            if window_id:
                matches = [e for e in experiments if str(e.get("experiment_id")) == window_id]
                if matches:
                    selected_exp = matches[0]
                else:
                    warnings.append(f"Requested drift window '{window_id}' not found; showing first available window.")
                    selected_exp = experiments[0]
            else:
                selected_exp = experiments[0]

        features: list[dict[str, Any]] = []
        summary: dict[str, Any] = {
            "window_id": selected_exp.get("experiment_id") if selected_exp else None,
            "title": selected_exp.get("title") if selected_exp else None,
            "data_source": selected_exp.get("data_source") if selected_exp else None,
            "data_mode": (selected_exp or {}).get("data_mode", "HISTORICAL EXPERIMENT"),
            "notes": selected_exp.get("notes") if selected_exp else None,
            "sample_size": 0,
            "reference_sample_size": (p4_data or {}).get("reference_split_rows"),
            "alpha": alpha,
            "total_features": 0,
            "fdr_drifted_count": 0,
            "raw_drifted_count": 0,
            "non_drifted_count": 0,
            "insufficient_samples": False,
            "status": "unavailable",
        }
        if selected_exp is not None:
            dd = selected_exp.get("data_drift") or {}
            raw_checks = list(dd.get("checks") or [])
            features = _compute_fdr_adjusted_checks(raw_checks, alpha=alpha)
            fdr_drifted = sum(1 for f in features if f["fdr_detected"])
            raw_drifted = sum(1 for f in features if f["raw_detected"])
            summary.update(
                {
                    "sample_size": int(dd.get("sample_size", 0)),
                    "reference_sample_size": dd.get("reference_sample_size") or (p4_data or {}).get("reference_split_rows"),
                    "total_features": len(features),
                    "fdr_drifted_count": fdr_drifted,
                    "raw_drifted_count": raw_drifted,
                    "non_drifted_count": max(0, len(features) - fdr_drifted),
                    "insufficient_samples": str(dd.get("status")) == "insufficient_samples",
                    "status": str(dd.get("status", "unknown")),
                    "severity": str(dd.get("severity", "none")),
                    "explanation": str(dd.get("explanation", "")),
                }
            )

        return {
            "summary": summary,
            "available_windows": available_windows,
            "features": features,
            "provenance": {
                "data_sources": sources,
                "last_updated": _utc_now_iso(),
                "records_loaded": {"live_windows": len(live_drift_exps), "historical_windows": len(hist_exps), "features": len(features)},
                "warnings": warnings,
            },
        }

    def load_feature_comparison(self, feature_name: str, window_id: Optional[str] = None) -> dict[str, Any]:
        """Load reference and incoming distributions (live or historical raw stream) for one feature."""
        drift_payload = self.load_drift_data(window_id=window_id)
        warnings = list(drift_payload["provenance"]["warnings"])
        features = drift_payload["features"]
        match = next((f for f in features if f["feature_name"] == feature_name), None)
        if match is None and features:
            match = features[0]
            feature_name = match["feature_name"]

        ref_df, _, _, ref_warn = self._load_reference_artifacts()
        warnings.extend(ref_warn)

        ref_values: list[Any] = []
        if ref_df is not None and feature_name in ref_df.columns:
            series = ref_df[feature_name]
            if match and match["feature_type"] == "numerical":
                ref_values = pd.to_numeric(series, errors="coerce").dropna().tolist()
            else:
                ref_values = series.dropna().astype(str).tolist()

        inc_values: list[Any] = []
        inc_available = False
        inc_note = ""
        data_source = str(drift_payload["summary"].get("data_source") or "")
        sample_size = int(drift_payload["summary"].get("sample_size") or 0)

        preds: list[dict[str, Any]] = []
        if data_source == "live_monitoring_pipeline":
            preds, _, _, _, s_warn = self._load_stream_events(prefer_live=True)
            warnings.extend(s_warn)
            if preds:
                slice_preds = preds[-sample_size:] if sample_size > 0 else preds
                inc_raw = [r.get("customer_features", {}).get(feature_name) for r in slice_preds]
                if match and match["feature_type"] == "numerical":
                    inc_values = pd.to_numeric(pd.Series(inc_raw), errors="coerce").dropna().tolist()
                else:
                    inc_values = [str(v) for v in inc_raw if v is not None and str(v).strip() != ""]
                inc_available = len(inc_values) > 0
        elif data_source in {"real_phase3_preserved_stream", "real_phase3_preserved_stream_slice"}:
            preds, _, _, _, s_warn = self._load_stream_events(prefer_live=False)
            warnings.extend(s_warn)
            if preds:
                slice_preds = preds[:sample_size] if sample_size > 0 else preds
                inc_raw = [r.get("customer_features", {}).get(feature_name) for r in slice_preds]
                if match and match["feature_type"] == "numerical":
                    inc_values = pd.to_numeric(pd.Series(inc_raw), errors="coerce").dropna().tolist()
                else:
                    inc_values = [str(v) for v in inc_raw if v is not None and str(v).strip() != ""]
                inc_available = len(inc_values) > 0
        else:
            inc_note = (
                "Row-level incoming feature values were not persisted for this synthetic experiment window; "
                "displaying recorded statistical summary metrics without fabricating raw incoming samples."
            )

        return {
            "feature_name": feature_name,
            "window_id": drift_payload["summary"].get("window_id"),
            "data_mode": drift_payload["summary"].get("data_mode"),
            "check": match,
            "reference_values": ref_values,
            "incoming_values": inc_values,
            "incoming_distribution_available": inc_available,
            "incoming_note": inc_note,
            "warnings": warnings,
        }

    def load_prediction_drift_data(self, window_id: Optional[str] = None) -> dict[str, Any]:
        """Load prediction drift statistics prioritizing live monitoring windows."""
        warnings: list[str] = []
        sources = [
            _file_provenance(self.paths.live_monitoring_state_file, "live_monitoring_state"),
            _file_provenance(self.paths.live_predictions_file, "live_stream_predictions"),
            _file_provenance(self.paths.phase4_experiments_json, "phase4_drift_experiments"),
            _file_provenance(self.paths.model_path, "baseline_model"),
        ]
        live_states, live_warn = self._load_live_states()
        warnings.extend(live_warn)
        live_pd_exps = [
            {
                "experiment_id": f"live:{st['window_id']}",
                "title": f"[LIVE] {st['window_id']}",
                "data_source": "live_monitoring_pipeline",
                "data_mode": "LIVE",
                "prediction_drift": st.get("prediction_drift"),
            }
            for st in reversed(live_states)
            if st.get("prediction_drift") is not None
        ]

        p4_data, p4_warn = _safe_read_json(self.paths.phase4_experiments_json)
        warnings.extend(p4_warn)
        _, ref_preds, ref_probs, ref_warn = self._load_reference_artifacts()
        warnings.extend(ref_warn)

        hist_exps = [{**e, "data_mode": "HISTORICAL EXPERIMENT"} for e in (p4_data or {}).get("experiments") or []]
        experiments = live_pd_exps + hist_exps
        available_windows = [str(e.get("experiment_id", "")) for e in experiments if e.get("experiment_id")]

        selected_exp = None
        if experiments:
            selected_exp = next((e for e in experiments if str(e.get("experiment_id")) == window_id), experiments[0]) if window_id else experiments[0]

        data_source = str((selected_exp or {}).get("data_source") or "")
        use_live_stream = data_source == "live_monitoring_pipeline" or (selected_exp is None and self.paths.live_predictions_file.exists())
        stream_preds, _, _, _, stream_warn = self._load_stream_events(prefer_live=use_live_stream)
        warnings.extend(stream_warn)

        ref_counts: dict[str, int] = {}
        if ref_preds is not None:
            vals, cnts = np.unique(ref_preds, return_counts=True)
            ref_counts = {str(v): int(c) for v, c in zip(vals, cnts)}

        inc_counts: dict[str, int] = {}
        inc_probs: list[float] = []
        supports_proba = True
        proba_note = ""

        pd_rep = (selected_exp or {}).get("prediction_drift") or {}
        sample_size = int(pd_rep.get("sample_size") or len(stream_preds))

        if (not selected_exp or data_source in {"live_monitoring_pipeline", "real_phase3_preserved_stream", "real_phase3_preserved_stream_slice"}) and stream_preds:
            subset = (
                stream_preds[-sample_size:]
                if (data_source == "live_monitoring_pipeline" and sample_size > 0)
                else (stream_preds[:sample_size] if sample_size > 0 else stream_preds)
            )
            raw_p = [r.get("prediction") for r in subset if r.get("prediction") is not None]
            if raw_p:
                vals, cnts = np.unique(np.asarray(raw_p), return_counts=True)
                inc_counts = {str(v): int(c) for v, c in zip(vals, cnts)}
            raw_probs = [r.get("prediction_probability") for r in subset if r.get("prediction_probability") is not None]
            inc_probs = [float(p) for p in raw_probs]
            if not inc_probs:
                supports_proba = False
                proba_note = "The selected model or stream payload does not provide predict_proba probability outputs."
        elif selected_exp is not None:
            checks = list(pd_rep.get("checks") or [])
            cls_chk = next((c for c in checks if c.get("signal_name") == "predicted_class_distribution"), None)
            if cls_chk:
                meta = cls_chk.get("metadata") or {}
                if meta.get("incoming_counts"):
                    inc_counts = {str(k): int(v) for k, v in meta["incoming_counts"].items()}
                elif meta.get("incoming_rates"):
                    inc_counts = {str(k): int(round(float(v) * sample_size)) for k, v in meta["incoming_rates"].items()}
            prob_chk = next((c for c in checks if c.get("signal_name") == "prediction_probability_distribution"), None)
            if prob_chk and str(prob_chk.get("status")) == "skipped":
                supports_proba = False
                proba_note = str(prob_chk.get("explanation") or "Model does not provide probability outputs.")
            else:
                proba_note = (
                    "Row-level incoming prediction probabilities were not stored for this synthetic experiment window; "
                    "summary KS test metrics remain available."
                )

        if ref_probs is None:
            supports_proba = False
            proba_note = proba_note or "Reference probabilities unavailable (model does not expose predict_proba or is missing)."

        return {
            "window_id": (selected_exp or {}).get("experiment_id"),
            "data_mode": (selected_exp or {}).get("data_mode", "LIVE" if use_live_stream else "HISTORICAL EXPERIMENT"),
            "status": str(pd_rep.get("status", "unavailable" if selected_exp is None else "unknown")),
            "detected": bool(pd_rep.get("detected", False)),
            "severity": str(pd_rep.get("severity", "none")),
            "summary_score": pd_rep.get("summary_score"),
            "explanation": str(pd_rep.get("explanation", "")),
            "checks": list(pd_rep.get("checks") or []),
            "available_windows": available_windows,
            "reference_class_counts": ref_counts,
            "incoming_class_counts": inc_counts,
            "reference_probabilities": ref_probs.tolist() if ref_probs is not None else [],
            "incoming_probabilities": inc_probs,
            "supports_probabilities": supports_proba,
            "probability_note": proba_note,
            "provenance": {
                "data_sources": sources,
                "last_updated": _utc_now_iso(),
                "records_loaded": {"live_windows": len(live_pd_exps), "historical_windows": len(hist_exps), "incoming_predictions": len(stream_preds)},
                "warnings": warnings,
            },
        }

    def load_data_quality_data(self, window_id: Optional[str] = None) -> dict[str, Any]:
        """Load actual DataQualityMonitor reports and failed ingestion events (live-first)."""
        warnings: list[str] = []
        sources = [
            _file_provenance(self.paths.live_monitoring_state_file, "live_monitoring_state"),
            _file_provenance(self.paths.live_failed_events_file, "live_failed_events"),
            _file_provenance(self.paths.phase4_experiments_json, "phase4_drift_experiments"),
            _file_provenance(self.paths.stream_failed_events_file, "stream_failed_events"),
        ]
        live_states, live_warn = self._load_live_states()
        warnings.extend(live_warn)
        live_dq_exps = [
            {
                "experiment_id": f"live:{st['window_id']}",
                "data_source": "live_monitoring_pipeline",
                "data_mode": "LIVE",
                "data_quality": st.get("data_quality"),
            }
            for st in reversed(live_states)
            if st.get("data_quality") is not None
        ]

        p4_data, p4_warn = _safe_read_json(self.paths.phase4_experiments_json)
        warnings.extend(p4_warn)
        hist_exps = [{**e, "data_mode": "HISTORICAL EXPERIMENT"} for e in (p4_data or {}).get("experiments") or []]
        experiments = live_dq_exps + hist_exps
        available_windows = [str(e.get("experiment_id", "")) for e in experiments if e.get("experiment_id")]

        selected_exp = None
        if experiments:
            selected_exp = next((e for e in experiments if str(e.get("experiment_id")) == window_id), experiments[0]) if window_id else experiments[0]

        prefer_live = (selected_exp or {}).get("data_mode") == "LIVE" or (selected_exp is None and self.paths.live_predictions_file.exists())
        _, _, failed_events, _, stream_warn = self._load_stream_events(prefer_live=prefer_live)
        warnings.extend(stream_warn)

        dq = (selected_exp or {}).get("data_quality") or {}
        checks = list(dq.get("checks") or [])
        missing_by_col: dict[str, int] = {}
        unexpected_by_col: dict[str, list[Any]] = {}
        range_by_col: dict[str, Any] = {}
        invalid_details: list[dict[str, Any]] = []
        schema_errors: list[dict[str, Any]] = []
        issue_type_counts: dict[str, int] = {}

        for chk in checks:
            sname = str(chk.get("signal_name", ""))
            meta = chk.get("metadata") or {}
            if sname == "missing_values":
                missing_by_col = {str(k): int(v) for k, v in (meta.get("nonzero_missing_counts") or {}).items()}
                issue_type_counts["missing_values"] = sum(missing_by_col.values())
            elif sname == "unexpected_categories":
                unexpected_by_col = dict(meta.get("unexpected_values_by_column") or {})
                issue_type_counts["unexpected_categories"] = int(chk.get("test_statistic") or 0)
            elif sname == "numeric_range_violations":
                range_by_col = dict(meta.get("range_violations_by_column") or {})
                issue_type_counts["numeric_range_violations"] = int(chk.get("test_statistic") or 0)
            elif sname == "invalid_values":
                issue_type_counts["invalid_values"] = int(chk.get("test_statistic") or 0)
                if chk.get("detected") or meta:
                    invalid_details.append({"check": sname, "count": chk.get("test_statistic"), "metadata": meta})
            elif sname == "schema_compliance":
                schema_errors = list(meta.get("structural_errors") or []) + list(meta.get("dtype_errors") or [])
                issue_type_counts["schema_mismatches"] = len(schema_errors)

        return {
            "window_id": (selected_exp or {}).get("experiment_id"),
            "data_mode": (selected_exp or {}).get("data_mode", "LIVE" if prefer_live else "HISTORICAL EXPERIMENT"),
            "available_windows": available_windows,
            "status": str(dq.get("status", "unavailable" if selected_exp is None else "ok")),
            "detected": bool(dq.get("detected", False)),
            "severity": str(dq.get("severity", "none")),
            "sample_size": int(dq.get("sample_size", 0)),
            "explanation": str(dq.get("explanation", "")),
            "metadata": dict(dq.get("metadata") or {}),
            "checks": checks,
            "missing_by_column": missing_by_col,
            "unexpected_categories_by_column": unexpected_by_col,
            "range_violations_by_column": range_by_col,
            "invalid_details": invalid_details,
            "schema_mismatches": schema_errors,
            "issue_type_counts": issue_type_counts,
            "failed_ingestion_events": failed_events,
            "failed_ingestion_count": len(failed_events),
            "provenance": {
                "data_sources": sources,
                "last_updated": _utc_now_iso(),
                "records_loaded": {"live_windows": len(live_dq_exps), "historical_windows": len(hist_exps), "failed_events": len(failed_events)},
                "warnings": warnings,
            },
        }

    def load_performance_data(self, window_id: Optional[str] = None) -> dict[str, Any]:
        """Load matched-label model performance prioritizing live evaluation over Phase 5 snapshots."""
        warnings: list[str] = []
        sources = [
            _file_provenance(self.paths.live_monitoring_state_file, "live_monitoring_state"),
            _file_provenance(self.paths.live_labels_db, "live_sqlite_labels_db"),
            _file_provenance(self.paths.baseline_evaluation_json, "baseline_evaluation"),
            _file_provenance(self.paths.phase5_experiments_json, "phase5_label_experiments"),
        ]
        base_data, b_warn = _safe_read_json(self.paths.baseline_evaluation_json)
        p5_data, p5_warn = _safe_read_json(self.paths.phase5_experiments_json)
        live_states, live_warn = self._load_live_states()
        warnings.extend(b_warn)
        warnings.extend(p5_warn)
        warnings.extend(live_warn)

        baseline_metrics = None
        if self.selected_model_id is not None:
            eval_data, _ = _safe_read_json(self.paths.multi_model_evaluation_json)
            for m_rec in (eval_data or {}).get("models") or []:
                if m_rec.get("model_name") == self.selected_model_id:
                    baseline_metrics = m_rec.get("validation_metrics")
                    break
            if not baseline_metrics and self.selected_model_entry:
                baseline_metrics = self.selected_model_entry.get("validation_metrics")
        else:
            baseline_metrics = (p5_data or {}).get("baseline_metrics")
            if not baseline_metrics and base_data:
                selected_name = base_data.get("selected_model_name")
                for cand in base_data.get("candidates") or []:
                    if cand.get("model_name") == selected_name:
                        baseline_metrics = cand.get("validation_metrics")
                        break

        # Build live windows from live_monitoring_state.jsonl (latest first) or direct DB read
        live_windows: list[dict[str, Any]] = []
        for st in reversed(live_states):
            live_windows.append(
                {
                    "experiment_id": f"live:{st['window_id']}",
                    "title": f"[LIVE] {st['window_id']} ({st.get('replay_notice', 'Live stream')})",
                    "data_mode": "LIVE",
                    "replay_notice": st.get("replay_notice"),
                    "is_replayed_test_data": st.get("is_replayed_test_data", True),
                    "availability_report": st.get("availability_report") or {},
                    "evaluation_metrics": st.get("evaluation_metrics") or {},
                    "performance_monitor": st.get("performance_monitor") or {},
                }
            )
        if not live_windows:
            direct_live = self._evaluate_live_sqlite_directly()
            if direct_live is not None:
                live_windows.append(
                    {
                        "experiment_id": "live:sqlite_cumulative",
                        "title": "[LIVE] Direct SQLite Label Store Evaluation",
                        "data_mode": "LIVE",
                        "replay_notice": "Live SQLite label store cumulative matched evaluation.",
                        "is_replayed_test_data": True,
                        "availability_report": direct_live["availability_report"],
                        "evaluation_metrics": direct_live["evaluation_metrics"],
                        "performance_monitor": {},
                    }
                )

        hist_windows = [] if self.selected_model_id is not None else [
            {
                **exp,
                "data_mode": "HISTORICAL EXPERIMENT",
                "replay_notice": None,
                "is_replayed_test_data": False,
            }
            for exp in (p5_data or {}).get("experiments") or []
        ]
        all_windows = live_windows + hist_windows
        available_windows = [str(e.get("experiment_id", "")) for e in all_windows if e.get("experiment_id")]

        selected_exp = None
        if all_windows:
            selected_exp = next((e for e in all_windows if str(e.get("experiment_id")) == window_id), all_windows[0]) if window_id else all_windows[0]

        data_mode = str((selected_exp or {}).get("data_mode") or ("LIVE" if live_windows else "HISTORICAL EXPERIMENT"))
        avail = (selected_exp or {}).get("availability_report") or {}
        eval_met = (selected_exp or {}).get("evaluation_metrics") or {}
        perf_mon = (selected_exp or {}).get("performance_monitor") or {}

        cov_sufficient = bool(avail.get("coverage_sufficient", False))
        sufficient_samples = bool(eval_met.get("sufficient_samples", False))
        evidence_sufficient = cov_sufficient and sufficient_samples
        perf_status = (
            "INSUFFICIENT_EVIDENCE"
            if (selected_exp is not None and not evidence_sufficient)
            else str(perf_mon.get("status", "unavailable" if selected_exp is None else "ok")).upper()
        )

        # Build honest trend rows strictly scoped to LIVE (when viewing live) or HISTORICAL (when viewing historical)
        trend_source = live_windows if data_mode == "LIVE" else hist_windows
        ordered_trend_source = list(reversed(trend_source)) if data_mode == "LIVE" else trend_source
        trend_rows: list[dict[str, Any]] = []
        for exp in ordered_trend_source:
            av = exp.get("availability_report") or {}
            em = exp.get("evaluation_metrics") or {}
            if av.get("coverage_sufficient") and em.get("sufficient_samples"):
                trend_rows.append(
                    {
                        "window_id": str(exp.get("experiment_id")),
                        "accuracy": em.get("accuracy"),
                        "precision": em.get("precision"),
                        "recall": em.get("recall"),
                        "f1_score": em.get("f1_score"),
                        "roc_auc": em.get("roc_auc"),
                        "sample_count": em.get("sample_count"),
                        "coverage_pct": av.get("label_coverage_pct"),
                    }
                )

        return {
            "window_id": (selected_exp or {}).get("experiment_id"),
            "title": (selected_exp or {}).get("title"),
            "data_mode": data_mode,
            "is_replayed_test_data": bool((selected_exp or {}).get("is_replayed_test_data", False)),
            "replay_notice": (selected_exp or {}).get("replay_notice"),
            "available_windows": available_windows,
            "evidence_sufficient": evidence_sufficient,
            "status": perf_status,
            "baseline_metrics": baseline_metrics or {},
            "availability": avail,
            "evaluation_metrics": eval_met if evidence_sufficient else {
                "sample_count": eval_met.get("sample_count", 0),
                "pending_excluded_count": eval_met.get("pending_excluded_count", 0),
                "sufficient_samples": sufficient_samples,
                "min_sample_size": eval_met.get("min_sample_size", self.config.labels.min_labeled_samples),
                "class_labels": eval_met.get("class_labels", []),
            },
            "performance_monitor": perf_mon,
            "trend": trend_rows,
            "provenance": {
                "data_sources": sources,
                "last_updated": _utc_now_iso(),
                "records_loaded": {"live_windows": len(live_windows), "historical_windows": len(hist_windows), "sufficient_trend_windows": len(trend_rows)},
                "warnings": warnings,
            },
        }

    def load_label_monitoring_data(self, store_id: Optional[str] = None) -> dict[str, Any]:
        """Inspect live (`data/live/driftguard_labels.db`) and Phase 5 SQLite label stores read-only."""
        warnings: list[str] = []
        p5_data, p5_warn = _safe_read_json(self.paths.phase5_experiments_json)
        warnings.extend(p5_warn)

        experiments = [] if self.selected_model_id is not None else list((p5_data or {}).get("experiments") or [])
        store_map: dict[str, Path] = {}
        if self.paths.live_labels_db.exists():
            store_map["live_labels_db"] = self.paths.live_labels_db
        if self.selected_model_id is None and self.paths.legacy_labels_db.exists() and self.paths.legacy_labels_db != self.paths.live_labels_db:
            store_map["legacy_incoming_labels_db"] = self.paths.legacy_labels_db
        for exp in experiments:
            eid = str(exp.get("experiment_id", ""))
            dbp = Path(str(exp.get("db_path", "")))
            if not dbp.exists() and eid:
                dbp = self.paths.phase5_stores_dir / f"{eid}.db"
            if eid and dbp.exists():
                store_map[eid] = dbp

        available_stores = list(store_map.keys())
        selected_store_id = store_id if store_id in store_map else (available_stores[0] if available_stores else None)
        sources = [_file_provenance(self.paths.phase5_experiments_json, "phase5_label_experiments")]
        if selected_store_id:
            sources.append(_file_provenance(store_map[selected_store_id], f"sqlite_label_store:{selected_store_id}"))

        matched_summary: dict[str, Any] = {}
        delays: list[float] = []
        data_mode = "LIVE" if selected_store_id == "live_labels_db" else "HISTORICAL EXPERIMENT"
        if selected_store_id:
            matching_exp = next((e for e in experiments if e.get("experiment_id") == selected_store_id), None)
            if matching_exp:
                matched_summary = dict(matching_exp.get("availability_report") or {})

            conn = _connect_sqlite_readonly(store_map[selected_store_id])
            if conn is not None:
                try:
                    total_preds = int(conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0])
                    matched_cnt = int(conn.execute("SELECT COUNT(*) FROM matched_labels").fetchone()[0])
                    agg_row = conn.execute(
                        "SELECT AVG(delay_seconds) AS avg_d, MIN(delay_seconds) AS min_d, MAX(delay_seconds) AS max_d "
                        "FROM matched_labels WHERE delay_seconds IS NOT NULL"
                    ).fetchone()
                    delay_rows = conn.execute(
                        "SELECT delay_seconds FROM matched_labels WHERE delay_seconds IS NOT NULL ORDER BY rowid DESC LIMIT 2000"
                    ).fetchall()
                    delays = [float(r["delay_seconds"]) for r in delay_rows]
                    tables = {
                        r["name"]
                        for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                    }
                    audit_counts: dict[str, int] = {}
                    if "label_events_log" in tables:
                        audit_rows = conn.execute(
                            "SELECT outcome, COUNT(*) AS cnt FROM label_events_log GROUP BY outcome"
                        ).fetchall()
                        audit_counts = {str(r["outcome"]): int(r["cnt"]) for r in audit_rows}
                    if not matched_summary:
                        pending = max(0, total_preds - matched_cnt)
                        cov = (matched_cnt / total_preds) if total_preds > 0 else 0.0
                        thresh = float(self.config.alerting.min_label_coverage_for_performance)
                        matched_summary = {
                            "total_predictions": total_preds,
                            "labels_received": matched_cnt,
                            "pending_labels": pending,
                            "label_coverage_ratio": cov,
                            "label_coverage_pct": cov * 100.0,
                            "coverage_threshold": thresh,
                            "coverage_sufficient": cov >= thresh and matched_cnt > 0,
                            "duplicate_labels": audit_counts.get("duplicate", 0),
                            "invalid_labels": audit_counts.get("invalid_label", 0),
                            "unknown_event_ids": audit_counts.get("unknown_event_id", 0),
                            "average_delay_seconds": float(agg_row["avg_d"]) if (agg_row and agg_row["avg_d"] is not None) else None,
                            "median_delay_seconds": float(np.median(delays)) if delays else None,
                            "min_delay_seconds": float(agg_row["min_d"]) if (agg_row and agg_row["min_d"] is not None) else None,
                            "max_delay_seconds": float(agg_row["max_d"]) if (agg_row and agg_row["max_d"] is not None) else None,
                        }
                except Exception as exc:
                    warnings.append(f"Error inspecting SQLite label store {selected_store_id}: {exc}")
                finally:
                    conn.close()

        return {
            "store_id": selected_store_id,
            "data_mode": data_mode,
            "available_stores": available_stores,
            "availability": matched_summary,
            "delay_seconds": delays,
            "all_store_summaries": [
                {
                    "experiment_id": e.get("experiment_id"),
                    "title": e.get("title"),
                    **(e.get("availability_report") or {}),
                }
                for e in experiments
            ],
            "provenance": {
                "data_sources": sources,
                "last_updated": _utc_now_iso(),
                "records_loaded": {"stores": len(available_stores), "matched_delay_samples": len(delays)},
                "warnings": warnings,
            },
        }

    def load_alerts_and_diagnostics(
        self,
        status_filter: Optional[str] = None,
        severity_filter: Optional[str] = None,
        pipeline_filter: Optional[str] = None,
        model_filter: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> dict[str, Any]:
        """Load live SQLite alerts first, followed by historical Phase 6/7 alerts and diagnostics."""
        warnings: list[str] = []
        sources = [
            _file_provenance(self.paths.live_alerts_db, "live_sqlite_alerts"),
            _file_provenance(self.paths.phase7_experiments_json, "phase7_diagnostic_experiments"),
            _file_provenance(self.paths.phase6_experiments_json, "phase6_escalation_experiments"),
        ]

        live_alerts, live_warn = self._read_sqlite_alerts()
        warnings.extend(live_warn)

        p7_data, p7_warn = _safe_read_json(self.paths.phase7_experiments_json)
        warnings.extend(p7_warn)

        p6_data, p6_warn = _safe_read_json(self.paths.phase6_experiments_json)
        warnings.extend(p6_warn)

        alerts: list[dict[str, Any]] = list(live_alerts)
        seen_ids = {a["alert_id"] for a in alerts if a["alert_id"]}
        if self.selected_model_id is None:
            for case in (p7_data or {}).get("cases") or []:
                diag = case.get("diagnostic_report") or {}
                norm = self._normalize_alert_record(
                    diag,
                    source="phase7_diagnostic_experiments",
                    fallback_description=str(case.get("description", "")),
                )
                norm["case_id"] = case.get("case_id")
                if norm["alert_id"] not in seen_ids:
                    alerts.append(norm)
                    seen_ids.add(norm["alert_id"])

        all_pipelines = sorted({a["pipeline_id"] for a in alerts})
        all_models = sorted({a["model_id"] for a in alerts})
        all_statuses = sorted({a["status"] for a in alerts})
        all_severities = sorted({a["severity"] for a in alerts})

        start_dt = _parse_iso_dt(start_date) if start_date else None
        end_dt = _parse_iso_dt(end_date) if end_date else None

        filtered: list[dict[str, Any]] = []
        for item in alerts:
            if status_filter and status_filter != "ALL" and item["status"] != status_filter:
                continue
            if severity_filter and severity_filter != "ALL" and item["severity"] != severity_filter:
                continue
            if pipeline_filter and pipeline_filter != "ALL" and item["pipeline_id"] != pipeline_filter:
                continue
            if model_filter and model_filter != "ALL" and item["model_id"] != model_filter:
                continue
            if start_dt or end_dt:
                item_dt = _parse_iso_dt(item.get("timestamp"))
                if item_dt is None:
                    continue
                if start_dt and item_dt < start_dt:
                    continue
                if end_dt and item_dt > end_dt:
                    continue
            filtered.append(item)

        phase6_windows = [] if self.selected_model_id is not None else list((p6_data or {}).get("windows") or [])
        live_sql_alerts = [a for a in live_alerts if a.get("source") == "live_sqlite_alert_store"]
        status_distribution: dict[str, int] = {
            "NORMAL": 0,
            "WARNING": 0,
            "CRITICAL": 0,
            "INSUFFICIENT_EVIDENCE": 0,
        }
        if live_sql_alerts:
            for a in live_sql_alerts:
                st = str(a.get("status", ""))
                if st in status_distribution:
                    status_distribution[st] += 1
        elif phase6_windows:
            for w in phase6_windows:
                st = str(w.get("driftguard_status", ""))
                if st in status_distribution:
                    status_distribution[st] += 1
        else:
            for a in alerts:
                st = str(a.get("status", ""))
                if st in status_distribution:
                    status_distribution[st] += 1

        return {
            "alerts": filtered,
            "total_unfiltered_alerts": len(alerts),
            "live_alerts_count": len(live_sql_alerts),
            "data_mode": "LIVE" if live_sql_alerts else "HISTORICAL EXPERIMENT",
            "filters_meta": {
                "pipelines": all_pipelines,
                "models": all_models,
                "statuses": all_statuses,
                "severities": all_severities,
            },
            "status_distribution": status_distribution,
            "phase6_windows": phase6_windows,
            "phase6_pooled_comparison": (p6_data or {}).get("pooled_across_all_windows") or {},
            "provenance": {
                "data_sources": sources,
                "last_updated": _utc_now_iso(),
                "records_loaded": {"live_alerts": len(live_sql_alerts), "total_alerts": len(filtered), "phase6_windows": len(phase6_windows)},
                "warnings": warnings,
            },
        }

    def load_recommendations(self, alert_id: Optional[str] = None) -> dict[str, Any]:
        """Extract structured advisory-only recommendations from live or Phase 7 diagnostic reports."""
        alert_bundle = self.load_alerts_and_diagnostics()
        alerts = alert_bundle["alerts"]
        selected = next((a for a in alerts if a["alert_id"] == alert_id), alerts[0] if alerts else None)

        recs: list[dict[str, Any]] = []
        if selected and selected.get("diagnostic_report"):
            recs = list(selected["diagnostic_report"].get("recommendations") or [])

        return {
            "selected_alert": selected,
            "available_alerts": [
                {
                    "alert_id": a["alert_id"],
                    "batch_id": a["batch_id"],
                    "status": a["status"],
                    "severity": a["severity"],
                    "source": a["source"],
                }
                for a in alerts
            ],
            "recommendations": recs,
            "advisory_only": True,
            "provenance": alert_bundle["provenance"],
        }

    def load_overview(self) -> dict[str, Any]:
        """Aggregate live-first streaming, drift, label, performance, and alert KPIs."""
        warnings: list[str] = []
        is_live = self.is_live_active()
        sources = [
            _file_provenance(self.paths.live_predictions_file, "live_stream_predictions"),
            _file_provenance(self.paths.live_labels_file, "live_stream_labels"),
            _file_provenance(self.paths.live_labels_db, "live_sqlite_labels_db"),
            _file_provenance(self.paths.live_alerts_db, "live_sqlite_alerts_db"),
            _file_provenance(self.paths.live_monitoring_state_file, "live_monitoring_state"),
            _file_provenance(self.paths.stream_predictions_file, "historical_stream_predictions"),
            _file_provenance(self.paths.phase5_experiments_json, "phase5_label_experiments"),
        ]

        stream_preds, stream_labels, failed_events, stream_mode, s_warn = self._load_stream_events(
            prefer_live=is_live
        )
        warnings.extend(s_warn)

        drift_bundle = self.load_drift_data()
        pred_bundle = self.load_prediction_drift_data()
        perf_bundle = self.load_performance_data()
        alert_bundle = self.load_alerts_and_diagnostics()
        warnings.extend(drift_bundle["provenance"]["warnings"])
        warnings.extend(perf_bundle["provenance"]["warnings"])
        warnings.extend(alert_bundle["provenance"]["warnings"])

        timeline_rows: list[dict[str, Any]] = []
        for ev in stream_preds:
            ts = ev.get("processing_timestamp") or ev.get("event_timestamp")
            if ts:
                timeline_rows.append({"timestamp": ts, "status": "processed"})
        for ev in failed_events:
            ts = ev.get("failed_at") or ev.get("event_timestamp") or ev.get("timestamp")
            if ts:
                timeline_rows.append({"timestamp": ts, "status": "failed"})

        alerts_list = alert_bundle["alerts"]
        if is_live:
            latest_alert = next(
                (a for a in alerts_list if a.get("source") == "live_sqlite_alert_store"),
                None,
            )
            overview_alerts = [a for a in alerts_list if a.get("source") == "live_sqlite_alert_store"] or alerts_list
        else:
            latest_alert = next(
                (a for a in alerts_list if a.get("source") == "legacy_sqlite_alert_store"),
                next((a for a in alerts_list if a.get("batch_id") == "case_01_real_phase3_normal"), alerts_list[0] if alerts_list else None),
            )
            overview_alerts = alerts_list

        avail = perf_bundle["availability"]
        label_coverage_pct = avail.get("label_coverage_pct")
        pending_labels = avail.get("pending_labels")
        if not is_live and label_coverage_pct is None and stream_preds:
            pred_ids = {r.get("event_id") for r in stream_preds if r.get("event_id")}
            lbl_ids = {r.get("event_id") for r in stream_labels if r.get("event_id")}
            matched = len(pred_ids & lbl_ids)
            pending_labels = max(0, len(pred_ids) - matched)
            label_coverage_pct = (matched / len(pred_ids) * 100.0) if pred_ids else None

        ev_met = perf_bundle["evaluation_metrics"]
        perf_trend = list(perf_bundle.get("trend") or [])
        latest_trend = perf_trend[-1] if perf_trend else None
        prev_trend = perf_trend[-2] if len(perf_trend) >= 2 else None
        cur_acc = ev_met.get("accuracy") if perf_bundle["evidence_sufficient"] else None
        cur_f1 = ev_met.get("f1_score") if perf_bundle["evidence_sufficient"] else None
        prev_acc = prev_trend.get("accuracy") if prev_trend else None
        prev_f1 = prev_trend.get("f1_score") if prev_trend else None
        acc_delta = (
            float(cur_acc) - float(prev_acc)
            if cur_acc is not None and prev_acc is not None
            else None
        )
        f1_delta = (
            float(cur_f1) - float(prev_f1)
            if cur_f1 is not None and prev_f1 is not None
            else None
        )
        current_perf_summary: dict[str, Any] = {
            "available": perf_bundle["evidence_sufficient"],
            "status": perf_bundle["status"],
            "accuracy": cur_acc,
            "precision": ev_met.get("precision") if perf_bundle["evidence_sufficient"] else None,
            "recall": ev_met.get("recall") if perf_bundle["evidence_sufficient"] else None,
            "f1_score": cur_f1,
            "roc_auc": ev_met.get("roc_auc") if perf_bundle["evidence_sufficient"] else None,
            "previous_accuracy": prev_acc,
            "previous_f1_score": prev_f1,
            "accuracy_delta": acc_delta,
            "f1_delta": f1_delta,
            "latest_window_id": (latest_trend or {}).get("window_id") or perf_bundle.get("window_id"),
            "previous_window_id": (prev_trend or {}).get("window_id"),
        }

        successful_preds, labels_total, failed_count = self._stream_counts_cache.get(
            is_live,
            (len(stream_preds), len(stream_labels), len(failed_events)),
        )
        total_events = successful_preds + failed_count

        return {
            "selected_model_id": self.selected_model_id,
            "data_mode": "LIVE" if is_live else "HISTORICAL EXPERIMENT",
            "is_live": is_live,
            "is_replayed_test_data": perf_bundle.get("is_replayed_test_data", False),
            "replay_notice": perf_bundle.get("replay_notice"),
            "window_count": (
                sum(1 for w in (perf_bundle.get("available_windows") or []) if str(w).startswith("live:"))
                if is_live
                else len(perf_bundle.get("available_windows") or [])
            ),
            "latest_window_id": perf_bundle.get("window_id"),
            "kpis": {
                "total_events_processed": total_events,
                "successful_predictions": successful_preds,
                "failed_events": failed_count,
                "labels_received": avail.get("labels_received"),
                "current_alert_status": latest_alert["status"] if latest_alert else ("NORMAL" if is_live else "UNAVAILABLE"),
                "current_alert_severity": latest_alert["severity"] if latest_alert else "none",
                "latest_alert_status": latest_alert["status"] if latest_alert else ("NORMAL" if is_live else "UNAVAILABLE"),
                "latest_alert_severity": latest_alert["severity"] if latest_alert else "none",
                "latest_accuracy": cur_acc,
                "latest_f1_score": cur_f1,
                "accuracy_delta": acc_delta,
                "f1_delta": f1_delta,
                "data_drift_detected": bool(drift_bundle["summary"].get("fdr_drifted_count", 0) > 0),
                "data_quality_status": "ISSUE" if drift_bundle["summary"].get("data_quality_detected") else "CLEAN",
                "total_drifted_features_fdr": drift_bundle["summary"]["fdr_drifted_count"],
                "total_features_evaluated": drift_bundle["summary"]["total_features"],
                "label_coverage_pct": label_coverage_pct,
                "pending_labels": pending_labels,
                "current_performance": current_perf_summary,
            },
            "performance_trend": perf_trend,
            "event_timeline": timeline_rows,
            "prediction_comparison": {
                "reference_class_counts": pred_bundle["reference_class_counts"],
                "incoming_class_counts": pred_bundle["incoming_class_counts"],
            },
            "alert_distribution": alert_bundle["status_distribution"],
            "alert_records": overview_alerts,
            "phase6_windows": [] if is_live else alert_bundle["phase6_windows"],
            "provenance": {
                "data_sources": sources,
                "last_updated": _utc_now_iso(),
                "records_loaded": {
                    "mode": "LIVE" if is_live else stream_mode,
                    "stream_predictions": successful_preds,
                    "stream_labels": labels_total,
                    "failed_events": failed_count,
                    "alerts": len(overview_alerts),
                },
                "warnings": list(dict.fromkeys(warnings)),
            },
        }

    def load_multi_model_comparison(self) -> dict[str, Any]:
        """Load 5-model evaluation benchmarks, registry versions, and isolated monitoring trajectories."""
        warnings: list[str] = []
        sources = [
            _file_provenance(self.paths.multi_model_evaluation_json, "multi_model_evaluation"),
            _file_provenance(self.paths.models_registry_json, "models_registry"),
            _file_provenance(self.paths.multi_model_summary_json, "multi_model_monitoring_summary"),
        ]
        eval_data, ev_warn = _safe_read_json(self.paths.multi_model_evaluation_json)
        reg_data, reg_warn = _safe_read_json(self.paths.models_registry_json)
        summary_data, sum_warn = _safe_read_json(self.paths.multi_model_summary_json)
        warnings.extend(ev_warn)
        if not self.paths.models_registry_json.exists():
            warnings.extend(reg_warn)
        if self.paths.multi_model_summary_json.exists():
            warnings.extend(sum_warn)

        eval_models = list((eval_data or {}).get("models") or [])
        summary_by_name = {
            str(m.get("model_name")): m
            for m in (summary_data or {}).get("models") or []
            if m.get("model_name")
        }
        reg_models = (reg_data or {}).get("models") or {}

        rows: list[dict[str, Any]] = []
        monitoring_trends: list[dict[str, Any]] = []

        ordered_names = [str(m.get("model_name")) for m in eval_models if m.get("model_name")]
        for k in reg_models:
            if k not in ordered_names:
                ordered_names.append(k)

        eval_by_name = {str(m.get("model_name")): m for m in eval_models if m.get("model_name")}

        for m_name in ordered_names:
            ev = eval_by_name.get(m_name) or {}
            reg_entry = reg_models.get(m_name) or {}
            mon_sum = summary_by_name.get(m_name) or {}

            m_dir = self.paths.multi_model_dir / m_name
            state_file = m_dir / "monitoring_state.jsonl"
            alerts_db = m_dir / "driftguard_alerts.db"
            labels_db = m_dir / "driftguard_labels.db"

            states, _, st_warn = _safe_read_jsonl(state_file, missing_ok=True, max_tail_lines=150)
            warnings.extend(st_warn)

            alert_count = 0
            non_normal_alerts = 0
            latest_alert_status = mon_sum.get("latest_alert_status", "UNAVAILABLE")
            latest_alert_severity = mon_sum.get("latest_alert_severity", "none")
            conn_a = _connect_sqlite_readonly(alerts_db)
            if conn_a is not None:
                try:
                    tables = {
                        r["name"]
                        for r in conn_a.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                    }
                    if "alert_history" in tables:
                        agg_a = conn_a.execute(
                            "SELECT COUNT(*) AS cnt, COALESCE(SUM(CASE WHEN UPPER(status) != 'NORMAL' THEN 1 ELSE 0 END), 0) AS non_normal "
                            "FROM alert_history"
                        ).fetchone()
                        alert_count = int(agg_a["cnt"]) if agg_a else 0
                        non_normal_alerts = int(agg_a["non_normal"]) if agg_a else 0
                        latest_a = conn_a.execute(
                            "SELECT status, severity FROM alert_history ORDER BY id DESC LIMIT 1"
                        ).fetchone()
                        if latest_a and latest_alert_status == "UNAVAILABLE":
                            latest_alert_status = str(latest_a["status"]).upper()
                            latest_alert_severity = str(latest_a["severity"]).lower()
                finally:
                    conn_a.close()

            labels_matched = mon_sum.get("labels_matched")
            pending_labels = mon_sum.get("pending_labels")
            coverage_pct = mon_sum.get("label_coverage_pct")
            if labels_matched is None and labels_db.exists():
                sub_loader = DriftGuardDashboardDataLoader(
                    project_root=self.project_root,
                    config_path=self.config_path,
                    selected_model_id=m_name,
                )
                direct = sub_loader._evaluate_live_sqlite_directly()
                if direct:
                    av = direct["availability_report"]
                    labels_matched = av.get("labels_received")
                    pending_labels = av.get("pending_labels")
                    coverage_pct = av.get("label_coverage_pct")

            latest_state = states[-1] if states else None
            dd_latest = (latest_state or {}).get("data_drift") or {}
            pd_latest = (latest_state or {}).get("prediction_drift") or {}
            dq_latest = (latest_state or {}).get("data_quality") or {}
            pm_latest = (latest_state or {}).get("performance_monitor") or {}
            ev_latest = (latest_state or {}).get("evaluation_metrics") or {}
            av_latest = (latest_state or {}).get("availability_report") or {}

            live_suff = bool(
                mon_sum.get("evidence_sufficient")
                if "evidence_sufficient" in mon_sum
                else (av_latest.get("coverage_sufficient") and ev_latest.get("sufficient_samples"))
            )

            display_name = str(ev.get("display_name") or reg_entry.get("display_name") or m_name)
            total_windows_est = int(mon_sum.get("windows_evaluated") or len(states))
            start_win_idx = max(1, total_windows_est - len(states) + 1)
            for idx, st in enumerate(states, start=start_win_idx):
                av_s = st.get("availability_report") or {}
                ev_s = st.get("evaluation_metrics") or {}
                dd_s = st.get("data_drift") or {}
                pd_s = st.get("prediction_drift") or {}
                al_s = st.get("alert") or {}
                suff_s = bool(av_s.get("coverage_sufficient") and ev_s.get("sufficient_samples"))
                monitoring_trends.append(
                    {
                        "model_name": m_name,
                        "display_name": display_name,
                        "window_index": idx,
                        "window_id": str(st.get("window_id", f"window_{idx}")),
                        "accuracy": ev_s.get("accuracy") if suff_s else None,
                        "precision": ev_s.get("precision") if suff_s else None,
                        "recall": ev_s.get("recall") if suff_s else None,
                        "f1_score": ev_s.get("f1_score") if suff_s else None,
                        "roc_auc": ev_s.get("roc_auc") if suff_s else None,
                        "label_coverage_pct": av_s.get("label_coverage_pct"),
                        "labels_matched": av_s.get("labels_received", 0),
                        "pending_labels": av_s.get("pending_labels", 0),
                        "prediction_drift_score": pd_s.get("summary_score"),
                        "data_drift_ratio": dd_s.get("drift_ratio"),
                        "alert_status": str(al_s.get("status", "UNAVAILABLE")).upper(),
                        "transition": al_s.get("transition"),
                        "false_alarm_avoided": bool((al_s.get("metadata") or {}).get("false_alarm_avoided", False)),
                        "is_drift_injected": bool((st.get("drift_ground_truth") or {}).get("is_drift_injected", False)),
                        "labels_released_in_window": int((st.get("label_queue") or {}).get("due_released_in_window", 0)),
                    }
                )

            val_m = ev.get("validation_metrics") or reg_entry.get("validation_metrics") or {}
            test_m = ev.get("test_metrics") or reg_entry.get("test_metrics") or {}
            eff = ev.get("efficiency") or reg_entry.get("efficiency") or {}

            rows.append(
                {
                    "model_name": m_name,
                    "display_name": display_name,
                    "version": str(ev.get("version") or reg_entry.get("latest_version") or "v1"),
                    "adapter_type": str(ev.get("adapter_type") or reg_entry.get("adapter_type") or "sklearn"),
                    "estimator_class": str(ev.get("estimator_class") or reg_entry.get("estimator_class") or ""),
                    "preprocessing_strategy": ev.get("preprocessing_strategy") or reg_entry.get("preprocessing_strategy", ""),
                    "tuning_method": ev.get("tuning_method") or reg_entry.get("tuning_method", ""),
                    "best_cv_score": ev.get("best_cv_score"),
                    "best_hyperparameters": ev.get("best_hyperparameters") or reg_entry.get("best_hyperparameters") or {},
                    "is_best_validation_model": bool(
                        ev.get("is_best_validation_model")
                        or (m_name == (eval_data or {}).get("best_validation_model_name"))
                    ),
                    "validation_metrics": val_m,
                    "test_metrics": test_m,
                    "efficiency": eff,
                    "monitoring": {
                        "active": bool(states or mon_sum),
                        "windows_evaluated": mon_sum.get("windows_evaluated", len(states)),
                        "total_predictions_persisted": mon_sum.get("total_predictions_persisted", 0),
                        "labels_matched": labels_matched if labels_matched is not None else 0,
                        "pending_labels": pending_labels if pending_labels is not None else 0,
                        "label_coverage_pct": coverage_pct,
                        "evidence_sufficient": live_suff,
                        "live_accuracy": mon_sum.get("accuracy") if live_suff else (ev_latest.get("accuracy") if live_suff else None),
                        "live_f1_score": mon_sum.get("f1_score") if live_suff else (ev_latest.get("f1_score") if live_suff else None),
                        "live_roc_auc": mon_sum.get("roc_auc") if live_suff else (ev_latest.get("roc_auc") if live_suff else None),
                        "data_drift_detected": bool(mon_sum.get("data_drift_detected", dd_latest.get("detected", False))),
                        "prediction_drift_detected": bool(mon_sum.get("prediction_drift_detected", pd_latest.get("detected", False))),
                        "prediction_drift_score": mon_sum.get("prediction_drift_score", pd_latest.get("summary_score")),
                        "data_quality_detected": bool(mon_sum.get("data_quality_detected", dq_latest.get("detected", False))),
                        "performance_status": pm_latest.get("status", "ok" if live_suff else "insufficient_evidence"),
                        "latest_alert_status": latest_alert_status,
                        "latest_alert_severity": latest_alert_severity,
                        "total_alerts": alert_count,
                        "non_normal_alerts": non_normal_alerts,
                    },
                }
            )

        return {
            "available": bool(rows),
            "created_at": (eval_data or {}).get("created_at"),
            "cv_folds": (eval_data or {}).get("cv_folds"),
            "selection_metric": (eval_data or {}).get("selection_metric", "roc_auc"),
            "split_metadata": (eval_data or {}).get("split_metadata") or {},
            "best_validation_model_name": (eval_data or {}).get("best_validation_model_name"),
            "monitoring_updated_at": (summary_data or {}).get("updated_at"),
            "monitoring_is_replayed_test_data": (summary_data or {}).get("is_replayed_test_data", True),
            "models": rows,
            "monitoring_trends": monitoring_trends,
            "provenance": {
                "data_sources": sources,
                "last_updated": _utc_now_iso(),
                "records_loaded": {
                    "registered_models": len(rows),
                    "monitoring_window_rows": len(monitoring_trends),
                },
                "warnings": list(dict.fromkeys(warnings)),
            },
        }

    def load_cross_model_drift_comparison(self) -> dict[str, Any]:
        """Read-only loader for controlled Cross-Model Drift Impact Comparison results."""
        sources = [_file_provenance(self.paths.cross_model_drift_json, "cross_model_drift_comparison")]
        data, warnings = _safe_read_json(self.paths.cross_model_drift_json)
        if not data:
            return {
                "available": False,
                "summary": {},
                "models": [],
                "window_trends": [],
                "experiment_config": {},
                "thresholds": {},
                "provenance": {
                    "data_sources": sources,
                    "last_updated": _utc_now_iso(),
                    "records_loaded": {"models": 0, "window_rows": 0},
                    "warnings": list(dict.fromkeys(warnings)),
                },
            }

        raw_models = list(data.get("models") or [])
        window_trends = list(data.get("window_trends") or [])
        thresholds = data.get("thresholds") or {}
        deg_thresh = float(thresholds.get("performance_drop_threshold", self.config.monitoring.performance_drop_threshold))
        min_samples = int(thresholds.get("min_labeled_samples", self.config.alerting.min_labeled_samples_for_performance))
        min_cov = float(thresholds.get("min_label_coverage", self.config.alerting.min_label_coverage_for_performance))

        models: list[dict[str, Any]] = []
        for m in raw_models:
            m_copy = dict(m)
            pre = dict(m_copy.get("pre_drift") or {})
            post = dict(m_copy.get("post_drift") or {})
            if not pre.get("evidence_sufficient"):
                pre["evaluation_status"] = "INSUFFICIENT_EVIDENCE"
            if not post.get("evidence_sufficient"):
                post["evaluation_status"] = "INSUFFICIENT_EVIDENCE"
            m_copy["pre_drift"] = pre
            m_copy["post_drift"] = post

            base_f1 = (m_copy.get("baseline_metrics") or {}).get("f1_score")
            post_f1 = (post.get("metrics") or {}).get("f1_score")
            prev_deg = dict(m_copy.get("degradation") or {})
            normalized_deg = compute_f1_drift_impact(
                baseline_f1=base_f1,
                post_drift_f1=post_f1,
                sufficient=bool(post.get("evidence_sufficient")),
                degradation_threshold=deg_thresh,
            )
            if "pre_to_post_f1_drop" in prev_deg:
                normalized_deg["pre_to_post_f1_drop"] = prev_deg["pre_to_post_f1_drop"]
            m_copy["degradation"] = normalized_deg
            models.append(m_copy)

        summary = summarize_cross_model_drift_impact(
            model_results=models,
            degradation_threshold=deg_thresh,
            min_samples=min_samples,
            min_coverage=min_cov,
        )
        return {
            "available": bool(models),
            "run_id": data.get("run_id"),
            "created_at": data.get("created_at"),
            "dataset_name": data.get("dataset_name"),
            "random_state": data.get("random_state"),
            "total_windows": data.get("total_windows"),
            "total_stream_records": data.get("total_stream_records"),
            "pre_drift_windows": data.get("pre_drift_windows"),
            "post_drift_windows": data.get("post_drift_windows"),
            "experiment_config": data.get("experiment_config") or {},
            "thresholds": thresholds,
            "summary": summary,
            "models": models,
            "window_trends": window_trends,
            "provenance": {
                "data_sources": sources,
                "last_updated": _utc_now_iso(),
                "records_loaded": {
                    "models": len(models),
                    "window_rows": len(window_trends),
                },
                "warnings": list(dict.fromkeys(warnings)),
            },
        }


def reset_live_monitoring_data(
    project_root: Path = PROJECT_ROOT,
    config_path: Path = Path("configs/default_config.json"),
    wait_seconds: float = 2.0,
) -> dict[str, Any]:
    """Reset accumulated live (`data/live/` & `data/multi_model/`) monitoring logs & SQLite stores safely.

    Preserves reference splits, historical Phase 2-7 artifacts, trained model weights,
    and saved cross-model drift experiments untouched. If a background continuous stream holds
    Windows SQLite file locks, writes `.reset_requested` sentinels so the running runner closes
    handles and resets cleanly on its next step.
    """
    import time as _time

    _, paths = resolve_dashboard_paths(project_root=Path(project_root), config_path=config_path)
    deleted_files = 0
    freed_bytes = 0
    locked_dirs: set[Path] = set()

    def _try_remove_tree_files(root_dir: Path, sentinel_dir: Path) -> None:
        nonlocal deleted_files, freed_bytes
        if not root_dir.exists():
            return
        for item in sorted(root_dir.rglob("*"), reverse=True):
            if not item.is_file() or item.name == ".gitkeep" or item.name == ".reset_requested":
                continue
            try:
                sz = item.stat().st_size
                item.unlink()
                deleted_files += 1
                freed_bytes += sz
            except OSError:
                locked_dirs.add(sentinel_dir)

    _try_remove_tree_files(paths.live_data_dir, paths.live_data_dir)
    _try_remove_tree_files(paths.multi_model_dir, paths.multi_model_dir)

    pending_sentinels: list[Path] = []
    for locked_dir in sorted(locked_dirs):
        try:
            locked_dir.mkdir(parents=True, exist_ok=True)
            sentinel = locked_dir / ".reset_requested"
            sentinel.write_text(_utc_now_iso(), encoding="utf-8")
            pending_sentinels.append(sentinel)
        except OSError:
            pass

    if pending_sentinels and wait_seconds > 0:
        deadline = _time.monotonic() + float(wait_seconds)
        while _time.monotonic() < deadline:
            if all(not s.exists() for s in pending_sentinels):
                break
            _time.sleep(0.15)

    still_pending = [str(s.parent) for s in pending_sentinels if s.exists()]
    return {
        "deleted_files": deleted_files,
        "freed_mb": round(freed_bytes / (1024 * 1024), 2),
        "scheduled_reset_dirs": still_pending,
        "immediate_complete": len(still_pending) == 0,
    }
