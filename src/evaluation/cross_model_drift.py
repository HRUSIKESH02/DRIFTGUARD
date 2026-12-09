"""Controlled Cross-Model Drift Impact Comparison experiment engine.

Evaluates how the exact same input data drift affects every registered model
independently under identical reference data, incoming held-out windows,
drift injection, and synchronized delayed ground-truth labels.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import shutil
import time
from typing import TYPE_CHECKING, Any, Optional
import uuid

import numpy as np
import pandas as pd

from ..adapters import create_adapter
from ..core.config import DriftGuardConfig
from ..core.exceptions import DriftGuardError
from ..core.logger import get_logger
from ..data.telco_loader import TelcoChurnDataLoader, build_telco_churn_schema
from ..evaluation.metrics import ClassificationMetrics, evaluate_binary_classification
from ..training.preprocessing import prepare_telco_features_and_target
from ..training.splitter import stratified_train_val_test_split

if TYPE_CHECKING:
    from ..streaming.event_schema import StreamEvent

logger = get_logger("evaluation.cross_model_drift")


@dataclass(slots=True)
class CrossModelDriftExperimentConfig:
    """Configuration for a controlled cross-model drift impact comparison."""

    chunk_size: int = 200
    drift_type: str = "sudden"  # "sudden" | "gradual" | "none"
    drift_start_window: int = 3
    drifted_feature: str = "MonthlyCharges"
    drift_magnitude: float = 2.0
    label_availability_rate: float = 0.85
    label_delay_windows: int = 1
    out_of_order_labels: bool = False
    max_records: Optional[int] = None

    def __post_init__(self) -> None:
        self.drift_type = str(self.drift_type).strip().lower()
        if self.drift_type not in {"none", "sudden", "gradual"}:
            raise ValueError("drift_type must be 'none', 'sudden', or 'gradual'.")
        if self.chunk_size < 30:
            raise ValueError("chunk_size must be >= 30.")
        if self.drift_start_window < 1:
            raise ValueError("drift_start_window must be >= 1.")
        if self.drift_magnitude < 0.1:
            raise ValueError("drift_magnitude must be >= 0.1.")
        if not 0.0 <= float(self.label_availability_rate) <= 1.0:
            raise ValueError("label_availability_rate must be in [0.0, 1.0].")
        if self.label_delay_windows < 0:
            raise ValueError("label_delay_windows must be >= 0.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _clear_directory(path: Path) -> None:
    if not path.exists():
        return
    for item in path.iterdir():
        if item.is_file():
            try:
                item.unlink()
            except OSError:
                pass
        elif item.is_dir():
            shutil.rmtree(item, ignore_errors=True)


def _extract_dd_stats(dd_dict: dict[str, Any], target_feature: str) -> dict[str, Any]:
    """Extract max PSI, min KS p-value, and target-feature stats from a DetectorReport dict."""
    meta = dd_dict.get("metadata") or {}
    checks = dd_dict.get("checks") or dd_dict.get("feature_checks") or []
    ks_p_vals = [
        float(c["p_value"])
        for c in checks
        if c.get("p_value") is not None
        and "ks" in str(c.get("statistical_method") or c.get("test_name") or "").lower()
    ]
    all_p_vals = [float(c["p_value"]) for c in checks if c.get("p_value") is not None]
    psi_vals = [
        float((c.get("metadata") or {}).get("psi"))
        for c in checks
        if (c.get("metadata") or {}).get("psi") is not None
    ]
    target_check = next(
        (
            c
            for c in checks
            if str(c.get("signal_name") or c.get("feature_name") or "") == target_feature
        ),
        None,
    )
    drifted_list = list(meta.get("drifted_features") or dd_dict.get("drifted_features") or [])
    min_ks = (
        min(ks_p_vals)
        if ks_p_vals
        else (
            float(meta["min_p_value"])
            if meta.get("min_p_value") is not None
            else (min(all_p_vals) if all_p_vals else None)
        )
    )
    return {
        "max_psi": float(meta.get("max_psi")) if meta.get("max_psi") is not None else (max(psi_vals) if psi_vals else None),
        "min_ks_p_value": min_ks,
        "drifted_feature_psi": (
            float((target_check.get("metadata") or {}).get("psi"))
            if target_check and (target_check.get("metadata") or {}).get("psi") is not None
            else None
        ),
        "drifted_feature_p_value": (
            float(target_check.get("p_value"))
            if target_check and target_check.get("p_value") is not None
            else None
        ),
        "drifted_features_count": int(len(drifted_list)),
        "drifted_features": drifted_list,
    }


def _evaluate_phase_subset(
    matched_records: list[dict[str, Any]],
    total_phase_predictions: int,
    min_samples: int,
    min_coverage: float,
) -> dict[str, Any]:
    """Evaluate classification metrics strictly when phase matched labels meet reliability gates."""
    matched_count = len(matched_records)
    coverage_ratio = float(matched_count / total_phase_predictions) if total_phase_predictions > 0 else 0.0
    coverage_pct = round(coverage_ratio * 100.0, 2)
    sufficient = bool(
        total_phase_predictions > 0
        and matched_count >= min_samples
        and coverage_ratio >= min_coverage
    )
    if not sufficient:
        return {
            "status": "INSUFFICIENT_EVIDENCE",
            "sufficient": False,
            "total_predictions": int(total_phase_predictions),
            "matched_labels": int(matched_count),
            "pending_labels": int(max(0, total_phase_predictions - matched_count)),
            "coverage_pct": coverage_pct,
            "metrics": None,
        }

    y_true = [int(r.encoded_label) for r in matched_records]
    y_pred = [int(r.prediction) for r in matched_records]
    probs_raw = [r.prediction_probability for r in matched_records]
    y_proba = (
        [float(p) for p in probs_raw]
        if all(p is not None for p in probs_raw)
        else None
    )
    cls_met = evaluate_binary_classification(y_true=y_true, y_pred=y_pred, y_proba=y_proba)
    return {
        "status": "EVALUATED",
        "sufficient": True,
        "total_predictions": int(total_phase_predictions),
        "matched_labels": int(matched_count),
        "pending_labels": int(max(0, total_phase_predictions - matched_count)),
        "coverage_pct": coverage_pct,
        "metrics": cls_met.to_dict(),
    }


def compute_f1_drift_impact(
    baseline_f1: Optional[float],
    post_drift_f1: Optional[float],
    sufficient: bool = True,
    degradation_threshold: float = 0.05,
) -> dict[str, Any]:
    """Compute consistent F1 Change and F1 Degradation (%) metrics for cross-model drift evaluation.

    Formulas:
        F1 Change = Post-drift F1 - Baseline F1
        F1 Degradation (%) = ((Baseline F1 - Post-drift F1) / Baseline F1) * 100
    Positive degradation percentage means performance became worse; negative means improved.
    """
    base_val: Optional[float] = None
    if baseline_f1 is not None and np.isfinite(float(baseline_f1)):
        base_val = round(float(baseline_f1), 6)

    post_val: Optional[float] = None
    if post_drift_f1 is not None and np.isfinite(float(post_drift_f1)):
        post_val = round(float(post_drift_f1), 6)

    can_compute = bool(
        sufficient
        and baseline_f1 is not None
        and post_drift_f1 is not None
        and np.isfinite(float(baseline_f1))
        and np.isfinite(float(post_drift_f1))
        and float(baseline_f1) > 0.0
    )
    if not can_compute:
        return {
            "status": "INSUFFICIENT_EVIDENCE",
            "formula": "F1 Change = Post-drift F1 - Baseline F1; Degradation (%) = ((Baseline F1 - Post-drift F1) / Baseline F1) * 100",
            "baseline_f1": base_val,
            "post_drift_f1": None,
            "f1_change": None,
            "f1_degradation": None,
            "performance_degradation_pct": None,
            "outcome": "INSUFFICIENT_EVIDENCE",
            "model_specific_degradation_detected": False,
        }

    b_raw = float(baseline_f1)
    p_raw = float(post_drift_f1)
    f1_change = round(p_raw - b_raw, 6)
    f1_degradation = round(b_raw - p_raw, 6)
    degradation_pct = round(((b_raw - p_raw) / b_raw) * 100.0, 4)

    if degradation_pct > 0.0:
        outcome = "DEGRADED"
    elif degradation_pct < 0.0:
        outcome = "IMPROVED"
    else:
        outcome = "UNCHANGED"

    return {
        "status": "EVALUATED",
        "formula": "F1 Change = Post-drift F1 - Baseline F1; Degradation (%) = ((Baseline F1 - Post-drift F1) / Baseline F1) * 100",
        "baseline_f1": round(b_raw, 6),
        "post_drift_f1": round(p_raw, 6),
        "f1_change": f1_change,
        "f1_degradation": f1_degradation,
        "performance_degradation_pct": degradation_pct,
        "outcome": outcome,
        "model_specific_degradation_detected": bool((b_raw - p_raw) >= float(degradation_threshold)),
    }


def _summary_entry_for_model(m: dict[str, Any]) -> dict[str, Any]:
    deg = m.get("degradation") or {}
    post = m.get("post_drift") or {}
    return {
        "model_name": m["model_name"],
        "display_name": m.get("display_name") or m["model_name"],
        "f1_change": deg.get("f1_change"),
        "f1_degradation": deg.get("f1_degradation"),
        "performance_degradation_pct": deg.get("performance_degradation_pct"),
        "baseline_f1": deg.get("baseline_f1"),
        "post_drift_f1": deg.get("post_drift_f1"),
        "matched_labels": post.get("matched_labels"),
        "outcome": deg.get("outcome"),
    }


def summarize_cross_model_drift_impact(
    model_results: list[dict[str, Any]],
    degradation_threshold: float = 0.05,
    min_samples: int = 30,
    min_coverage: float = 0.2,
) -> dict[str, Any]:
    """Rank models by actual F1 degradation percentage without hardcoded model names.

    - Most affected model: largest positive F1 degradation percentage.
    - Least affected model: smallest positive F1 degradation percentage among models
      that actually experienced degradation (> 0%).
    - Improved models (degradation % < 0) are tracked separately and never mixed up as degraded.
    - Returns INSUFFICIENT_EVIDENCE when post-drift performance cannot be reliably computed.
    """
    shared_drift_models = [
        m["model_name"]
        for m in model_results
        if bool((m.get("post_drift") or {}).get("data_drift_detected"))
    ]
    evaluated_models = [
        m
        for m in model_results
        if bool((m.get("post_drift") or {}).get("evidence_sufficient"))
        and (m.get("degradation") or {}).get("performance_degradation_pct") is not None
    ]
    insufficient_models = [
        m["model_name"] for m in model_results if m not in evaluated_models
    ]

    if not evaluated_models:
        return {
            "impact_status": "INSUFFICIENT_EVIDENCE",
            "degradation_threshold": float(degradation_threshold),
            "most_affected_model": None,
            "least_affected_model": None,
            "most_improved_model": None,
            "shared_data_drift_models": shared_drift_models,
            "degraded_models": [],
            "improved_models": [],
            "unchanged_models": [],
            "model_specific_degradation_models": [],
            "drift_resilient_models": [],
            "insufficient_evidence_models": insufficient_models,
            "ranking_by_f1_degradation": [],
            "pending_reason": (
                "Post-drift ground-truth labels are unavailable or below reliability thresholds "
                f"(min_samples={min_samples}, min_coverage={min_coverage * 100:.0f}%). "
                "Showing INSUFFICIENT_EVIDENCE instead of inferring performance from confidence scores."
            ),
        }

    # Sort descending by percentage F1 degradation (positive = worse, negative = improved)
    ranked_desc = sorted(
        evaluated_models,
        key=lambda m: (
            float((m.get("degradation") or {})["performance_degradation_pct"]),
            float((m.get("degradation") or {}).get("f1_degradation") or 0.0),
        ),
        reverse=True,
    )
    degraded_positive = [
        m
        for m in ranked_desc
        if float((m.get("degradation") or {})["performance_degradation_pct"]) > 0.0
    ]
    improved_list = sorted(
        [
            m
            for m in evaluated_models
            if float((m.get("degradation") or {})["performance_degradation_pct"]) < 0.0
        ],
        key=lambda m: float((m.get("degradation") or {})["performance_degradation_pct"]),
    )
    unchanged_list = [
        m
        for m in evaluated_models
        if float((m.get("degradation") or {})["performance_degradation_pct"]) == 0.0
    ]

    most_affected = _summary_entry_for_model(degraded_positive[0]) if degraded_positive else _summary_entry_for_model(ranked_desc[0])
    # Least affected across evaluated models (preferring smallest positive degradation when >=2 models degraded;
    # otherwise showing the most drift-resilient model so Most and Least Affected never collapse onto one name)
    if len(degraded_positive) >= 2:
        least_affected = _summary_entry_for_model(degraded_positive[-1])
    else:
        least_affected = _summary_entry_for_model(ranked_desc[-1])
    least_degraded_only = _summary_entry_for_model(degraded_positive[-1]) if degraded_positive else None
    most_improved = _summary_entry_for_model(improved_list[0]) if improved_list else None

    significant_degraded = [
        m["model_name"]
        for m in evaluated_models
        if bool((m.get("degradation") or {}).get("model_specific_degradation_detected"))
    ]
    resilient_models = [
        m["model_name"]
        for m in evaluated_models
        if bool((m.get("post_drift") or {}).get("data_drift_detected"))
        and not bool((m.get("degradation") or {}).get("model_specific_degradation_detected"))
    ]

    return {
        "impact_status": "EVALUATED",
        "degradation_threshold": float(degradation_threshold),
        "most_affected_model": most_affected,
        "least_affected_model": least_affected,
        "least_degraded_model": least_degraded_only,
        "most_improved_model": most_improved,
        "shared_data_drift_models": shared_drift_models,
        "degraded_models": [m["model_name"] for m in degraded_positive],
        "improved_models": [m["model_name"] for m in improved_list],
        "unchanged_models": [m["model_name"] for m in unchanged_list],
        "model_specific_degradation_models": significant_degraded,
        "drift_resilient_models": resilient_models,
        "insufficient_evidence_models": insufficient_models,
        "ranking_by_f1_degradation": [
            {
                "rank": idx,
                **_summary_entry_for_model(m),
            }
            for idx, m in enumerate(ranked_desc, start=1)
        ],
    }


class CrossModelDriftExperiment:
    """Runs an identical drifted stream across all registered models for fair impact comparison."""

    def __init__(
        self,
        config: DriftGuardConfig,
        experiment_config: Optional[CrossModelDriftExperimentConfig] = None,
        registry_path: Optional[Path] = None,
        output_dir: Optional[Path] = None,
        report_path: Optional[Path] = None,
        pipeline_id: str = "cross_model_drift_experiment",
    ) -> None:
        self.config = config
        self.exp_config = experiment_config or CrossModelDriftExperimentConfig(
            chunk_size=int(config.simulation.default_chunk_size),
            drift_type=str(config.simulation.default_drift_type),
            drift_start_window=int(config.simulation.default_drift_start_window),
            drifted_feature=str(config.simulation.default_drifted_feature),
            drift_magnitude=float(config.simulation.default_drift_magnitude),
            label_availability_rate=0.85,
            label_delay_windows=1,
            out_of_order_labels=False,
        )
        self.pipeline_id = pipeline_id
        self.run_id = uuid.uuid4().hex[:8]
        self.seed = int(config.training.random_state)

        self.registry_path = Path(
            registry_path
            if registry_path is not None
            else Path(config.paths.models_dir) / "registry" / "registry.json"
        )
        if not self.registry_path.exists():
            raise DriftGuardError(
                f"Model registry not found at '{self.registry_path}'. Train all models first."
            )

        self.output_dir = Path(
            output_dir
            if output_dir is not None
            else Path(config.project_root) / "data" / "cross_model_drift"
        )
        self.report_path = Path(
            report_path
            if report_path is not None
            else Path(config.paths.experiments_dir) / "cross_model_drift_comparison.json"
        )

    def _prepare_shared_stream(
        self,
    ) -> tuple[pd.DataFrame, list[tuple[int, list[StreamEvent], dict[str, Any], dict[int, list[dict[str, Any]]]]]]:
        """Build identical reference DataFrame, drifted StreamEvents, and shared delayed label schedule."""
        from ..streaming.event_schema import ProcessedStreamEvent, StreamEvent, utc_now_iso
        from ..streaming.simulation_engine import DriftInjectionConfig, DriftInjector, LabelQueue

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
        held_out_df = full_df.loc[split.X_test.index].copy().reset_index(drop=True)
        if self.exp_config.max_records is not None and int(self.exp_config.max_records) > 0:
            held_out_df = held_out_df.iloc[: int(self.exp_config.max_records)].copy().reset_index(drop=True)

        chunks: list[pd.DataFrame] = []
        n_rows = len(held_out_df)
        for start in range(0, n_rows, self.exp_config.chunk_size):
            end = min(start + self.exp_config.chunk_size, n_rows)
            chunk = held_out_df.iloc[start:end].copy()
            if len(chunks) > 0 and len(chunk) < self.config.monitoring.min_sample_size:
                break
            chunks.append(chunk)
        total_windows = max(1, len(chunks))

        injector = DriftInjector(
            config=DriftInjectionConfig(
                drift_type=self.exp_config.drift_type,
                drift_start_window=self.exp_config.drift_start_window,
                drifted_feature=self.exp_config.drifted_feature,
                drift_magnitude=self.exp_config.drift_magnitude,
            ),
            total_windows=total_windows,
            reference_df=reference_df,
            seed=self.seed,
        )

        # ONE shared label queue so every model receives the exact same labeled event IDs
        shared_queue = LabelQueue(
            delay_windows=self.exp_config.label_delay_windows,
            availability_rate=self.exp_config.label_availability_rate,
            out_of_order=self.exp_config.out_of_order_labels,
            seed=self.seed,
        )

        target_col = self.config.data.target_column
        id_col = self.config.data.id_column or "customerID"
        windows_spec: list[
            tuple[int, list[StreamEvent], dict[str, Any], dict[int, list[dict[str, Any]]]]
        ] = []

        # Pre-generate all drifted window batches and shared label release schedule
        window_releases: dict[int, list[dict[str, Any]]] = {}
        raw_batches_meta: list[tuple[int, list[StreamEvent], dict[str, Any]]] = []
        for win_idx, chunk_df in enumerate(chunks, start=1):
            drifted_df, drift_gt = injector.inject(chunk_df, win_idx)
            now_iso = utc_now_iso()
            events_batch: list[StreamEvent] = []
            dummy_processed = []
            labels_map: dict[str, Any] = {}

            for pos, (_, row) in enumerate(drifted_df.iterrows()):
                payload = {
                    col: (None if pd.isna(row[col]) else row[col])
                    for col in drifted_df.columns
                }
                orig_id = str(payload.get(id_col) or f"row_{pos}")
                ev_id = f"cmdrift_{self.run_id}_w{win_idx:04d}_{pos:04d}_{orig_id}"
                raw_label = payload.pop(target_col, None)
                if isinstance(raw_label, str):
                    lbl_bin: Optional[int] = 1 if raw_label.strip().lower() in {"yes", "1", "true"} else 0
                elif raw_label is not None:
                    lbl_bin = int(raw_label)
                else:
                    lbl_bin = None

                events_batch.append(
                    StreamEvent(
                        event_id=ev_id,
                        event_timestamp=now_iso,
                        features=payload,
                        ground_truth_label=lbl_bin,
                        source_index=pos,
                    )
                )
                if lbl_bin is not None:
                    from ..streaming.event_schema import ProcessedStreamEvent

                    labels_map[ev_id] = lbl_bin
                    dummy_processed.append(
                        ProcessedStreamEvent(
                            event_id=ev_id,
                            event_timestamp=now_iso,
                            customer_features={},
                            prediction=0,
                            prediction_probability=0.5,
                            processing_timestamp=now_iso,
                            model_name="shared_schedule",
                            adapter_type="shared",
                        )
                    )

            shared_queue.enqueue_window(win_idx, dummy_processed, labels_map)
            window_releases[win_idx] = shared_queue.pop_due(current_window=win_idx)
            raw_batches_meta.append((win_idx, events_batch, drift_gt))

        for win_idx, events_batch, drift_gt in raw_batches_meta:
            windows_spec.append((win_idx, events_batch, drift_gt, window_releases))

        return reference_df, windows_spec

    def run(self, save_report: bool = True) -> dict[str, Any]:
        """Execute the controlled experiment identically across all registered models."""
        from ..alerts import AlertEscalationEngine, AlertHistoryStore
        from ..labels import (
            DelayedLabelPerformanceEvaluator,
            PerformanceMonitor,
            SQLiteLabelStore,
            StoredPredictionRecord,
        )
        from ..monitoring import DataDriftDetector, DataQualityMonitor, PredictionDriftDetector
        from ..streaming.consumer import StreamingConsumer
        from ..streaming.event_schema import BatchProcessingResult, utc_now_iso
        from ..streaming.simulation_engine import _prepare_model_features
        from ..streaming.stream_config import StreamConfig

        reg_data = json.loads(self.registry_path.read_text(encoding="utf-8"))
        models_map: dict[str, Any] = dict(reg_data.get("models") or {})
        if not models_map:
            raise DriftGuardError(f"Registry '{self.registry_path}' contains no trained models.")

        reference_df, windows_spec = self._prepare_shared_stream()
        total_windows = len(windows_spec)
        window_releases = windows_spec[0][3] if windows_spec else {}

        incoming_schema = build_telco_churn_schema(
            require_target=False,
            allow_missing_total_charges=self.config.data.allow_missing_total_charges,
        )

        self.output_dir.mkdir(parents=True, exist_ok=True)
        model_results: list[dict[str, Any]] = []
        all_window_rows: list[dict[str, Any]] = []

        min_samples = int(self.config.alerting.min_labeled_samples_for_performance)
        min_cov = float(self.config.alerting.min_label_coverage_for_performance)
        perf_drop_thresh = float(self.config.monitoring.performance_drop_threshold)

        for model_key, info in models_map.items():
            model_dir = self.output_dir / model_key
            _clear_directory(model_dir)
            model_dir.mkdir(parents=True, exist_ok=True)

            preds_file = model_dir / "stream_predictions.jsonl"
            labels_file = model_dir / "stream_labels.jsonl"
            failed_file = model_dir / "stream_failed_events.jsonl"
            state_file = model_dir / "monitoring_state.jsonl"
            labels_db = model_dir / "driftguard_labels.db"
            alerts_db = model_dir / "driftguard_alerts.db"

            adapter_type = str(info["adapter_type"])
            display_name = str(info.get("display_name", model_key))
            version = str(info.get("latest_version", "v1"))
            raw_art = Path(str(info["artifact_path"]))
            artifact_path = raw_art if raw_art.is_absolute() else (self.config.project_root / raw_art)

            adapter = create_adapter(adapter_type=adapter_type, model_name=model_key)
            adapter.load_model(artifact_path)

            slot_cfg = StreamConfig(
                delivery_mode="batch",
                batch_size=self.exp_config.chunk_size,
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
                config=slot_cfg,
                schema=incoming_schema,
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
            evaluator = DelayedLabelPerformanceEvaluator(min_sample_size=min_samples)
            perf_mon = PerformanceMonitor(
                evaluator=evaluator,
                baseline_metrics=baseline_cls,
                performance_drop_threshold=perf_drop_thresh,
                min_sample_size=min_samples,
                min_label_coverage=min_cov,
            )

            pre_event_ids: set[str] = set()
            post_event_ids: set[str] = set()
            latencies_ms: list[float] = []
            pre_preds: list[int] = []
            post_preds: list[int] = []
            pre_confs: list[float] = []
            post_confs: list[float] = []
            pre_dd_stats: list[dict[str, Any]] = []
            post_dd_stats: list[dict[str, Any]] = []
            pre_pd_scores: list[float] = []
            post_pd_scores: list[float] = []
            pre_dq_issues: list[bool] = []
            post_dq_issues: list[bool] = []
            model_window_states: list[dict[str, Any]] = []

            with (
                SQLiteLabelStore(db_path=labels_db) as label_store,
                AlertHistoryStore(
                    db_path=alerts_db,
                    pipeline_id=self.pipeline_id,
                    model_id=model_key,
                ) as alert_store,
            ):
                esc_engine = AlertEscalationEngine(
                    config=self.config.alerting,
                    history_store=alert_store,
                    pipeline_id=self.pipeline_id,
                    model_id=model_key,
                    model_version=version,
                )

                for win_idx, raw_batch, drift_gt, _ in windows_spec:
                    is_post = bool(drift_gt["is_drift_injected"])
                    t0 = time.perf_counter()
                    res = consumer.process_batch(raw_batch, persist=False)
                    batch_latency_ms = (time.perf_counter() - t0) * 1000.0
                    latencies_ms.append(batch_latency_ms)

                    if res.processed or res.failed:
                        consumer._persist_batch(
                            BatchProcessingResult(processed=res.processed, failed=res.failed, labels=[])
                        )

                    if res.processed:
                        stored = [
                            StoredPredictionRecord.from_processed_event(
                                evt, id_column=self.config.data.id_column
                            )
                            for evt in res.processed
                        ]
                        label_store.register_predictions_batch(
                            stored, id_column=self.config.data.id_column
                        )
                        for evt in res.processed:
                            if is_post:
                                post_event_ids.add(evt.event_id)
                                post_preds.append(int(evt.prediction))
                                if evt.prediction_probability is not None:
                                    p1 = float(evt.prediction_probability)
                                    post_confs.append(max(p1, 1.0 - p1))
                            else:
                                pre_event_ids.add(evt.event_id)
                                pre_preds.append(int(evt.prediction))
                                if evt.prediction_probability is not None:
                                    p1 = float(evt.prediction_probability)
                                    pre_confs.append(max(p1, 1.0 - p1))

                    due_template = window_releases.get(win_idx, [])
                    if due_template:
                        now_delivery = datetime.now(timezone.utc)
                        due_labels = [
                            {
                                "event_id": item["event_id"],
                                "ground_truth_label": item["ground_truth_label"],
                                "arrival_timestamp": (
                                    now_delivery
                                    + timedelta(
                                        seconds=float(max(1, win_idx - int(item.get("source_window", win_idx)) + 1))
                                    )
                                ).isoformat(),
                                "source": item["source"],
                                "source_window": item.get("source_window", win_idx),
                                "due_window": item.get("due_window", win_idx),
                            }
                            for item in due_template
                        ]
                        label_store.submit_labels_batch(
                            due_labels, source="shared_experiment_label_queue"
                        )
                        with labels_file.open("a", encoding="utf-8") as handle:
                            for item in due_labels:
                                handle.write(
                                    json.dumps(
                                        {
                                            "event_id": item["event_id"],
                                            "arrival_timestamp": item["arrival_timestamp"],
                                            "target_column": self.config.data.target_column,
                                            "ground_truth_label": item["ground_truth_label"],
                                            "source": item["source"],
                                            "arrival_window": win_idx,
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

                    win_id = f"{model_key}_cmdrift_w{win_idx:04d}"
                    dd_rep = dd_det.detect(window_df, batch_id=win_id)
                    pd_rep = pd_det.detect(
                        incoming_predictions=preds_arr,
                        incoming_probabilities=probs_arr,
                        batch_id=win_id,
                    )
                    dq_rep = dq_mon.detect(window_df, batch_id=win_id)

                    all_matched = label_store.get_matched_records()
                    if is_post:
                        phase_ids = post_event_ids
                        phase_matched = [r for r in all_matched if r.event_id in phase_ids]
                        phase_total = len(phase_ids)
                        phase_cov = float(len(phase_matched) / phase_total) if phase_total > 0 else 0.0
                        phase_delays = [float(r.delay_seconds) for r in phase_matched]
                        avg_delay = float(np.mean(phase_delays)) if phase_delays else None
                        med_delay = float(np.median(phase_delays)) if phase_delays else None
                        min_delay = float(np.min(phase_delays)) if phase_delays else None
                        max_delay = float(np.max(phase_delays)) if phase_delays else None
                        from ..labels.label_schema import LabelAvailabilityReport

                        phase_avail = LabelAvailabilityReport(
                            total_predictions=phase_total,
                            labels_received=len(phase_matched),
                            pending_labels=max(0, phase_total - len(phase_matched)),
                            label_coverage_ratio=phase_cov,
                            label_coverage_pct=round(phase_cov * 100.0, 2),
                            duplicate_labels=0,
                            invalid_labels=0,
                            unknown_event_ids=0,
                            total_label_attempts=len(phase_matched),
                            average_delay_seconds=avg_delay,
                            median_delay_seconds=med_delay,
                            min_delay_seconds=min_delay,
                            max_delay_seconds=max_delay,
                            coverage_threshold=min_cov,
                            coverage_sufficient=bool(len(phase_matched) >= min_samples and phase_cov >= min_cov),
                            explanation="Post-drift phase label availability",
                        )
                        eval_met = evaluator.evaluate_records(
                            matched_records=phase_matched, pending_count=phase_avail.pending_labels
                        )
                        perf_rep = perf_mon.detect(
                            matched_records=phase_matched,
                            availability_report=phase_avail,
                            batch_id=win_id,
                        )
                    else:
                        phase_avail = label_store.get_availability_report(coverage_threshold=min_cov)
                        eval_met = evaluator.evaluate_records(
                            matched_records=all_matched, pending_count=phase_avail.pending_labels
                        )
                        perf_rep = perf_mon.detect(
                            matched_records=all_matched,
                            availability_report=phase_avail,
                            batch_id=win_id,
                        )

                    alert = esc_engine.evaluate_window(
                        batch_id=win_id,
                        data_drift_report=dd_rep,
                        prediction_drift_report=pd_rep,
                        data_quality_report=dq_rep,
                        availability_report=phase_avail,
                        performance_report=perf_rep,
                        performance_metrics=eval_met,
                        model_version=version,
                    )

                    dd_dict = dd_rep.to_dict()
                    dd_stats = _extract_dd_stats(dd_dict, self.exp_config.drifted_feature)
                    pd_dict = pd_rep.to_dict()
                    dq_dict = dq_rep.to_dict()
                    eval_dict = eval_met.to_dict()
                    avail_dict = phase_avail.to_dict()
                    alert_dict = alert.to_dict()

                    if is_post:
                        post_dd_stats.append(dd_stats)
                        if pd_dict.get("summary_score") is not None:
                            post_pd_scores.append(float(pd_dict["summary_score"]))
                        post_dq_issues.append(bool(dq_dict.get("detected", False)))
                    else:
                        pre_dd_stats.append(dd_stats)
                        if pd_dict.get("summary_score") is not None:
                            pre_pd_scores.append(float(pd_dict["summary_score"]))
                        pre_dq_issues.append(bool(dq_dict.get("detected", False)))

                    suff_win = bool(avail_dict.get("coverage_sufficient") and eval_dict.get("sufficient_samples"))
                    state_rec = {
                        "window_id": win_id,
                        "window_index": int(win_idx),
                        "total_windows": int(total_windows),
                        "phase": "post_drift" if is_post else "pre_drift",
                        "timestamp": utc_now_iso(),
                        "model_id": model_key,
                        "display_name": display_name,
                        "model_version": version,
                        "drift_ground_truth": drift_gt,
                        "inference_latency_ms": round(batch_latency_ms, 4),
                        "inference_latency_ms_per_record": round(batch_latency_ms / max(1, len(events)), 4),
                        "data_drift": dd_dict,
                        "prediction_drift": pd_dict,
                        "data_quality": dq_dict,
                        "availability_report": avail_dict,
                        "evaluation_metrics": eval_dict,
                        "performance_monitor": perf_rep.to_dict(),
                        "alert": alert_dict,
                    }
                    with state_file.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(state_rec, allow_nan=False) + "\n")
                    model_window_states.append(state_rec)

                    all_window_rows.append(
                        {
                            "model_name": model_key,
                            "display_name": display_name,
                            "window_index": int(win_idx),
                            "phase": "post_drift" if is_post else "pre_drift",
                            "is_drift_injected": is_post,
                            "max_psi": dd_stats["max_psi"],
                            "min_ks_p_value": dd_stats["min_ks_p_value"],
                            "prediction_drift_score": pd_dict.get("summary_score"),
                            "prediction_positive_rate": float(np.mean(preds_arr)) if len(preds_arr) else None,
                            "f1_score": eval_dict.get("f1_score") if suff_win else None,
                            "accuracy": eval_dict.get("accuracy") if suff_win else None,
                            "roc_auc": eval_dict.get("roc_auc") if suff_win else None,
                            "alert_status": str(alert_dict.get("status", "INSUFFICIENT_EVIDENCE")).upper(),
                            "inference_latency_ms_per_record": state_rec["inference_latency_ms_per_record"],
                        }
                    )

                # Phase-level matched ground-truth evaluation cleanly separated by pre vs post drift
                final_matched = label_store.get_matched_records()
                pre_matched = [r for r in final_matched if r.event_id in pre_event_ids]
                post_matched = [r for r in final_matched if r.event_id in post_event_ids]
                pre_eval = _evaluate_phase_subset(pre_matched, len(pre_event_ids), min_samples, min_cov)
                post_eval = _evaluate_phase_subset(post_matched, len(post_event_ids), min_samples, min_cov)

            baseline_f1 = float(baseline_cls.f1_score)
            post_metrics = post_eval.get("metrics") or {}
            pre_metrics = pre_eval.get("metrics") or {}

            deg_dict = compute_f1_drift_impact(
                baseline_f1=baseline_f1,
                post_drift_f1=post_metrics.get("f1_score"),
                sufficient=bool(post_eval["sufficient"]),
                degradation_threshold=perf_drop_thresh,
            )
            f1_degradation = deg_dict["f1_degradation"]
            pre_to_post_f1_drop: Optional[float] = (
                round(float(pre_metrics["f1_score"]) - float(post_metrics["f1_score"]), 6)
                if (
                    post_eval["sufficient"]
                    and post_metrics.get("f1_score") is not None
                    and pre_eval["sufficient"]
                    and pre_metrics.get("f1_score") is not None
                )
                else None
            )
            deg_dict["pre_to_post_f1_drop"] = pre_to_post_f1_drop

            pre_states = [s for s in model_window_states if s["phase"] == "pre_drift"]
            post_states = [s for s in model_window_states if s["phase"] == "post_drift"]
            pre_alert_status = (
                str(pre_states[-1]["alert"]["status"]).upper() if pre_states else "N/A"
            )
            post_alert_status = (
                str(post_states[-1]["alert"]["status"]).upper() if post_states else "N/A"
            )
            priority = {"CRITICAL": 4, "WARNING": 3, "WATCH": 2, "NORMAL": 1, "INSUFFICIENT_EVIDENCE": 0}
            peak_post_alert = (
                max(
                    (str(s["alert"]["status"]).upper() for s in post_states),
                    key=lambda st: priority.get(st, -1),
                )
                if post_states
                else "N/A"
            )

            pre_pos_rate = float(np.mean(pre_preds)) if pre_preds else None
            post_pos_rate = float(np.mean(post_preds)) if post_preds else None
            ref_pos_rate = (
                float((post_states[-1]["prediction_drift"].get("metadata") or {}).get("reference_class_rates", {}).get("1"))
                if post_states
                and (post_states[-1]["prediction_drift"].get("metadata") or {}).get("reference_class_rates", {}).get("1") is not None
                else None
            )
            pos_rate_change_vs_ref = (
                round(post_pos_rate - ref_pos_rate, 6)
                if (post_pos_rate is not None and ref_pos_rate is not None)
                else None
            )
            pos_rate_change_pre_to_post = (
                round(post_pos_rate - pre_pos_rate, 6)
                if (post_pos_rate is not None and pre_pos_rate is not None)
                else None
            )

            ref_conf = (
                float((post_states[-1]["prediction_drift"].get("metadata") or {}).get("reference_mean_confidence"))
                if post_states
                and (post_states[-1]["prediction_drift"].get("metadata") or {}).get("reference_mean_confidence") is not None
                else None
            )
            post_mean_conf = float(np.mean(post_confs)) if post_confs else None

            post_max_psi = max(
                [d["max_psi"] for d in post_dd_stats if d.get("max_psi") is not None],
                default=None,
            )
            post_min_ks_p = min(
                [d["min_ks_p_value"] for d in post_dd_stats if d.get("min_ks_p_value") is not None],
                default=None,
            )
            pre_max_psi = max(
                [d["max_psi"] for d in pre_dd_stats if d.get("max_psi") is not None],
                default=None,
            )
            pre_min_ks_p = min(
                [d["min_ks_p_value"] for d in pre_dd_stats if d.get("min_ks_p_value") is not None],
                default=None,
            )
            post_drifted_feats = sorted(
                {f for d in post_dd_stats for f in d.get("drifted_features") or []}
            )

            total_records = len(pre_event_ids) + len(post_event_ids)
            total_lat_ms = float(sum(latencies_ms))
            mean_lat_per_rec = total_lat_ms / max(1, total_records)

            shared_dd_detected = bool(
                any(bool(s["data_drift"].get("detected")) for s in post_states)
                or (post_max_psi is not None and post_max_psi >= self.config.monitoring.psi_threshold)
            )
            pred_drift_detected = bool(any(bool(s["prediction_drift"].get("detected")) for s in post_states))
            dq_detected_post = bool(any(post_dq_issues))

            model_results.append(
                {
                    "model_name": model_key,
                    "display_name": display_name,
                    "version": version,
                    "adapter_type": adapter_type,
                    "storage_dir": str(model_dir),
                    "baseline_metrics": baseline_cls.to_dict(),
                    "pre_drift": {
                        "evaluation_status": pre_eval["status"],
                        "evidence_sufficient": pre_eval["sufficient"],
                        "total_predictions": pre_eval["total_predictions"],
                        "matched_labels": pre_eval["matched_labels"],
                        "pending_labels": pre_eval["pending_labels"],
                        "label_coverage_pct": pre_eval["coverage_pct"],
                        "metrics": pre_eval["metrics"],
                        "max_psi": round(pre_max_psi, 4) if pre_max_psi is not None else None,
                        "min_ks_p_value": round(pre_min_ks_p, 6) if pre_min_ks_p is not None else None,
                        "prediction_positive_rate": round(pre_pos_rate, 6) if pre_pos_rate is not None else None,
                        "max_prediction_drift_score": round(max(pre_pd_scores), 4) if pre_pd_scores else None,
                        "data_quality_issues_detected": bool(any(pre_dq_issues)),
                        "alert_status": pre_alert_status,
                    },
                    "post_drift": {
                        "evaluation_status": post_eval["status"],
                        "evidence_sufficient": post_eval["sufficient"],
                        "total_predictions": post_eval["total_predictions"],
                        "matched_labels": post_eval["matched_labels"],
                        "pending_labels": post_eval["pending_labels"],
                        "label_coverage_pct": post_eval["coverage_pct"],
                        "metrics": post_eval["metrics"],
                        "data_drift_detected": shared_dd_detected,
                        "max_psi": round(post_max_psi, 4) if post_max_psi is not None else None,
                        "min_ks_p_value": round(post_min_ks_p, 6) if post_min_ks_p is not None else None,
                        "drifted_features": post_drifted_feats,
                        "prediction_drift_detected": pred_drift_detected,
                        "prediction_positive_rate": round(post_pos_rate, 6) if post_pos_rate is not None else None,
                        "reference_positive_rate": round(ref_pos_rate, 6) if ref_pos_rate is not None else None,
                        "positive_rate_shift_vs_ref": pos_rate_change_vs_ref,
                        "positive_rate_shift_pre_to_post": pos_rate_change_pre_to_post,
                        "max_prediction_drift_score": round(max(post_pd_scores), 4) if post_pd_scores else None,
                        "mean_confidence_diagnostic": round(post_mean_conf, 4) if post_mean_conf is not None else None,
                        "reference_confidence_diagnostic": round(ref_conf, 4) if ref_conf is not None else None,
                        "data_quality_issues_detected": dq_detected_post,
                        "alert_status": post_alert_status,
                        "peak_alert_status": peak_post_alert,
                    },
                    "degradation": deg_dict,
                    "efficiency": {
                        "total_records_evaluated": total_records,
                        "total_inference_latency_ms": round(total_lat_ms, 4),
                        "mean_window_latency_ms": round(total_lat_ms / max(1, total_windows), 4),
                        "mean_latency_ms_per_record": round(mean_lat_per_rec, 6),
                    },
                }
            )

        # Dynamically derive cross-model comparative insights (zero hardcoded model names)
        impact_summary = summarize_cross_model_drift_impact(
            model_results=model_results,
            degradation_threshold=perf_drop_thresh,
            min_samples=min_samples,
            min_coverage=min_cov,
        )

        report = {
            "experiment_type": "controlled_cross_model_drift_comparison",
            "run_id": self.run_id,
            "created_at": utc_now_iso(),
            "dataset_name": self.config.data.dataset_name,
            "random_state": self.seed,
            "total_windows": total_windows,
            "total_stream_records": sum(len(w[1]) for w in windows_spec),
            "pre_drift_windows": max(0, min(total_windows, self.exp_config.drift_start_window - 1)),
            "post_drift_windows": max(0, total_windows - self.exp_config.drift_start_window + 1),
            "experiment_config": self.exp_config.to_dict(),
            "thresholds": {
                "psi_threshold": self.config.monitoring.psi_threshold,
                "ks_p_value_threshold": self.config.monitoring.data_drift_threshold,
                "performance_drop_threshold": perf_drop_thresh,
                "min_labeled_samples": min_samples,
                "min_label_coverage": min_cov,
            },
            "summary": impact_summary,
            "models": model_results,
            "window_trends": all_window_rows,
        }

        if save_report:
            self.report_path.parent.mkdir(parents=True, exist_ok=True)
            self.report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            logger.info(
                "Saved controlled Cross-Model Drift Comparison report to '%s'.",
                self.report_path,
            )

        return report
