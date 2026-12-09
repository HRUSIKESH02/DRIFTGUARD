"""Reproducible Phase 5 delayed and partially available label experiments for DriftGuard.

Uses immutable Phase 3 snapshot files:
- experiments/phase4_inputs/baseline_stream/stream_predictions.jsonl
- experiments/phase4_inputs/baseline_stream/stream_labels.jsonl
and baseline validation metrics from experiments/baseline_evaluation.json.
"""

from __future__ import annotations

import csv
from datetime import timedelta
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core import ConfigManager, get_logger, setup_logging
from src.evaluation import ClassificationMetrics
from src.labels import (
    DelayedLabelPerformanceEvaluator,
    PerformanceMonitor,
    SQLiteLabelStore,
    StoredPredictionRecord,
    parse_iso_timestamp,
)
from src.streaming import ProcessedStreamEvent

logger = get_logger("experiments.phase5")


def _load_phase3_snapshot(
    preds_path: Path,
    labels_path: Path,
) -> tuple[list[StoredPredictionRecord], list[dict[str, Any]]]:
    if not preds_path.exists():
        raise FileNotFoundError(f"Preserved predictions file not found: {preds_path}")
    if not labels_path.exists():
        raise FileNotFoundError(f"Preserved labels file not found: {labels_path}")

    pred_rows = [
        json.loads(line)
        for line in preds_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    label_rows = [
        json.loads(line)
        for line in labels_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    pred_records: list[StoredPredictionRecord] = []
    for row in pred_rows:
        evt = ProcessedStreamEvent(
            event_id=row["event_id"],
            event_timestamp=row["event_timestamp"],
            customer_features=row["customer_features"],
            prediction=row["prediction"],
            prediction_probability=row.get("prediction_probability"),
            processing_timestamp=row["processing_timestamp"],
            model_name=row["model_name"],
            adapter_type=row["adapter_type"],
            class_probabilities=row.get("class_probabilities"),
        )
        pred_records.append(StoredPredictionRecord.from_processed_event(evt))

    return pred_records, label_rows


def _load_selected_baseline_metrics(eval_json_path: Path) -> ClassificationMetrics:
    if not eval_json_path.exists():
        raise FileNotFoundError(f"Baseline evaluation report not found: {eval_json_path}")
    raw = json.loads(eval_json_path.read_text(encoding="utf-8"))
    selected_name = raw.get("selected_model_name")
    for cand in raw.get("candidates", []):
        if cand.get("model_name") == selected_name:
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
    raise ValueError(f"Selected model '{selected_name}' not found in {eval_json_path}.")


def _run_scenario(
    scenario_id: str,
    title: str,
    data_source: str,
    db_dir: Path,
    predictions: list[StoredPredictionRecord],
    submissions: list[dict[str, Any]],
    baseline_metrics: ClassificationMetrics,
    min_labeled_samples: int,
    min_label_coverage: float,
    performance_drop_threshold: float,
    notes: str = "",
) -> dict[str, Any]:
    db_path = db_dir / f"{scenario_id}.db"
    if db_path.exists():
        db_path.unlink()

    with SQLiteLabelStore(db_path=db_path) as store:
        store.register_predictions_batch(predictions)
        ingest_summary = store.submit_labels_batch(submissions)

    # Reopen SQLite store from disk to verify persistence across restarts on every scenario.
    with SQLiteLabelStore(db_path=db_path) as reopened_store:
        availability = reopened_store.get_availability_report(
            coverage_threshold=min_label_coverage
        )
        matched = reopened_store.get_matched_records()

    evaluator = DelayedLabelPerformanceEvaluator(min_sample_size=min_labeled_samples)
    eval_metrics = evaluator.evaluate_records(
        matched_records=matched,
        pending_count=availability.pending_labels,
    )

    monitor = PerformanceMonitor(
        evaluator=evaluator,
        baseline_metrics=baseline_metrics,
        performance_drop_threshold=performance_drop_threshold,
        min_sample_size=min_labeled_samples,
        min_label_coverage=min_label_coverage,
    )
    perf_report = monitor.detect(
        matched_records=matched,
        availability_report=availability,
        batch_id=scenario_id,
    )

    return {
        "experiment_id": scenario_id,
        "title": title,
        "data_source": data_source,
        "notes": notes,
        "db_path": str(db_path),
        "ingestion_summary": ingest_summary.to_dict(),
        "availability_report": availability.to_dict(),
        "evaluation_metrics": eval_metrics.to_dict(),
        "performance_monitor": perf_report.to_dict(),
    }


def run_all_phase5_experiments(
    config_path: Path = Path("configs/default_config.json"),
    preserved_preds_path: Path = Path(
        "experiments/phase4_inputs/baseline_stream/stream_predictions.jsonl"
    ),
    preserved_labels_path: Path = Path(
        "experiments/phase4_inputs/baseline_stream/stream_labels.jsonl"
    ),
    baseline_eval_path: Path = Path("experiments/baseline_evaluation.json"),
    stores_dir: Path = Path("experiments/phase5_stores"),
    output_json_path: Path = Path("experiments/phase5_label_experiments.json"),
    output_csv_path: Path = Path("experiments/phase5_label_summary.csv"),
) -> dict[str, Any]:
    """Execute all 9 reproducible Phase 5 delayed-label experiments."""
    cfg_manager = ConfigManager(project_root=PROJECT_ROOT)
    config = cfg_manager.load(config_path)
    setup_logging(config=config.logging, logs_dir=config.paths.logs_dir)

    preds_file = (
        preserved_preds_path
        if preserved_preds_path.is_absolute()
        else (PROJECT_ROOT / preserved_preds_path).resolve()
    )
    labels_file = (
        preserved_labels_path
        if preserved_labels_path.is_absolute()
        else (PROJECT_ROOT / preserved_labels_path).resolve()
    )
    eval_file = (
        baseline_eval_path
        if baseline_eval_path.is_absolute()
        else (PROJECT_ROOT / baseline_eval_path).resolve()
    )
    db_root = (
        stores_dir if stores_dir.is_absolute() else (PROJECT_ROOT / stores_dir).resolve()
    )
    db_root.mkdir(parents=True, exist_ok=True)

    predictions, raw_labels = _load_phase3_snapshot(preds_file, labels_file)
    baseline_metrics = _load_selected_baseline_metrics(eval_file)

    pred_ts_by_id = {
        rec.event_id: parse_iso_timestamp(rec.prediction_timestamp) for rec in predictions
    }

    min_samples = config.labels.min_labeled_samples
    min_cov = config.labels.min_label_coverage
    drop_thresh = config.monitoring.performance_drop_threshold
    rng = np.random.default_rng(42)

    def _build_submission(label_row: dict[str, Any], delay_sec: float) -> dict[str, Any]:
        evt_id = label_row["event_id"]
        arrival = pred_ts_by_id[evt_id] + timedelta(seconds=float(delay_sec))
        return {
            "event_id": evt_id,
            "ground_truth_label": label_row["ground_truth_label"],
            "arrival_timestamp": arrival.isoformat(),
            "source": "phase3_historical_labels_simulated_arrival",
        }

    scenarios: list[dict[str, Any]] = []

    # 1. All labels immediately available (0s delay)
    sub_1 = [_build_submission(row, 0.0) for row in raw_labels]
    scenarios.append(
        _run_scenario(
            scenario_id="exp_1_immediate_labels",
            title="All Labels Immediately Available",
            data_source="real_phase3_labels_with_simulated_arrival_times",
            db_dir=db_root,
            predictions=predictions,
            submissions=sub_1,
            baseline_metrics=baseline_metrics,
            min_labeled_samples=min_samples,
            min_label_coverage=min_cov,
            performance_drop_threshold=drop_thresh,
            notes="All 200 historical Phase 3 labels arrive immediately (0.0s delay).",
        )
    )

    # 2. Fixed delay (300s = 5 minutes)
    sub_2 = [_build_submission(row, 300.0) for row in raw_labels]
    scenarios.append(
        _run_scenario(
            scenario_id="exp_2_fixed_delay",
            title="Labels Arriving with Fixed 300s Delay",
            data_source="real_phase3_labels_with_simulated_arrival_times",
            db_dir=db_root,
            predictions=predictions,
            submissions=sub_2,
            baseline_metrics=baseline_metrics,
            min_labeled_samples=min_samples,
            min_label_coverage=min_cov,
            performance_drop_threshold=drop_thresh,
            notes="All 200 labels arrive exactly 5 minutes (300.0s) after prediction.",
        )
    )

    # 3. Partial label availability (30% = 60/200)
    idx_30 = sorted(rng.choice(len(raw_labels), size=60, replace=False).tolist())
    sub_3 = [_build_submission(raw_labels[i], float(120 + i)) for i in idx_30]
    scenarios.append(
        _run_scenario(
            scenario_id="exp_3_partial_30pct",
            title="Partial Label Availability (30% Coverage)",
            data_source="real_phase3_labels_with_simulated_arrival_times",
            db_dir=db_root,
            predictions=predictions,
            submissions=sub_3,
            baseline_metrics=baseline_metrics,
            min_labeled_samples=min_samples,
            min_label_coverage=min_cov,
            performance_drop_threshold=drop_thresh,
            notes="Only 60/200 labels arrive (seed=42); 140 pending records excluded from metrics.",
        )
    )

    # 4. Out-of-order arrivals with heterogeneous delays
    shuffled_order = rng.permutation(len(raw_labels)).tolist()
    delays_4 = rng.uniform(15.0, 600.0, size=len(raw_labels))
    sub_4 = [_build_submission(raw_labels[i], float(delays_4[i])) for i in shuffled_order]
    scenarios.append(
        _run_scenario(
            scenario_id="exp_4_out_of_order",
            title="Out-of-Order Label Arrivals",
            data_source="real_phase3_labels_with_simulated_arrival_times",
            db_dir=db_root,
            predictions=predictions,
            submissions=sub_4,
            baseline_metrics=baseline_metrics,
            min_labeled_samples=min_samples,
            min_label_coverage=min_cov,
            performance_drop_threshold=drop_thresh,
            notes="200 labels shuffled (seed=42) with simulated delays in [15s, 600s].",
        )
    )

    # 5. Duplicate label arrivals (200 valid + 50 duplicate replays)
    sub_5 = list(sub_1) + [_build_submission(raw_labels[i], 45.0) for i in range(50)]
    scenarios.append(
        _run_scenario(
            scenario_id="exp_5_duplicate_labels",
            title="Duplicate Label Arrivals",
            data_source="real_phase3_labels_with_simulated_arrival_times",
            db_dir=db_root,
            predictions=predictions,
            submissions=sub_5,
            baseline_metrics=baseline_metrics,
            min_labeled_samples=min_samples,
            min_label_coverage=min_cov,
            performance_drop_threshold=drop_thresh,
            notes="200 valid labels followed by 50 duplicate deliveries; duplicates suppressed cleanly.",
        )
    )

    # 6. Invalid labels (160 valid + 40 invalid values)
    sub_6 = [_build_submission(row, 60.0) for row in raw_labels[:160]]
    invalid_tokens: list[Any] = [None, "Maybe", "", -99]
    for offset, row in enumerate(raw_labels[160:]):
        evt_id = row["event_id"]
        arrival = pred_ts_by_id[evt_id] + timedelta(seconds=60.0)
        sub_6.append(
            {
                "event_id": evt_id,
                "ground_truth_label": invalid_tokens[offset % len(invalid_tokens)],
                "arrival_timestamp": arrival.isoformat(),
                "source": "controlled_invalid_label_injection",
            }
        )
    scenarios.append(
        _run_scenario(
            scenario_id="exp_6_invalid_labels",
            title="Invalid Ground-Truth Label Arrivals",
            data_source="controlled_synthetic_label_corruption",
            db_dir=db_root,
            predictions=predictions,
            submissions=sub_6,
            baseline_metrics=baseline_metrics,
            min_labeled_samples=min_samples,
            min_label_coverage=min_cov,
            performance_drop_threshold=drop_thresh,
            notes="160 real labels + 40 corrupted labels (None, 'Maybe', '', -99); invalid records remain pending.",
        )
    )

    # 7. Unknown event IDs (200 real + 25 unknown event_ids)
    sub_7 = list(sub_1)
    for k in range(25):
        sub_7.append(
            {
                "event_id": f"evt-unknown-{k:04d}",
                "ground_truth_label": "Yes" if k % 2 == 0 else "No",
                "arrival_timestamp": pred_ts_by_id[predictions[0].event_id].isoformat(),
                "source": "controlled_unknown_event_injection",
            }
        )
    scenarios.append(
        _run_scenario(
            scenario_id="exp_7_unknown_event_ids",
            title="Unknown Event ID Arrivals",
            data_source="controlled_unknown_event_injection",
            db_dir=db_root,
            predictions=predictions,
            submissions=sub_7,
            baseline_metrics=baseline_metrics,
            min_labeled_samples=min_samples,
            min_label_coverage=min_cov,
            performance_drop_threshold=drop_thresh,
            notes="200 valid labels + 25 labels targeting unregistered event_ids.",
        )
    )

    # 8. Controlled synthetic performance degradation (concept drift proxy)
    sub_8: list[dict[str, Any]] = []
    for idx, pred_rec in enumerate(predictions):
        # Flip ground truth against model prediction on 55% of records deterministically to simulate concept shift
        pred_is_pos = int(pred_rec.prediction) == 1
        synthetic_label = ("No" if pred_is_pos else "Yes") if (idx % 20 < 11) else ("Yes" if pred_is_pos else "No")
        arrival = pred_ts_by_id[pred_rec.event_id] + timedelta(seconds=180.0)
        sub_8.append(
            {
                "event_id": pred_rec.event_id,
                "ground_truth_label": synthetic_label,
                "arrival_timestamp": arrival.isoformat(),
                "source": "controlled_synthetic_degradation",
            }
        )
    scenarios.append(
        _run_scenario(
            scenario_id="exp_8_performance_degradation",
            title="Controlled Performance Degradation (Concept Drift Signal)",
            data_source="controlled_synthetic_degradation",
            db_dir=db_root,
            predictions=predictions,
            submissions=sub_8,
            baseline_metrics=baseline_metrics,
            min_labeled_samples=min_samples,
            min_label_coverage=min_cov,
            performance_drop_threshold=drop_thresh,
            notes="Controlled synthetic outcome shift causing sharp drop relative to validation baseline.",
        )
    )

    # 9. Insufficient labeled samples (15/200 = 7.5%)
    sub_9 = [_build_submission(row, 90.0) for row in raw_labels[:15]]
    scenarios.append(
        _run_scenario(
            scenario_id="exp_9_insufficient_labeled_samples",
            title="Insufficient Labeled Samples (15/200 = 7.5%)",
            data_source="real_phase3_labels_with_simulated_arrival_times",
            db_dir=db_root,
            predictions=predictions,
            submissions=sub_9,
            baseline_metrics=baseline_metrics,
            min_labeled_samples=min_samples,
            min_label_coverage=min_cov,
            performance_drop_threshold=drop_thresh,
            notes="Only 15 real labels arrived (<30 samples and <20% coverage); evaluation deferred.",
        )
    )

    payload = {
        "phase": "phase5_delayed_and_partial_labels",
        "preserved_predictions_file": str(preds_file),
        "preserved_labels_file": str(labels_file),
        "baseline_metrics": baseline_metrics.to_dict(),
        "config": {
            "min_labeled_samples": min_samples,
            "min_label_coverage": min_cov,
            "performance_drop_threshold": drop_thresh,
            "random_state": 42,
        },
        "experiments": scenarios,
    }

    out_json = (
        output_json_path
        if output_json_path.is_absolute()
        else (PROJECT_ROOT / output_json_path).resolve()
    )
    out_csv = (
        output_csv_path
        if output_csv_path.is_absolute()
        else (PROJECT_ROOT / output_csv_path).resolve()
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    csv_rows: list[dict[str, Any]] = []
    for exp in scenarios:
        avail = exp["availability_report"]
        met = exp["evaluation_metrics"]
        mon = exp["performance_monitor"]
        csv_rows.append(
            {
                "experiment_id": exp["experiment_id"],
                "data_source": exp["data_source"],
                "total_predictions": avail["total_predictions"],
                "labels_received": avail["labels_received"],
                "pending_labels": avail["pending_labels"],
                "coverage_pct": round(float(avail["label_coverage_pct"]), 2),
                "duplicates": avail["duplicate_labels"],
                "invalids": avail["invalid_labels"],
                "unknowns": avail["unknown_event_ids"],
                "avg_delay_s": round(float(avail["average_delay_seconds"]), 2)
                if avail["average_delay_seconds"] is not None
                else None,
                "median_delay_s": round(float(avail["median_delay_seconds"]), 2)
                if avail["median_delay_seconds"] is not None
                else None,
                "accuracy": round(float(met["accuracy"]), 4)
                if met["accuracy"] is not None
                else None,
                "f1_score": round(float(met["f1_score"]), 4)
                if met["f1_score"] is not None
                else None,
                "roc_auc": round(float(met["roc_auc"]), 4)
                if met["roc_auc"] is not None
                else None,
                "monitor_detected": mon["detected"],
                "monitor_status": mon["status"],
                "monitor_severity": mon["severity"],
            }
        )

    with out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    logger.info(
        "Saved Phase 5 experiment results to %s and %s.",
        out_json,
        out_csv,
    )
    return payload


if __name__ == "__main__":
    summary = run_all_phase5_experiments()
    compact = [
        {
            "experiment_id": exp["experiment_id"],
            "coverage_pct": round(exp["availability_report"]["label_coverage_pct"], 2),
            "received": exp["availability_report"]["labels_received"],
            "pending": exp["availability_report"]["pending_labels"],
            "dup": exp["availability_report"]["duplicate_labels"],
            "inv": exp["availability_report"]["invalid_labels"],
            "unk": exp["availability_report"]["unknown_event_ids"],
            "avg_delay_s": exp["availability_report"]["average_delay_seconds"],
            "med_delay_s": exp["availability_report"]["median_delay_seconds"],
            "accuracy": exp["evaluation_metrics"]["accuracy"],
            "f1_score": exp["evaluation_metrics"]["f1_score"],
            "roc_auc": exp["evaluation_metrics"]["roc_auc"],
            "monitor_detected": exp["performance_monitor"]["detected"],
            "monitor_status": exp["performance_monitor"]["status"],
        }
        for exp in summary["experiments"]
    ]
    print(json.dumps(compact, indent=2))
