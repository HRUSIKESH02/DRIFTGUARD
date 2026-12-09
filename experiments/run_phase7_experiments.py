"""Reproducible Phase 7 diagnostic validation & root-cause intelligence experiments.

Uses preserved immutable Phase 2-5 artifacts (never modifying originals):
- data/reference/WA_Fn-UseC_-Telco-Customer-Churn.csv
- models/baseline_model.joblib
- experiments/phase4_inputs/baseline_stream/stream_predictions.jsonl & stream_labels.jsonl
- experiments/baseline_evaluation.json

Outputs:
- experiments/phase7_diagnostic_experiments.json
- experiments/phase7_diagnostic_summary.csv
"""

from __future__ import annotations

import csv
from dataclasses import replace
from datetime import timedelta
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.adapters import create_adapter
from src.alerts import AlertEscalationEngine, AlertHistoryStore, AlertStatus
from src.core import ConfigManager, get_logger, setup_logging
from src.data import TelcoChurnDataLoader, build_telco_churn_schema
from src.evaluation import ClassificationMetrics
from src.labels import (
    DelayedLabelPerformanceEvaluator,
    LabelAvailabilityReport,
    PerformanceMonitor,
    SQLiteLabelStore,
    StoredPredictionRecord,
    parse_iso_timestamp,
)
from src.monitoring import (
    DataDriftDetector,
    DataQualityMonitor,
    DetectorReport,
    PredictionDriftDetector,
)
from src.streaming import ProcessedStreamEvent
from src.training import (
    clean_telco_dataframe,
    prepare_telco_features_and_target,
    stratified_train_val_test_split,
)

logger = get_logger("experiments.phase7")


def _prepare_model_features(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = clean_telco_dataframe(df)
    drop_cols = [col for col in ("customerID", "Churn") if col in cleaned.columns]
    return cleaned.drop(columns=drop_cols)


def _load_baseline_metrics(eval_json_path: Path) -> ClassificationMetrics:
    raw = json.loads(eval_json_path.read_text(encoding="utf-8"))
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
    raise ValueError(f"Selected model '{selected}' missing from {eval_json_path}.")


def run_phase7_experiments(
    config_path: Path = Path("configs/default_config.json"),
    output_json_path: Path = Path("experiments/phase7_diagnostic_experiments.json"),
    output_csv_path: Path = Path("experiments/phase7_diagnostic_summary.csv"),
    seed: int = 101,
) -> dict[str, Any]:
    """Run all Phase 7 diagnostic validation scenarios using real Telco artifacts."""
    cfg_manager = ConfigManager(project_root=PROJECT_ROOT)
    config = cfg_manager.load(config_path)
    setup_logging(config=config.logging, logs_dir=config.paths.logs_dir)

    loader = TelcoChurnDataLoader(
        file_path=config.data.reference_file,
        strict_schema=config.data.strict_schema,
        require_target=True,
        allow_missing_total_charges=config.data.allow_missing_total_charges,
    )
    full_df, _ = loader.load_and_validate()
    X_all, y_all = prepare_telco_features_and_target(
        df=full_df,
        target_column=config.data.target_column,
        id_column=config.data.id_column,
    )
    split = stratified_train_val_test_split(
        X=X_all,
        y=y_all,
        train_size=config.training.train_ratio,
        val_size=config.training.val_ratio,
        test_size=config.training.test_ratio,
        random_state=config.training.random_state,
    )
    reference_df = full_df.loc[split.X_train.index].copy()
    held_out_pool_df = full_df.loc[split.X_test.index].copy()

    adapter = create_adapter(
        adapter_type=config.model.adapter_type,
        model_name=config.model.model_name,
    )
    adapter.load_model(config.model.model_path)
    baseline_metrics = _load_baseline_metrics((PROJECT_ROOT / "experiments/baseline_evaluation.json").resolve())

    incoming_schema = build_telco_churn_schema(
        require_target=False,
        allow_missing_total_charges=config.data.allow_missing_total_charges,
    )
    dd_det = DataDriftDetector(
        reference_data=reference_df,
        schema=incoming_schema,
        ignore_columns=(config.data.target_column,),
        p_value_threshold=config.monitoring.data_drift_threshold,
        practical_threshold=config.monitoring.min_effect_size,
        min_sample_size=config.monitoring.min_sample_size,
    )
    pd_det = PredictionDriftDetector(
        p_value_threshold=config.monitoring.prediction_drift_threshold,
        practical_threshold=config.monitoring.min_effect_size,
        min_sample_size=config.monitoring.min_sample_size,
    )
    pd_det.fit_from_adapter(adapter, reference_df, feature_preparer=_prepare_model_features)
    dq_mon = DataQualityMonitor(
        schema=incoming_schema,
        missing_rate_threshold=config.monitoring.missing_rate_threshold,
        invalid_rate_threshold=config.monitoring.invalid_rate_threshold,
        min_sample_size=config.monitoring.min_sample_size,
    )
    evaluator = DelayedLabelPerformanceEvaluator(
        min_sample_size=config.alerting.min_labeled_samples_for_performance
    )
    perf_mon = PerformanceMonitor(
        evaluator=evaluator,
        baseline_metrics=baseline_metrics,
        performance_drop_threshold=config.monitoring.performance_drop_threshold,
        min_sample_size=config.alerting.min_labeled_samples_for_performance,
        min_label_coverage=config.alerting.min_label_coverage_for_performance,
    )

    def _eval_labels_subset(
        preds_list: list[StoredPredictionRecord],
        label_pairs: list[tuple[str, Any, float]],
    ) -> tuple[LabelAvailabilityReport, DetectorReport, Any]:
        with SQLiteLabelStore(db_path=":memory:") as store:
            store.register_predictions_batch(preds_list)
            pred_ts_map = {
                rec.event_id: parse_iso_timestamp(rec.prediction_timestamp)
                for rec in preds_list
            }
            submissions = [
                {
                    "event_id": eid,
                    "ground_truth_label": lbl,
                    "arrival_timestamp": (
                        pred_ts_map[eid] + timedelta(seconds=delay)
                    ).isoformat(),
                }
                for eid, lbl, delay in label_pairs
            ]
            store.submit_labels_batch(submissions)
            avail = store.get_availability_report(
                coverage_threshold=config.alerting.min_label_coverage_for_performance
            )
            matched = store.get_matched_records()
            p_metrics = evaluator.evaluate_records(
                matched_records=matched, pending_count=avail.pending_labels
            )
            p_report = perf_mon.detect(matched_records=matched, availability_report=avail)
            return avail, p_report, p_metrics

    def _score_df(df: pd.DataFrame, prefix: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, list[StoredPredictionRecord]]:
        feat_df = df.drop(columns=[config.data.target_column]) if config.data.target_column in df.columns else df.copy()
        out = adapter.predict_with_proba(_prepare_model_features(feat_df))
        preds_a = np.asarray(out.predictions).reshape(-1)
        probs_a = np.asarray(out.probabilities, dtype=float)[:, 1]
        base_dt = parse_iso_timestamp("2026-11-26T00:00:00+00:00")
        recs = [
            StoredPredictionRecord(
                event_id=f"{prefix}-{i:04d}",
                prediction_timestamp=(base_dt + timedelta(seconds=i)).isoformat(),
                model_name=config.model.model_name,
                adapter_type=config.model.adapter_type,
                prediction=int(preds_a[i]),
                prediction_probability=float(probs_a[i]),
                class_probabilities=[float(1.0 - probs_a[i]), float(probs_a[i])],
                customer_id=str(feat_df.iloc[i]["customerID"]),
            )
            for i in range(len(feat_df))
        ]
        return feat_df, preds_a, probs_a, recs

    def _run_case(
        case_id: str,
        description: str,
        expected_status: AlertStatus,
        dd_rep: DetectorReport,
        pd_rep: DetectorReport,
        dq_rep: DetectorReport,
        avail: LabelAvailabilityReport,
        perf_rep: DetectorReport,
        perf_met: Any,
    ) -> dict[str, Any]:
        # Use fresh in-memory history with persistence_windows_for_warning=1 per isolated diagnostic case
        diag_cfg = replace(config.alerting, persistence_windows_for_warning=1)
        engine = AlertEscalationEngine(
            config=diag_cfg,
            history_store=AlertHistoryStore(db_path=":memory:"),
        )
        alert = engine.evaluate_window(
            batch_id=case_id,
            data_drift_report=dd_rep,
            prediction_drift_report=pd_rep,
            data_quality_report=dq_rep,
            availability_report=avail,
            performance_report=perf_rep,
            performance_metrics=perf_met,
        )
        rep = alert.diagnostic_report
        assert rep is not None
        return {
            "case_id": case_id,
            "description": description,
            "expected_status": expected_status.value,
            "actual_status": alert.status.value,
            "status_match": alert.status == expected_status,
            "severity": alert.severity.value,
            "evidence_quality": rep.evidence_quality,
            "primary_contributing_signal": rep.primary_contributing_signal,
            "secondary_contributing_signals": rep.secondary_contributing_signals,
            "top_affected_features": [f.feature_name for f in rep.affected_features[:3]],
            "affected_quality_columns": list((rep.affected_quality_columns or {}).get("affected_columns", [])),
            "requires_retraining_review": rep.requires_retraining_review,
            "recommendation_count": len(rep.recommendations),
            "diagnostic_report": rep.to_dict(),
        }

    cases: list[dict[str, Any]] = []

    # 1. Preserved Phase 3 real historical stream -> NORMAL
    p3_preds_file = (PROJECT_ROOT / "experiments/phase4_inputs/baseline_stream/stream_predictions.jsonl").resolve()
    p3_labels_file = (PROJECT_ROOT / "experiments/phase4_inputs/baseline_stream/stream_labels.jsonl").resolve()
    p3_pred_rows = [json.loads(line) for line in p3_preds_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    p3_label_rows = [json.loads(line) for line in p3_labels_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    p3_df = pd.DataFrame([r["customer_features"] for r in p3_pred_rows])
    p3_preds = np.array([r["prediction"] for r in p3_pred_rows])
    p3_probs = np.array([r["prediction_probability"] for r in p3_pred_rows], dtype=float)
    p3_stored = [
        StoredPredictionRecord.from_processed_event(
            ProcessedStreamEvent(
                event_id=r["event_id"],
                event_timestamp=r["event_timestamp"],
                customer_features=r["customer_features"],
                prediction=r["prediction"],
                prediction_probability=r.get("prediction_probability"),
                processing_timestamp=r["processing_timestamp"],
                model_name=r["model_name"],
                adapter_type=r["adapter_type"],
            )
        )
        for r in p3_pred_rows
    ]
    p3_avail, p3_perf_rep, p3_perf_met = _eval_labels_subset(
        p3_stored,
        [(r["event_id"], r["ground_truth_label"], 60.0) for r in p3_label_rows],
    )
    cases.append(
        _run_case(
            case_id="case_01_real_phase3_normal",
            description="Preserved real Phase 3 Telco stream with full delayed labels",
            expected_status=AlertStatus.NORMAL,
            dd_rep=dd_det.detect(p3_df, batch_id="case_01"),
            pd_rep=pd_det.detect(incoming_predictions=p3_preds, incoming_probabilities=p3_probs, batch_id="case_01"),
            dq_rep=dq_mon.detect(p3_df, batch_id="case_01"),
            avail=p3_avail,
            perf_rep=p3_perf_rep,
            perf_met=p3_perf_met,
        )
    )

    sample_base = held_out_pool_df.sample(n=180, random_state=seed).reset_index(drop=True)

    # 2. Covariate shift without labels (Scenario A) -> WARNING
    drift_df = sample_base.copy()
    drift_df["MonthlyCharges"] = pd.to_numeric(drift_df["MonthlyCharges"]) + 38.0
    drift_df["tenure"] = np.maximum(1, pd.to_numeric(drift_df["tenure"]) - 18)
    drift_df.loc[drift_df.index[:150], "Contract"] = "Month-to-month"
    drift_feat, d_preds, d_probs, d_recs = _score_df(drift_df, "p7c2")
    avail_0, perf_rep_0, perf_met_0 = _eval_labels_subset(d_recs, [])
    cases.append(
        _run_case(
            case_id="case_02_data_drift_no_labels",
            description="Scenario A: Multi-feature covariate drift without arrived labels",
            expected_status=AlertStatus.WARNING,
            dd_rep=dd_det.detect(drift_feat, batch_id="case_02"),
            pd_rep=pd_det.detect(incoming_predictions=d_preds, incoming_probabilities=d_probs, batch_id="case_02"),
            dq_rep=dq_mon.detect(drift_feat, batch_id="case_02"),
            avail=avail_0,
            perf_rep=perf_rep_0,
            perf_met=perf_met_0,
        )
    )

    # 3. Prediction drift without input drift (Scenario E) -> WARNING
    clean_feat, c_preds, c_probs, c_recs = _score_df(sample_base, "p7c3")
    shifted_probs = np.clip(c_probs + 0.30, 0.0, 1.0)
    shifted_preds = (shifted_probs >= 0.5).astype(int)
    avail_c, perf_rep_c, perf_met_c = _eval_labels_subset(
        c_recs,
        [(rec.event_id, sample_base.iloc[i]["Churn"], 30.0) for i, rec in enumerate(c_recs)],
    )
    cases.append(
        _run_case(
            case_id="case_03_prediction_drift_only",
            description="Scenario E: Prediction probability shift without input feature drift",
            expected_status=AlertStatus.WARNING,
            dd_rep=dd_det.detect(clean_feat, batch_id="case_03"),
            pd_rep=pd_det.detect(incoming_predictions=shifted_preds, incoming_probabilities=shifted_probs, batch_id="case_03"),
            dq_rep=dq_mon.detect(clean_feat, batch_id="case_03"),
            avail=avail_c,
            perf_rep=perf_rep_c,
            perf_met=perf_met_c,
        )
    )

    # 4. Data quality issue (Scenario D) -> WARNING
    dq_df = sample_base.drop(columns=[config.data.target_column]).copy()
    dq_df.loc[dq_df.index[:30], "TotalCharges"] = None
    dq_df.loc[dq_df.index[:18], "Contract"] = "Legacy-Plan-Unknown"
    dq_df.loc[dq_df.index[:10], "tenure"] = -5
    cases.append(
        _run_case(
            case_id="case_04_data_quality_anomaly",
            description="Scenario D: Missing TotalCharges, invalid Contract category, out-of-range tenure",
            expected_status=AlertStatus.WARNING,
            dd_rep=dd_det.detect(clean_feat, batch_id="case_04"),
            pd_rep=pd_det.detect(incoming_predictions=c_preds, incoming_probabilities=c_probs, batch_id="case_04"),
            dq_rep=dq_mon.detect(dq_df, batch_id="case_04"),
            avail=avail_c,
            perf_rep=perf_rep_c,
            perf_met=perf_met_c,
        )
    )

    # 5. Labeled concept drift + covariate shift -> CRITICAL (Scenario B)
    inverted_labels = [
        (rec.event_id, "No" if sample_base.iloc[i]["Churn"] == "Yes" else "Yes", 45.0)
        for i, rec in enumerate(d_recs)
    ]
    avail_deg, perf_rep_deg, perf_met_deg = _eval_labels_subset(d_recs, inverted_labels)
    cases.append(
        _run_case(
            case_id="case_05_critical_labeled_degradation",
            description="Scenario B: Labeled performance degradation co-occurring with covariate shift",
            expected_status=AlertStatus.CRITICAL,
            dd_rep=dd_det.detect(drift_feat, batch_id="case_05"),
            pd_rep=pd_det.detect(incoming_predictions=d_preds, incoming_probabilities=d_probs, batch_id="case_05"),
            dq_rep=dq_mon.detect(drift_feat, batch_id="case_05"),
            avail=avail_deg,
            perf_rep=perf_rep_deg,
            perf_met=perf_met_deg,
        )
    )

    # 6. Apparent drop with insufficient label coverage (Scenario C) -> INSUFFICIENT_EVIDENCE
    partial_labels = [
        (rec.event_id, "No" if sample_base.iloc[i]["Churn"] == "Yes" else "Yes", 45.0)
        for i, rec in enumerate(c_recs[:18])
    ]  # 10% coverage < 20% threshold
    avail_part, perf_rep_part, perf_met_part = _eval_labels_subset(c_recs, partial_labels)
    cases.append(
        _run_case(
            case_id="case_06_insufficient_label_coverage",
            description="Scenario C: Apparent low metrics with 10% label coverage (162 pending excluded)",
            expected_status=AlertStatus.INSUFFICIENT_EVIDENCE,
            dd_rep=dd_det.detect(clean_feat, batch_id="case_06"),
            pd_rep=pd_det.detect(incoming_predictions=c_preds, incoming_probabilities=c_probs, batch_id="case_06"),
            dq_rep=dq_mon.detect(clean_feat, batch_id="case_06"),
            avail=avail_part,
            perf_rep=perf_rep_part,
            perf_met=perf_met_part,
        )
    )

    all_matched = all(c["status_match"] for c in cases)
    summary_payload = {
        "phase": "phase7_root_cause_validation_and_diagnostic_intelligence",
        "seed": seed,
        "total_cases": len(cases),
        "all_expected_statuses_matched": all_matched,
        "cases": cases,
    }

    out_json = (PROJECT_ROOT / output_json_path).resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    out_csv = (PROJECT_ROOT / output_csv_path).resolve()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "case_id",
        "expected_status",
        "actual_status",
        "status_match",
        "severity",
        "evidence_quality",
        "primary_contributing_signal",
        "secondary_contributing_signals",
        "top_affected_features",
        "affected_quality_columns",
        "requires_retraining_review",
        "recommendation_count",
    ]
    with out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in cases:
            writer.writerow(
                {
                    "case_id": row["case_id"],
                    "expected_status": row["expected_status"],
                    "actual_status": row["actual_status"],
                    "status_match": row["status_match"],
                    "severity": row["severity"],
                    "evidence_quality": row["evidence_quality"],
                    "primary_contributing_signal": row["primary_contributing_signal"] or "",
                    "secondary_contributing_signals": ";".join(row["secondary_contributing_signals"]),
                    "top_affected_features": ";".join(row["top_affected_features"]),
                    "affected_quality_columns": ";".join(row["affected_quality_columns"]),
                    "requires_retraining_review": row["requires_retraining_review"],
                    "recommendation_count": row["recommendation_count"],
                }
            )

    logger.info("Phase 7 diagnostic experiments completed: %d cases, all_matched=%s", len(cases), all_matched)
    return summary_payload


if __name__ == "__main__":
    run_phase7_experiments()
