"""Reproducible Phase 6 multi-seed label-aware alert escalation benchmark.

Uses preserved immutable Phase 2-5 artifacts (never modifying originals):
- data/reference/WA_Fn-UseC_-Telco-Customer-Churn.csv (train split reference, test split pool)
- models/baseline_model.joblib (via SklearnModelAdapter)
- experiments/phase4_inputs/baseline_stream/stream_predictions.jsonl & stream_labels.jsonl
- experiments/baseline_evaluation.json

Evaluates across 5 deterministic Monte Carlo seeds (distinct held-out windows +
randomized controlled scenarios) plus the preserved real Phase 3 snapshot,
comparing:
- Baseline A: Single-signal raw alerting (3-state)
- Baseline B: Independent multi-signal raw alerting (3-state)
- Baseline C: Label-aware raw ablation (4-state with coverage gate, no BH-FDR/CI/persistence)
- Proposed DriftGuard: Full label-aware, BH-FDR, bootstrap CI, class-support, temporal framework
"""

from __future__ import annotations

import csv
from datetime import timedelta
import json
from pathlib import Path
import sys
from typing import Any, Optional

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

logger = get_logger("experiments.phase6")

_BENCHMARK_SEEDS = (101, 202, 303, 404, 505)


def _prepare_model_features(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = clean_telco_dataframe(df)
    drop_cols = [col for col in ("customerID", "Churn") if col in cleaned.columns]
    return cleaned.drop(columns=drop_cols)


def _baseline_a_single_signal(
    data_drift: Optional[DetectorReport],
    prediction_drift: Optional[DetectorReport],
    data_quality: Optional[DetectorReport],
    performance: Optional[DetectorReport],
) -> AlertStatus:
    """Baseline A: 3-state alert triggered by any single raw detector threshold."""
    if performance is not None and performance.detected:
        return AlertStatus.CRITICAL
    if any(
        rep is not None and rep.detected
        for rep in (data_drift, prediction_drift, data_quality)
    ):
        return AlertStatus.WARNING
    return AlertStatus.NORMAL


def _baseline_b_independent_multisignal(
    data_drift: Optional[DetectorReport],
    prediction_drift: Optional[DetectorReport],
    data_quality: Optional[DetectorReport],
    performance: Optional[DetectorReport],
) -> AlertStatus:
    """Baseline B: 3-state alert counting independent raw triggers without label gating."""
    triggered_count = sum(
        1
        for rep in (data_drift, prediction_drift, data_quality, performance)
        if rep is not None and rep.detected
    )
    if (performance is not None and performance.detected) or triggered_count >= 2:
        return AlertStatus.CRITICAL
    if triggered_count == 1:
        return AlertStatus.WARNING
    return AlertStatus.NORMAL


def _baseline_c_label_aware_ablation(
    data_drift: Optional[DetectorReport],
    prediction_drift: Optional[DetectorReport],
    data_quality: Optional[DetectorReport],
    availability: Optional[LabelAvailabilityReport],
    performance: Optional[DetectorReport],
    min_labeled_samples: int = 30,
) -> AlertStatus:
    """Baseline C (Ablation): 4-state label-aware raw policy WITHOUT BH-FDR, CI, or persistence.

    Isolates the incremental benefit of BH-FDR multiplicity control, bootstrap CI filtering,
    class-support guards, and temporal persistence in Proposed DriftGuard.
    """
    dd_on = bool(data_drift is not None and data_drift.detected)
    pd_on = bool(prediction_drift is not None and prediction_drift.detected)
    dq_on = bool(data_quality is not None and data_quality.detected)
    perf_on = bool(performance is not None and performance.detected)

    unlabeled_valid = any(
        rep is not None and rep.status != "insufficient_samples"
        for rep in (data_drift, prediction_drift, data_quality)
    )
    label_ok = bool(
        availability is not None
        and availability.coverage_sufficient
        and availability.labels_received >= min_labeled_samples
        and performance is not None
    )

    if dq_on:
        return AlertStatus.CRITICAL if (label_ok and perf_on) else AlertStatus.WARNING
    if label_ok:
        if perf_on:
            return AlertStatus.CRITICAL
        if dd_on or pd_on:
            return AlertStatus.WARNING
        return AlertStatus.NORMAL
    if not unlabeled_valid:
        return AlertStatus.INSUFFICIENT_EVIDENCE
    if dd_on or pd_on:
        return AlertStatus.WARNING
    return AlertStatus.INSUFFICIENT_EVIDENCE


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


def _compute_method_metrics(
    window_records: list[dict[str, Any]],
    method_key: str,
) -> dict[str, Any]:
    """Compute exact operational alerting metrics over a list of evaluated windows."""
    total = len(window_records)
    correct = sum(1 for w in window_records if w[method_key] == w["expected_status"])
    unnecessary_critical = sum(
        1
        for w in window_records
        if w[method_key] == AlertStatus.CRITICAL.value
        and w["expected_status"] != AlertStatus.CRITICAL.value
    )
    insufficient_freq = sum(
        1 for w in window_records if w[method_key] == AlertStatus.INSUFFICIENT_EVIDENCE.value
    )

    non_incident_windows = [
        w
        for w in window_records
        if w["expected_status"] in {AlertStatus.NORMAL.value, AlertStatus.INSUFFICIENT_EVIDENCE.value}
    ]
    false_alerts = sum(
        1
        for w in non_incident_windows
        if w[method_key] in {AlertStatus.WARNING.value, AlertStatus.CRITICAL.value}
    )
    false_alert_rate = (
        float(false_alerts / len(non_incident_windows)) if non_incident_windows else 0.0
    )

    tp = sum(
        1
        for w in window_records
        if w["expected_status"] in {AlertStatus.WARNING.value, AlertStatus.CRITICAL.value}
        and w[method_key] in {AlertStatus.WARNING.value, AlertStatus.CRITICAL.value}
    )
    fp = false_alerts
    fn = sum(
        1
        for w in window_records
        if w["expected_status"] in {AlertStatus.WARNING.value, AlertStatus.CRITICAL.value}
        and w[method_key] not in {AlertStatus.WARNING.value, AlertStatus.CRITICAL.value}
    )
    tn = len(non_incident_windows) - fp

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    return {
        "total_windows": total,
        "escalation_correctness": float(correct / total) if total > 0 else 0.0,
        "correct_count": correct,
        "false_alert_count": false_alerts,
        "false_alert_rate": false_alert_rate,
        "false_positive_rate": fpr,
        "incident_precision": precision,
        "incident_recall": recall,
        "incident_f1": f1,
        "unnecessary_critical_alerts": unnecessary_critical,
        "insufficient_evidence_count": insufficient_freq,
        "insufficient_evidence_frequency": float(insufficient_freq / total) if total > 0 else 0.0,
    }


def _aggregate_seed_metrics(per_seed: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Compute mean and standard deviation across Monte Carlo seeds."""
    metric_keys = (
        "escalation_correctness",
        "false_alert_rate",
        "false_positive_rate",
        "incident_precision",
        "incident_recall",
        "incident_f1",
        "unnecessary_critical_alerts",
        "insufficient_evidence_frequency",
    )
    summary: dict[str, dict[str, float]] = {}
    for key in metric_keys:
        vals = np.array([float(seed_res[key]) for seed_res in per_seed], dtype=float)
        summary[key] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }
    return summary


def run_all_phase6_experiments(
    config_path: Path = Path("configs/default_config.json"),
    output_json_path: Path = Path("experiments/phase6_escalation_experiments.json"),
    output_csv_path: Path = Path("experiments/phase6_baseline_comparison.csv"),
    seeds: tuple[int, ...] = _BENCHMARK_SEEDS,
) -> dict[str, Any]:
    """Run preserved-snapshot verification + multi-seed Monte Carlo benchmark."""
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
    held_out_pool_df = full_df.loc[split.X_test.index].copy()  # 1,409 untouched real held-out rows

    adapter = create_adapter(
        adapter_type=config.model.adapter_type,
        model_name=config.model.model_name,
    )
    adapter.load_model(config.model.model_path)

    eval_file = (PROJECT_ROOT / "experiments/baseline_evaluation.json").resolve()
    baseline_metrics = _load_baseline_metrics(eval_file)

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

    def _score_df(
        df: pd.DataFrame,
        prefix: str,
        base_iso: str = "2026-11-25T18:55:23+00:00",
    ) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, list[StoredPredictionRecord]]:
        feat_df = df.drop(columns=[config.data.target_column]) if config.data.target_column in df.columns else df.copy()
        out = adapter.predict_with_proba(_prepare_model_features(feat_df))
        preds_a = np.asarray(out.predictions).reshape(-1)
        probs_a = np.asarray(out.probabilities, dtype=float)[:, 1]
        base_dt = parse_iso_timestamp(base_iso)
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

    def _evaluate_window(
        engine: AlertEscalationEngine,
        seed: int,
        scenario_id: str,
        window_id: str,
        data_source: str,
        expected_status: AlertStatus,
        dd_rep: Optional[DetectorReport],
        pd_rep: Optional[DetectorReport],
        dq_rep: Optional[DetectorReport],
        avail: Optional[LabelAvailabilityReport],
        perf_rep: Optional[DetectorReport],
        perf_met: Any,
    ) -> dict[str, Any]:
        alert = engine.evaluate_window(
            batch_id=window_id,
            data_drift_report=dd_rep,
            prediction_drift_report=pd_rep,
            data_quality_report=dq_rep,
            availability_report=avail,
            performance_report=perf_rep,
            performance_metrics=perf_met,
        )
        return {
            "seed": seed,
            "scenario_id": scenario_id,
            "window_id": window_id,
            "data_source": data_source,
            "expected_status": expected_status.value,
            "baseline_a_status": _baseline_a_single_signal(dd_rep, pd_rep, dq_rep, perf_rep).value,
            "baseline_b_status": _baseline_b_independent_multisignal(dd_rep, pd_rep, dq_rep, perf_rep).value,
            "baseline_c_status": _baseline_c_label_aware_ablation(
                dd_rep,
                pd_rep,
                dq_rep,
                avail,
                perf_rep,
                min_labeled_samples=config.alerting.min_labeled_samples_for_performance,
            ).value,
            "driftguard_status": alert.status.value,
            "driftguard_severity": alert.severity.value,
            "transition": alert.transition,
            "is_duplicate_ongoing": alert.is_duplicate_ongoing,
            "requires_retraining_review": alert.requires_retraining_review,
            "triggering_signals": alert.triggering_signals,
        }

    # ------------------------------------------------------------------
    # Part 1: Evaluate the exact preserved Phase 3 real historical stream
    # ------------------------------------------------------------------
    p3_preds_file = (
        PROJECT_ROOT / "experiments/phase4_inputs/baseline_stream/stream_predictions.jsonl"
    ).resolve()
    p3_labels_file = (
        PROJECT_ROOT / "experiments/phase4_inputs/baseline_stream/stream_labels.jsonl"
    ).resolve()
    p3_pred_rows = [json.loads(l) for l in p3_preds_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    p3_label_rows = [json.loads(l) for l in p3_labels_file.read_text(encoding="utf-8").splitlines() if l.strip()]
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
                class_probabilities=r.get("class_probabilities"),
            )
        )
        for r in p3_pred_rows
    ]
    p3_avail, p3_perf, p3_met = _eval_labels_subset(
        p3_stored, [(r["event_id"], r["ground_truth_label"], 0.0) for r in p3_label_rows]
    )
    preserved_snapshot_check = _evaluate_window(
        AlertEscalationEngine(config=config.alerting, pipeline_id="preserved", model_id="xgb_v1"),
        seed=0,
        scenario_id="preserved_phase3_baseline",
        window_id="phase3_snapshot_200",
        data_source="real_phase3_preserved_stream",
        expected_status=AlertStatus.NORMAL,
        dd_rep=dd_det.detect(p3_df, batch_id="phase3_snapshot"),
        pd_rep=pd_det.detect(incoming_predictions=p3_preds, incoming_probabilities=p3_probs, batch_id="phase3_snapshot"),
        dq_rep=dq_mon.detect(p3_df, batch_id="phase3_snapshot"),
        avail=p3_avail,
        perf_rep=p3_perf,
        perf_met=p3_met,
    )

    # ------------------------------------------------------------------
    # Part 2: Multi-seed Monte Carlo benchmark with distinct held-out windows
    # ------------------------------------------------------------------
    all_windows: list[dict[str, Any]] = []
    per_seed_summaries: dict[int, dict[str, Any]] = {}

    for seed in seeds:
        rng = np.random.default_rng(seed)

        def _draw_real_window(n: int = 200) -> pd.DataFrame:
            return held_out_pool_df.sample(n=n, replace=False, random_state=int(rng.integers(0, 1_000_000)))

        def _make_covariate_shift(base_df: pd.DataFrame) -> pd.DataFrame:
            shifted = base_df.copy()
            shifted["Contract"] = rng.choice(
                ["Month-to-month", "One year", "Two year"], size=len(shifted), p=[0.88, 0.07, 0.05]
            )
            shifted["InternetService"] = rng.choice(
                ["Fiber optic", "DSL", "No"], size=len(shifted), p=[0.82, 0.13, 0.05]
            )
            return shifted

        def _make_strong_shift(base_df: pd.DataFrame) -> pd.DataFrame:
            strong = _make_covariate_shift(base_df)
            strong["tenure"] = rng.integers(1, 6, size=len(strong))
            strong["MonthlyCharges"] = np.round(rng.uniform(85.0, 118.0, size=len(strong)), 2)
            strong["TotalCharges"] = np.round(strong["tenure"] * strong["MonthlyCharges"], 2).astype(str)
            strong["PaymentMethod"] = "Electronic check"
            strong["OnlineSecurity"] = "No"
            strong["TechSupport"] = "No"
            return strong

        seed_windows: list[dict[str, Any]] = []

        # 1. Distinct real reference-like held-out window + real Churn labels (NORMAL)
        w1_raw = _draw_real_window(200)
        w1_feat, w1_preds, w1_probs, w1_recs = _score_df(w1_raw, f"s{seed}_scn01")
        w1_labels = [(w1_recs[i].event_id, w1_raw.iloc[i]["Churn"], 10.0) for i in range(len(w1_raw))]
        av1, pf1, pm1 = _eval_labels_subset(w1_recs, w1_labels)
        seed_windows.append(
            _evaluate_window(
                AlertEscalationEngine(config=config.alerting),
                seed, "scn_01_normal_reference_like", f"s{seed}_scn01",
                "real_held_out_subsample", AlertStatus.NORMAL,
                dd_det.detect(w1_feat, batch_id=f"s{seed}_scn01"),
                pd_det.detect(incoming_predictions=w1_preds, incoming_probabilities=w1_probs, batch_id=f"s{seed}_scn01"),
                dq_mon.detect(w1_feat, batch_id=f"s{seed}_scn01"),
                av1, pf1, pm1,
            )
        )

        # 2. Covariate drift without performance degradation (well-calibrated outcomes -> accuracy & AUC healthy)
        w2_raw = _draw_real_window(200)
        w2_shifted = _make_covariate_shift(w2_raw)
        w2_feat, w2_preds, w2_probs, w2_recs = _score_df(w2_shifted, f"s{seed}_scn02")
        # Draw calibrated outcomes from model probabilities so both accuracy & ROC-AUC remain healthy
        cal_y = rng.binomial(1, np.clip(w2_probs, 0.05, 0.95))
        w2_labels = [(w2_recs[i].event_id, "Yes" if int(cal_y[i]) == 1 else "No", 30.0) for i in range(len(w2_recs))]
        av2, pf2, pm2 = _eval_labels_subset(w2_recs, w2_labels)
        # Isolate covariate shift without prediction shift using reference-like w1 predictions
        seed_windows.append(
            _evaluate_window(
                AlertEscalationEngine(config=config.alerting),
                seed, "scn_02_data_drift_no_perf_drop", f"s{seed}_scn02",
                "controlled_synthetic_covariate_shift", AlertStatus.WARNING,
                dd_det.detect(w2_feat, batch_id=f"s{seed}_scn02"),
                pd_det.detect(incoming_predictions=w1_preds, incoming_probabilities=w1_probs, batch_id=f"s{seed}_scn02"),
                dq_mon.detect(w2_feat, batch_id=f"s{seed}_scn02"),
                av2, pf2, pm2,
            )
        )

        # 3. Prediction drift without sufficient labels (0% coverage -> WARNING)
        w3_raw = _draw_real_window(200)
        w3_strong = _make_strong_shift(w3_raw)
        w3_feat, w3_preds, w3_probs, w3_recs = _score_df(w3_strong, f"s{seed}_scn03")
        av3, pf3, pm3 = _eval_labels_subset(w3_recs, [])
        seed_windows.append(
            _evaluate_window(
                AlertEscalationEngine(config=config.alerting),
                seed, "scn_03_pred_drift_unlabeled", f"s{seed}_scn03",
                "controlled_synthetic_prediction_shift", AlertStatus.WARNING,
                dd_det.detect(w1_feat, batch_id=f"s{seed}_scn03"),
                pd_det.detect(incoming_predictions=w3_preds, incoming_probabilities=w3_probs, batch_id=f"s{seed}_scn03"),
                dq_mon.detect(w1_feat, batch_id=f"s{seed}_scn03"),
                av3, pf3, pm3,
            )
        )

        # 4. Data drift + prediction drift together without labels (1 window -> WARNING)
        seed_windows.append(
            _evaluate_window(
                AlertEscalationEngine(config=config.alerting),
                seed, "scn_04_data_and_pred_drift_unlabeled", f"s{seed}_scn04",
                "controlled_synthetic_multi_drift", AlertStatus.WARNING,
                dd_det.detect(w3_feat, batch_id=f"s{seed}_scn04"),
                pd_det.detect(incoming_predictions=w3_preds, incoming_probabilities=w3_probs, batch_id=f"s{seed}_scn04"),
                dq_mon.detect(w3_feat, batch_id=f"s{seed}_scn04"),
                av3, pf3, pm3,
            )
        )

        # 5. Genuine performance degradation with 100% labels (concept shift -> CRITICAL)
        w5_raw = _draw_real_window(200)
        w5_strong = _make_strong_shift(w5_raw)
        w5_feat, w5_preds, w5_probs, w5_recs = _score_df(w5_strong, f"s{seed}_scn05")
        deg_flip = rng.random(len(w5_recs)) < 0.58
        deg_labels = [
            (
                w5_recs[i].event_id,
                ("No" if int(w5_preds[i]) == 1 else "Yes") if deg_flip[i] else ("Yes" if int(w5_preds[i]) == 1 else "No"),
                120.0,
            )
            for i in range(len(w5_recs))
        ]
        av5, pf5, pm5 = _eval_labels_subset(w5_recs, deg_labels)
        seed_windows.append(
            _evaluate_window(
                AlertEscalationEngine(config=config.alerting),
                seed, "scn_05_genuine_perf_degradation_labeled", f"s{seed}_scn05",
                "controlled_synthetic_concept_shift", AlertStatus.CRITICAL,
                dd_det.detect(w5_feat, batch_id=f"s{seed}_scn05"),
                pd_det.detect(incoming_predictions=w5_preds, incoming_probabilities=w5_probs, batch_id=f"s{seed}_scn05"),
                dq_mon.detect(w5_feat, batch_id=f"s{seed}_scn05"),
                av5, pf5, pm5,
            )
        )

        # 6. Partial 10% degraded labels on distinct reference-like batch -> INSUFFICIENT_EVIDENCE
        w6_raw = _draw_real_window(200)
        w6_feat, w6_preds, w6_probs, w6_recs = _score_df(w6_raw, f"s{seed}_scn06")
        partial_idx = rng.choice(len(w6_recs), size=20, replace=False)
        partial_deg = [
            (w6_recs[int(i)].event_id, "No" if int(w6_preds[int(i)]) == 1 else "Yes", 150.0)
            for i in partial_idx
        ]
        av6, pf6, pm6 = _eval_labels_subset(w6_recs, partial_deg)
        seed_windows.append(
            _evaluate_window(
                AlertEscalationEngine(config=config.alerting),
                seed, "scn_06_perf_degradation_partial_labels", f"s{seed}_scn06",
                "controlled_partial_10pct_labels", AlertStatus.INSUFFICIENT_EVIDENCE,
                dd_det.detect(w6_feat, batch_id=f"s{seed}_scn06"),
                pd_det.detect(incoming_predictions=w6_preds, incoming_probabilities=w6_probs, batch_id=f"s{seed}_scn06"),
                dq_mon.detect(w6_feat, batch_id=f"s{seed}_scn06"),
                av6, pf6, pm6,
            )
        )

        # 7. Data quality corruption -> WARNING
        w7_raw = _draw_real_window(200)
        w7_bad, w7_preds, w7_probs, w7_recs = _score_df(w7_raw, f"s{seed}_scn07")
        corrupt_pos = rng.choice(len(w7_bad), size=30, replace=False)
        w7_bad.iloc[corrupt_pos[:10], w7_bad.columns.get_loc("gender")] = None
        w7_bad.iloc[corrupt_pos[10:20], w7_bad.columns.get_loc("Contract")] = "Lifetime"
        w7_bad.iloc[corrupt_pos[20:25], w7_bad.columns.get_loc("MonthlyCharges")] = -25.0
        w7_bad.iloc[corrupt_pos[25:30], w7_bad.columns.get_loc("TotalCharges")] = "INVALID_CHARGE"
        w7_labels = [(w7_recs[i].event_id, w7_raw.iloc[i]["Churn"], 20.0) for i in range(len(w7_raw))]
        av7, pf7, pm7 = _eval_labels_subset(w7_recs, w7_labels)
        seed_windows.append(
            _evaluate_window(
                AlertEscalationEngine(config=config.alerting),
                seed, "scn_07_data_quality_corruption", f"s{seed}_scn07",
                "controlled_synthetic_quality_corruption", AlertStatus.WARNING,
                dd_det.detect(w7_bad, batch_id=f"s{seed}_scn07"),
                pd_det.detect(incoming_predictions=w7_preds, incoming_probabilities=w7_probs, batch_id=f"s{seed}_scn07"),
                dq_mon.detect(w7_bad, batch_id=f"s{seed}_scn07"),
                av7, pf7, pm7,
            )
        )

        # 8. Temporary mild numerical noise below practical effect & BH-FDR -> NORMAL
        w8_raw = _draw_real_window(200)
        w8_jitter, w8_preds, w8_probs, w8_recs = _score_df(w8_raw, f"s{seed}_scn08")
        w8_jitter["MonthlyCharges"] = np.maximum(
            0.0,
            pd.to_numeric(w8_jitter["MonthlyCharges"]) + rng.normal(0.0, 0.5, size=len(w8_jitter)),
        ).round(2)
        w8_labels = [(w8_recs[i].event_id, w8_raw.iloc[i]["Churn"], 15.0) for i in range(len(w8_raw))]
        av8, pf8, pm8 = _eval_labels_subset(w8_recs, w8_labels)
        seed_windows.append(
            _evaluate_window(
                AlertEscalationEngine(config=config.alerting),
                seed, "scn_08_isolated_minor_noise", f"s{seed}_scn08",
                "controlled_negligible_noise_on_real", AlertStatus.NORMAL,
                dd_det.detect(w8_jitter, batch_id=f"s{seed}_scn08"),
                pd_det.detect(incoming_predictions=w8_preds, incoming_probabilities=w8_probs, batch_id=f"s{seed}_scn08"),
                dq_mon.detect(w8_jitter, batch_id=f"s{seed}_scn08"),
                av8, pf8, pm8,
            )
        )

        # 9. Persistent unlabeled multi-signal drift across 3 windows (distinct draws -> NORMAL -> WARNING -> CRITICAL -> dup)
        with AlertHistoryStore(db_path=":memory:", pipeline_id=f"s{seed}", model_id="xgb") as h9:
            eng9 = AlertEscalationEngine(config=config.alerting, history_store=h9, pipeline_id=f"s{seed}", model_id="xgb")
            w9_b = _draw_real_window(200)
            w9_b_f, w9_b_p, w9_b_pr, w9_b_r = _score_df(w9_b, f"s{seed}_w9b")
            w9_b_av, w9_b_pf, w9_b_pm = _eval_labels_subset(w9_b_r, [(w9_b_r[i].event_id, w9_b.iloc[i]["Churn"], 10.0) for i in range(len(w9_b))])
            seed_windows.append(
                _evaluate_window(
                    eng9, seed, "scn_09_persistent_drift_multi_window", f"s{seed}_scn09_w1",
                    "real_held_out_subsample", AlertStatus.NORMAL,
                    dd_det.detect(w9_b_f), pd_det.detect(incoming_predictions=w9_b_p, incoming_probabilities=w9_b_pr),
                    dq_mon.detect(w9_b_f), w9_b_av, w9_b_pf, w9_b_pm,
                )
            )
            for k, exp_status in enumerate((AlertStatus.WARNING, AlertStatus.CRITICAL, AlertStatus.CRITICAL), start=2):
                wk_raw = _make_strong_shift(_draw_real_window(200))
                wk_f, wk_p, wk_pr, wk_r = _score_df(wk_raw, f"s{seed}_w9_{k}")
                wk_av, wk_pf, wk_pm = _eval_labels_subset(wk_r, [])
                seed_windows.append(
                    _evaluate_window(
                        eng9, seed, "scn_09_persistent_drift_multi_window", f"s{seed}_scn09_w{k}",
                        "controlled_multi_window_persistence", exp_status,
                        dd_det.detect(wk_f), pd_det.detect(incoming_predictions=wk_p, incoming_probabilities=wk_pr),
                        dq_mon.detect(wk_f), wk_av, wk_pf, wk_pm,
                    )
                )

        # 10. Recovery after drift disappears (distinct drift window -> distinct clean recovery window)
        with AlertHistoryStore(db_path=":memory:", pipeline_id=f"s{seed}_rec", model_id="xgb") as h10:
            eng10 = AlertEscalationEngine(config=config.alerting, history_store=h10, pipeline_id=f"s{seed}_rec", model_id="xgb")
            w10_clean = _draw_real_window(200)
            w10_f, w10_p, w10_pr, w10_r = _score_df(w10_clean, f"s{seed}_w10c")
            w10_av, w10_pf, w10_pm = _eval_labels_subset(w10_r, [(w10_r[i].event_id, w10_clean.iloc[i]["Churn"], 10.0) for i in range(len(w10_clean))])
            seed_windows.append(
                _evaluate_window(
                    eng10, seed, "scn_10_recovery_after_drift", f"s{seed}_scn10_w1",
                    "controlled_synthetic_covariate_shift", AlertStatus.WARNING,
                    dd_det.detect(w2_feat), pd_det.detect(incoming_predictions=w1_preds, incoming_probabilities=w1_probs),
                    dq_mon.detect(w2_feat), av2, pf2, pm2,
                )
            )
            seed_windows.append(
                _evaluate_window(
                    eng10, seed, "scn_10_recovery_after_drift", f"s{seed}_scn10_w2",
                    "real_held_out_subsample", AlertStatus.NORMAL,
                    dd_det.detect(w10_f), pd_det.detect(incoming_predictions=w10_p, incoming_probabilities=w10_pr),
                    dq_mon.detect(w10_f), w10_av, w10_pf, w10_pm,
                )
            )

        # 11. Delayed labels arriving over 3 distinct windows (0% -> 15% -> 80% revealing degradation)
        with AlertHistoryStore(db_path=":memory:", pipeline_id=f"s{seed}_del", model_id="xgb") as h11:
            eng11 = AlertEscalationEngine(config=config.alerting, history_store=h11, pipeline_id=f"s{seed}_del", model_id="xgb")
            for k, (cov_count, src_tag, shift_mode, exp_st) in enumerate(
                [
                    (0, "controlled_delayed_labels_0pct", False, AlertStatus.INSUFFICIENT_EVIDENCE),
                    (30, "controlled_delayed_labels_15pct", False, AlertStatus.INSUFFICIENT_EVIDENCE),
                    (160, "controlled_delayed_labels_80pct", True, AlertStatus.CRITICAL),
                ],
                start=1,
            ):
                base11 = _draw_real_window(200)
                if shift_mode:
                    base11 = _make_strong_shift(base11)
                f11, p11, pr11, r11 = _score_df(base11, f"s{seed}_w11_{k}")
                if cov_count == 0:
                    lbl_sub = []
                elif not shift_mode:
                    lbl_sub = [(r11[i].event_id, base11.iloc[i]["Churn"], 60.0) for i in range(cov_count)]
                else:
                    flips = rng.random(cov_count) < 0.60
                    lbl_sub = [
                        (
                            r11[i].event_id,
                            ("No" if int(p11[i]) == 1 else "Yes") if flips[i] else ("Yes" if int(p11[i]) == 1 else "No"),
                            180.0,
                        )
                        for i in range(cov_count)
                    ]
                av11, pf11, pm11 = _eval_labels_subset(r11, lbl_sub)
                seed_windows.append(
                    _evaluate_window(
                        eng11, seed, "scn_11_delayed_labels_progression", f"s{seed}_scn11_w{k}",
                        src_tag, exp_st,
                        dd_det.detect(f11), pd_det.detect(incoming_predictions=p11, incoming_probabilities=pr11),
                        dq_mon.detect(f11), av11, pf11, pm11,
                    )
                )

        # 12. Insufficient evidence (distinct small sample n=10 + 10% labels)
        w12_raw = _draw_real_window(10)
        w12_f, w12_p, w12_pr, w12_r = _score_df(w12_raw, f"s{seed}_scn12")
        av12, pf12, pm12 = _eval_labels_subset(w12_r, [(w12_r[0].event_id, w12_raw.iloc[0]["Churn"], 20.0)])
        seed_windows.append(
            _evaluate_window(
                AlertEscalationEngine(config=config.alerting),
                seed, "scn_12_insufficient_evidence", f"s{seed}_scn12",
                "real_held_out_small_slice", AlertStatus.INSUFFICIENT_EVIDENCE,
                dd_det.detect(w12_f), pd_det.detect(incoming_predictions=w12_p, incoming_probabilities=w12_pr),
                dq_mon.detect(w12_f), av12, pf12, pm12,
            )
        )

        per_seed_summaries[seed] = {
            "Baseline_A_Single_Signal": _compute_method_metrics(seed_windows, "baseline_a_status"),
            "Baseline_B_Independent_Multi_Signal": _compute_method_metrics(seed_windows, "baseline_b_status"),
            "Baseline_C_Label_Aware_Ablation": _compute_method_metrics(seed_windows, "baseline_c_status"),
            "Proposed_DriftGuard": _compute_method_metrics(seed_windows, "driftguard_status"),
        }
        all_windows.extend(seed_windows)

    method_names = (
        "Baseline_A_Single_Signal",
        "Baseline_B_Independent_Multi_Signal",
        "Baseline_C_Label_Aware_Ablation",
        "Proposed_DriftGuard",
    )
    aggregate_benchmark = {
        method: _aggregate_seed_metrics([per_seed_summaries[s][method] for s in seeds])
        for method in method_names
    }
    pooled_benchmark = {
        "Baseline_A_Single_Signal": _compute_method_metrics(all_windows, "baseline_a_status"),
        "Baseline_B_Independent_Multi_Signal": _compute_method_metrics(all_windows, "baseline_b_status"),
        "Baseline_C_Label_Aware_Ablation": _compute_method_metrics(all_windows, "baseline_c_status"),
        "Proposed_DriftGuard": _compute_method_metrics(all_windows, "driftguard_status"),
    }

    payload = {
        "phase": "phase6_multi_seed_alert_escalation_benchmark",
        "seeds": list(seeds),
        "windows_per_seed": len(all_windows) // len(seeds),
        "total_monte_carlo_windows": len(all_windows),
        "preserved_snapshot_verification": preserved_snapshot_check,
        "aggregate_across_seeds": aggregate_benchmark,
        "pooled_across_all_windows": pooled_benchmark,
        "per_seed_metrics": {str(s): per_seed_summaries[s] for s in seeds},
        "windows": all_windows,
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

    with out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "seed",
                "scenario_id",
                "window_id",
                "data_source",
                "expected_status",
                "baseline_a_status",
                "baseline_b_status",
                "baseline_c_status",
                "driftguard_status",
                "driftguard_severity",
                "transition",
                "is_duplicate_ongoing",
                "requires_retraining_review",
                "triggering_signals",
            ],
        )
        writer.writeheader()
        for w in all_windows:
            writer.writerow(
                {
                    "seed": w["seed"],
                    "scenario_id": w["scenario_id"],
                    "window_id": w["window_id"],
                    "data_source": w["data_source"],
                    "expected_status": w["expected_status"],
                    "baseline_a_status": w["baseline_a_status"],
                    "baseline_b_status": w["baseline_b_status"],
                    "baseline_c_status": w["baseline_c_status"],
                    "driftguard_status": w["driftguard_status"],
                    "driftguard_severity": w["driftguard_severity"],
                    "transition": w["transition"],
                    "is_duplicate_ongoing": w["is_duplicate_ongoing"],
                    "requires_retraining_review": w["requires_retraining_review"],
                    "triggering_signals": ",".join(w["triggering_signals"]),
                }
            )

    logger.info("Saved updated Phase 6 multi-seed JSON to %s and CSV to %s.", out_json, out_csv)
    return payload


if __name__ == "__main__":
    res = run_all_phase6_experiments()
    print("=== PRESERVED PHASE 3 REAL SNAPSHOT CHECK ===")
    print(json.dumps(res["preserved_snapshot_verification"], indent=2))
    print("=== MULTI-SEED AGGREGATE (MEAN +/- STD ACROSS 5 SEEDS) ===")
    print(json.dumps(res["aggregate_across_seeds"], indent=2))
    print("=== POOLED METRICS (90 WINDOWS TOTAL) ===")
    print(json.dumps(res["pooled_across_all_windows"], indent=2))
