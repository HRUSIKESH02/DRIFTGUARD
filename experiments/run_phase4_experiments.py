"""Reproducible Phase 4 multi-signal drift detection experiments for DriftGuard.

Uses:
- Reference baseline: training split (60%, random_state=42) of
  data/reference/WA_Fn-UseC_-Telco-Customer-Churn.csv
- Preserved Phase 3 incoming stream:
  experiments/phase4_inputs/baseline_stream/stream_predictions.jsonl
- Trained baseline model: models/baseline_model.joblib (loaded via SklearnModelAdapter)

Clearly separates real Phase 3 records from controlled synthetic shifts.
"""

from __future__ import annotations

import csv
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
from src.core import ConfigManager, get_logger, setup_logging
from src.data import TelcoChurnDataLoader, build_telco_churn_schema
from src.monitoring import (
    DataDriftDetector,
    DataQualityMonitor,
    DetectorReport,
    PredictionDriftDetector,
)
from src.training import (
    clean_telco_dataframe,
    prepare_telco_features_and_target,
    stratified_train_val_test_split,
)

logger = get_logger("experiments.phase4")


def load_preserved_phase3_stream(
    jsonl_path: Path,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, list[str]]:
    """Load immutable Phase 3 predictions JSONL into DataFrame + predictions + probabilities."""
    if not jsonl_path.exists():
        raise FileNotFoundError(
            f"Preserved Phase 3 stream file not found at '{jsonl_path}'."
        )
    records = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    features_df = pd.DataFrame([row["customer_features"] for row in records])
    predictions = np.array([row["prediction"] for row in records])
    probabilities = np.array([row["prediction_probability"] for row in records], dtype=float)
    event_ids = [str(row["event_id"]) for row in records]
    return features_df, predictions, probabilities, event_ids


def _prepare_model_features(df: pd.DataFrame) -> pd.DataFrame:
    """Clean numeric strings and strip ID/target columns before model inference."""
    cleaned = clean_telco_dataframe(df)
    drop_cols = [col for col in ("customerID", "Churn") if col in cleaned.columns]
    return cleaned.drop(columns=drop_cols)


def _summarize_experiment(
    experiment_id: str,
    title: str,
    data_source: str,
    data_drift: DetectorReport,
    prediction_drift: DetectorReport,
    data_quality: DetectorReport,
    notes: str = "",
) -> dict[str, Any]:
    return {
        "experiment_id": experiment_id,
        "title": title,
        "data_source": data_source,
        "notes": notes,
        "data_drift": data_drift.to_dict(),
        "prediction_drift": prediction_drift.to_dict(),
        "data_quality": data_quality.to_dict(),
    }


def run_all_experiments(
    config_path: Path = Path("configs/default_config.json"),
    preserved_stream_path: Path = Path(
        "experiments/phase4_inputs/baseline_stream/stream_predictions.jsonl"
    ),
    output_json_path: Path = Path("experiments/phase4_drift_experiments.json"),
    output_csv_path: Path = Path("experiments/phase4_drift_summary.csv"),
) -> dict[str, Any]:
    """Execute all 6 reproducible Phase 4 experiments and persist structured results."""
    cfg_manager = ConfigManager(project_root=PROJECT_ROOT)
    config = cfg_manager.load(config_path)
    setup_logging(config=config.logging, logs_dir=config.paths.logs_dir)

    stream_file = (
        preserved_stream_path
        if preserved_stream_path.is_absolute()
        else (PROJECT_ROOT / preserved_stream_path).resolve()
    )

    # 1. Load reference dataset & take the exact Phase 2 training split as baseline reference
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

    # 2. Load saved baseline model via SklearnModelAdapter
    adapter = create_adapter(
        adapter_type=config.model.adapter_type,
        model_name=config.model.model_name,
    )
    adapter.load_model(config.model.model_path)

    # 3. Load preserved Phase 3 incoming stream (200 held-out real records)
    phase3_df, phase3_preds, phase3_probs, _ = load_preserved_phase3_stream(stream_file)

    # 4. Initialize the three independent detectors from config
    incoming_schema = build_telco_churn_schema(
        require_target=False,
        allow_missing_total_charges=config.data.allow_missing_total_charges,
    )
    data_drift_detector = DataDriftDetector(
        reference_data=reference_df,
        schema=incoming_schema,
        ignore_columns=(config.data.target_column,),
        p_value_threshold=config.monitoring.data_drift_threshold,
        practical_threshold=config.monitoring.min_effect_size,
        min_sample_size=config.monitoring.min_sample_size,
    )
    prediction_drift_detector = PredictionDriftDetector(
        p_value_threshold=config.monitoring.prediction_drift_threshold,
        practical_threshold=config.monitoring.min_effect_size,
        min_sample_size=config.monitoring.min_sample_size,
    )
    prediction_drift_detector.fit_from_adapter(
        adapter=adapter,
        reference_features=reference_df,
        feature_preparer=_prepare_model_features,
    )
    data_quality_monitor = DataQualityMonitor(
        schema=incoming_schema,
        missing_rate_threshold=config.monitoring.missing_rate_threshold,
        invalid_rate_threshold=config.monitoring.invalid_rate_threshold,
        min_sample_size=config.monitoring.min_sample_size,
    )

    experiments: list[dict[str, Any]] = []

    # Experiment 1: Real Phase 3 held-out stream (reference-like, no intentional shift)
    exp1_dd = data_drift_detector.detect(phase3_df, batch_id="exp1_reference_like")
    exp1_pd = prediction_drift_detector.detect(
        incoming_predictions=phase3_preds,
        incoming_probabilities=phase3_probs,
        batch_id="exp1_reference_like",
    )
    exp1_dq = data_quality_monitor.detect(phase3_df, batch_id="exp1_reference_like")
    experiments.append(
        _summarize_experiment(
            experiment_id="exp_1_reference_like",
            title="Reference-Like Real Stream (No Intentional Shift)",
            data_source="real_phase3_preserved_stream",
            data_drift=exp1_dd,
            prediction_drift=exp1_pd,
            data_quality=exp1_dq,
            notes="Exact 200 records & model outputs preserved from Phase 3 stream_predictions.jsonl.",
        )
    )

    # Experiment 2: Controlled numerical feature shift (schema-valid)
    num_shift_df = phase3_df.copy()
    num_shift_df["MonthlyCharges"] = (
        pd.to_numeric(num_shift_df["MonthlyCharges"], errors="coerce") + 35.0
    ).round(2)
    num_shift_df["tenure"] = np.maximum(0, num_shift_df["tenure"].astype(int) - 18)
    tc_numeric = pd.to_numeric(
        num_shift_df["TotalCharges"].replace(r"^\s*$", np.nan, regex=True), errors="coerce"
    )
    num_shift_df["TotalCharges"] = np.where(
        tc_numeric.isna(),
        " ",
        np.maximum(0.0, num_shift_df["tenure"] * num_shift_df["MonthlyCharges"]).round(2).astype(str),
    )
    exp2_dd = data_drift_detector.detect(num_shift_df, batch_id="exp2_numeric_shift")
    exp2_pd = prediction_drift_detector.detect(
        adapter=adapter,
        incoming_features=num_shift_df,
        feature_preparer=_prepare_model_features,
        batch_id="exp2_numeric_shift",
    )
    exp2_dq = data_quality_monitor.detect(num_shift_df, batch_id="exp2_numeric_shift")
    experiments.append(
        _summarize_experiment(
            experiment_id="exp_2_numerical_shift",
            title="Controlled Numerical Feature Distribution Shift",
            data_source="controlled_synthetic_shift_from_phase3",
            data_drift=exp2_dd,
            prediction_drift=exp2_pd,
            data_quality=exp2_dq,
            notes="Synthetic +35.0 MonthlyCharges and -18 tenure shift preserving valid schema.",
        )
    )

    # Experiment 3: Controlled categorical feature shift (schema-valid)
    rng = np.random.default_rng(42)
    cat_shift_df = phase3_df.copy()
    cat_shift_df["Contract"] = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=len(cat_shift_df),
        p=[0.90, 0.05, 0.05],
    )
    cat_shift_df["InternetService"] = rng.choice(
        ["Fiber optic", "DSL", "No"],
        size=len(cat_shift_df),
        p=[0.85, 0.10, 0.05],
    )
    exp3_dd = data_drift_detector.detect(cat_shift_df, batch_id="exp3_categorical_shift")
    exp3_pd = prediction_drift_detector.detect(
        adapter=adapter,
        incoming_features=cat_shift_df,
        feature_preparer=_prepare_model_features,
        batch_id="exp3_categorical_shift",
    )
    exp3_dq = data_quality_monitor.detect(cat_shift_df, batch_id="exp3_categorical_shift")
    experiments.append(
        _summarize_experiment(
            experiment_id="exp_3_categorical_shift",
            title="Controlled Categorical Feature Distribution Shift",
            data_source="controlled_synthetic_shift_from_phase3",
            data_drift=exp3_dd,
            prediction_drift=exp3_pd,
            data_quality=exp3_dq,
            notes="Synthetic shift toward Month-to-month Contract (90%) and Fiber optic InternetService (85%).",
        )
    )

    # Experiment 4: Prediction distribution shift (high-churn shift scored by XGBoost adapter)
    pred_shift_df = cat_shift_df.copy()
    pred_shift_df["tenure"] = rng.integers(1, 6, size=len(pred_shift_df))
    pred_shift_df["MonthlyCharges"] = np.round(
        rng.uniform(85.0, 118.0, size=len(pred_shift_df)), 2
    )
    pred_shift_df["TotalCharges"] = np.round(
        pred_shift_df["tenure"] * pred_shift_df["MonthlyCharges"], 2
    ).astype(str)
    pred_shift_df["PaymentMethod"] = "Electronic check"
    pred_shift_df["OnlineSecurity"] = "No"
    pred_shift_df["TechSupport"] = "No"

    exp4_dd = data_drift_detector.detect(pred_shift_df, batch_id="exp4_prediction_shift")
    exp4_pd = prediction_drift_detector.detect(
        adapter=adapter,
        incoming_features=pred_shift_df,
        feature_preparer=_prepare_model_features,
        batch_id="exp4_prediction_shift",
    )
    exp4_dq = data_quality_monitor.detect(pred_shift_df, batch_id="exp4_prediction_shift")
    experiments.append(
        _summarize_experiment(
            experiment_id="exp_4_prediction_shift",
            title="Prediction Distribution Shift (High-Risk Profile)",
            data_source="controlled_synthetic_shift_from_phase3",
            data_drift=exp4_dd,
            prediction_drift=exp4_pd,
            data_quality=exp4_dq,
            notes="Multi-driver churn-risk shift scored by saved baseline_model.joblib via SklearnModelAdapter.",
        )
    )

    # Experiment 5: Missing and invalid input values
    quality_bad_df = phase3_df.copy()
    corrupt_indices = quality_bad_df.index[:30]
    quality_bad_df.loc[corrupt_indices[:10], "gender"] = None
    quality_bad_df.loc[corrupt_indices[10:20], "Contract"] = "Lifetime"
    quality_bad_df.loc[corrupt_indices[20:25], "MonthlyCharges"] = -25.0
    quality_bad_df.loc[corrupt_indices[25:30], "TotalCharges"] = "INVALID_CHARGE"

    exp5_dd = data_drift_detector.detect(quality_bad_df, batch_id="exp5_quality_anomalies")
    # Also score only valid subset or skip prediction check for invalid rows? Score clean subset safely
    exp5_pd = prediction_drift_detector.detect(
        incoming_predictions=phase3_preds,
        incoming_probabilities=phase3_probs,
        batch_id="exp5_quality_anomalies",
    )
    exp5_dq = data_quality_monitor.detect(quality_bad_df, batch_id="exp5_quality_anomalies")
    experiments.append(
        _summarize_experiment(
            experiment_id="exp_5_missing_and_invalid",
            title="Missing Values, Unexpected Categories, and Invalid Numerics",
            data_source="controlled_synthetic_quality_corruption",
            data_drift=exp5_dd,
            prediction_drift=exp5_pd,
            data_quality=exp5_dq,
            notes="Injected 10 null gender, 10 invalid Contract, 5 negative MonthlyCharges, 5 non-numeric TotalCharges.",
        )
    )

    # Experiment 6: Insufficient sample sizes (n=10 real Phase 3 records < min_sample_size=30)
    small_n = 10
    small_df = phase3_df.iloc[:small_n].copy()
    exp6_dd = data_drift_detector.detect(small_df, batch_id="exp6_insufficient_samples")
    exp6_pd = prediction_drift_detector.detect(
        incoming_predictions=phase3_preds[:small_n],
        incoming_probabilities=phase3_probs[:small_n],
        batch_id="exp6_insufficient_samples",
    )
    exp6_dq = data_quality_monitor.detect(small_df, batch_id="exp6_insufficient_samples")
    experiments.append(
        _summarize_experiment(
            experiment_id="exp_6_insufficient_samples",
            title="Insufficient Sample Size Boundary Check (n=10)",
            data_source="real_phase3_preserved_stream_slice",
            data_drift=exp6_dd,
            prediction_drift=exp6_pd,
            data_quality=exp6_dq,
            notes=f"First {small_n} real Phase 3 records tested against min_sample_size={config.monitoring.min_sample_size}.",
        )
    )

    payload = {
        "phase": "phase4_multi_signal_drift_detection",
        "reference_dataset": str(config.data.reference_file),
        "reference_split_rows": int(len(reference_df)),
        "preserved_stream_file": str(stream_file),
        "preserved_stream_rows": int(len(phase3_df)),
        "model_path": str(config.model.model_path),
        "monitoring_config": {
            "data_drift_threshold": config.monitoring.data_drift_threshold,
            "prediction_drift_threshold": config.monitoring.prediction_drift_threshold,
            "missing_rate_threshold": config.monitoring.missing_rate_threshold,
            "invalid_rate_threshold": config.monitoring.invalid_rate_threshold,
            "min_effect_size": config.monitoring.min_effect_size,
            "min_sample_size": config.monitoring.min_sample_size,
        },
        "experiments": experiments,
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
    for exp in experiments:
        for detector_key in ("data_drift", "prediction_drift", "data_quality"):
            rep = exp[detector_key]
            csv_rows.append(
                {
                    "experiment_id": exp["experiment_id"],
                    "data_source": exp["data_source"],
                    "detector": rep["detector_name"],
                    "sample_size": rep["sample_size"],
                    "detected": rep["detected"],
                    "status": rep["status"],
                    "severity": rep["severity"],
                    "summary_score": round(float(rep["summary_score"]), 6),
                    "explanation": rep["explanation"],
                }
            )

    with out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "experiment_id",
                "data_source",
                "detector",
                "sample_size",
                "detected",
                "status",
                "severity",
                "summary_score",
                "explanation",
            ],
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    logger.info("Saved Phase 4 experiment JSON to %s and summary CSV to %s.", out_json, out_csv)
    return payload


if __name__ == "__main__":
    result = run_all_experiments()
    compact_rows = []
    for exp in result["experiments"]:
        compact_rows.append(
            {
                "experiment_id": exp["experiment_id"],
                "data_source": exp["data_source"],
                "data_drift": {
                    "detected": exp["data_drift"]["detected"],
                    "status": exp["data_drift"]["status"],
                    "drifted_features": exp["data_drift"]["metadata"]["drifted_features"],
                    "minor_statistical_features": exp["data_drift"]["metadata"][
                        "minor_statistical_features"
                    ],
                },
                "prediction_drift": {
                    "detected": exp["prediction_drift"]["detected"],
                    "status": exp["prediction_drift"]["status"],
                    "summary_score": round(exp["prediction_drift"]["summary_score"], 4),
                    "checks": [
                        {
                            "signal": c["signal_name"],
                            "p_value": c["p_value"],
                            "effect_size": c["effect_size"],
                            "status": c["status"],
                            "detected": c["detected"],
                        }
                        for c in exp["prediction_drift"]["checks"]
                    ],
                },
                "data_quality": {
                    "detected": exp["data_quality"]["detected"],
                    "status": exp["data_quality"]["status"],
                    "severity": exp["data_quality"]["severity"],
                    "summary_score": round(exp["data_quality"]["summary_score"], 4),
                },
            }
        )
    print(json.dumps(compact_rows, indent=2))
