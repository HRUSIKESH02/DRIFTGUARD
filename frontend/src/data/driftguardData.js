export const DASHBOARD_URL =
  import.meta.env.VITE_DASHBOARD_URL || "http://127.0.0.1:8501";

export const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || ""
).replace(/\/+$/, "");

export const FALLBACK_CROSS_MODEL_DATA = {
  run_id: "e85b546b",
  dataset: "IBM Telco Customer Churn",
  drifted_feature: "MonthlyCharges",
  drift_type: "SUDDEN",
  drift_magnitude: 2.0,
  drift_start_window: 3,
  total_windows: 7,
  total_stream_records: 1400,
  matched_post_labels: 680,
  total_post_predictions: 1000,
  label_coverage_pct: 68.0,
  shared_psi: 5.1791,
  ks_p_value: 0.0,
  summary: {
    most_affected: {
      model_name: "logistic_regression",
      display_name: "Logistic Regression",
      f1_change: -0.59292,
      degradation_pct: 100.0,
    },
    least_affected: {
      model_name: "xgboost",
      display_name: "XGBoost",
      f1_change: 0.040274,
      degradation_pct: -7.0479,
    },
    degraded_count: 1,
    improved_count: 4,
    shared_drift_count: 5,
  },
  models: [
    {
      model_name: "logistic_regression",
      short: "LR",
      display_name: "Logistic Regression",
      baseline_f1: 0.59292,
      post_f1: 0.0,
      f1_change: -0.59292,
      degradation_pct: 100.0,
      outcome: "DEGRADED",
      matched_labels: 680,
      post_predictions: 1000,
      alert: "CRITICAL",
      psi: 5.1791,
      latency_ms: 11.87,
      window_f1: [0.61, 0.58, 0.04, 0.0, 0.0, 0.0, 0.0],
    },
    {
      model_name: "random_forest",
      short: "RF",
      display_name: "Random Forest",
      baseline_f1: 0.538583,
      post_f1: 0.557864,
      f1_change: 0.019281,
      degradation_pct: -3.5799,
      outcome: "IMPROVED",
      matched_labels: 680,
      post_predictions: 1000,
      alert: "WARNING",
      psi: 5.1791,
      latency_ms: 12.4,
      window_f1: [0.58, 0.56, 0.55, 0.56, 0.55, 0.56, 0.56],
    },
    {
      model_name: "lightgbm",
      short: "LGBM",
      display_name: "LightGBM",
      baseline_f1: 0.545166,
      post_f1: 0.575269,
      f1_change: 0.030102,
      degradation_pct: -5.5217,
      outcome: "IMPROVED",
      matched_labels: 680,
      post_predictions: 1000,
      alert: "WARNING",
      psi: 5.1791,
      latency_ms: 11.55,
      window_f1: [0.58, 0.57, 0.57, 0.58, 0.57, 0.58, 0.58],
    },
    {
      model_name: "decision_tree",
      short: "DT",
      display_name: "Decision Tree",
      baseline_f1: 0.513644,
      post_f1: 0.546012,
      f1_change: 0.032369,
      degradation_pct: -6.3018,
      outcome: "IMPROVED",
      matched_labels: 680,
      post_predictions: 1000,
      alert: "WARNING",
      psi: 5.1791,
      latency_ms: 11.68,
      window_f1: [0.51, 0.52, 0.54, 0.55, 0.54, 0.55, 0.55],
    },
    {
      model_name: "xgboost",
      short: "XGB",
      display_name: "XGBoost",
      baseline_f1: 0.571429,
      post_f1: 0.611702,
      f1_change: 0.040274,
      degradation_pct: -7.0479,
      outcome: "IMPROVED",
      matched_labels: 680,
      post_predictions: 1000,
      alert: "WARNING",
      psi: 5.1791,
      latency_ms: 11.65,
      window_f1: [0.58, 0.59, 0.60, 0.61, 0.61, 0.62, 0.61],
    },
  ],
  activity: [
    {
      color: "bg-red-500",
      text: "CRITICAL escalated — Logistic Regression (ΔF1 -0.5929)",
      time: "Window 7",
    },
    {
      color: "bg-emerald-400",
      text: "XGBoost verified drift-resilient (ΔF1 +0.0403)",
      time: "Window 7",
    },
    {
      color: "bg-amber-400",
      text: "BH-FDR & KS shift detected — MonthlyCharges (PSI 5.18)",
      time: "Window 3",
    },
    {
      color: "bg-blue-400",
      text: "SQLite LabelStore matched 680 / 1,000 delayed labels",
      time: "68.0% cov",
    },
    {
      color: "bg-teal-400",
      text: "Schema & Data Quality gate passed (0 violations)",
      time: "Clean",
    },
  ],
};

export async function fetchLiveDriftGuardSnapshot() {
  try {
    const res = await fetch(`${API_BASE_URL}/api/cross-model-drift`, {
      signal: AbortSignal.timeout(4000),
    });
    if (!res.ok) return null;
    const json = await res.json();
    if (!json?.available || !Array.isArray(json.models) || json.models.length === 0) return null;
    return json;
  } catch {
    return null;
  }
}

export async function fetchLiveOverviewSnapshot() {
  try {
    const res = await fetch(`${API_BASE_URL}/api/live-summary`, {
      signal: AbortSignal.timeout(4000),
    });
    if (!res.ok) return null;
    const json = await res.json();
    if (typeof json?.window_count !== "number") return null;
    return json;
  } catch {
    return null;
  }
}
