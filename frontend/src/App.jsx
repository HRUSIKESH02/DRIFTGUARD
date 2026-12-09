import { useEffect, useState } from "react";
import {
  FALLBACK_CROSS_MODEL_DATA,
  fetchLiveDriftGuardSnapshot,
  fetchLiveOverviewSnapshot,
} from "./data/driftguardData";
import Navbar from "./components/Navbar";
import Hero from "./components/Hero";
import DriftImpactSection from "./components/DriftImpactSection";
import SignalsSection from "./components/SignalsSection";
import Footer from "./components/Footer";

const SHORT_CODE = {
  logistic_regression: "LR",
  decision_tree: "DT",
  random_forest: "RF",
  xgboost: "XGB",
  lightgbm: "LGBM",
};

function mergeApiPayload(apiJson) {
  if (!apiJson?.models?.length) return FALLBACK_CROSS_MODEL_DATA;
  const trendsByModel = {};
  for (const row of apiJson.window_trends || []) {
    trendsByModel[row.model_name] ??= [];
    trendsByModel[row.model_name].push(row.f1_score ?? 0);
  }
  const models = apiJson.models.map((m) => {
    const deg = m.degradation || {};
    const post = m.post_drift || {};
    const eff = m.efficiency || {};
    const postM = post.metrics || {};
    return {
      model_name: m.model_name,
      short: SHORT_CODE[m.model_name] || m.model_name.slice(0, 4).toUpperCase(),
      display_name: m.display_name,
      baseline_f1: deg.baseline_f1 ?? m.baseline_metrics?.f1_score ?? 0,
      post_f1: deg.post_drift_f1 ?? postM.f1_score ?? 0,
      f1_change: deg.f1_change ?? 0,
      degradation_pct: deg.performance_degradation_pct ?? 0,
      outcome: deg.outcome || "INSUFFICIENT_EVIDENCE",
      matched_labels: post.matched_labels ?? 0,
      post_predictions: post.total_predictions ?? 1000,
      alert: post.alert_status || "NORMAL",
      psi: post.max_psi ?? 0,
      latency_ms: eff.mean_latency_ms_per_record ?? 0,
      window_f1: (trendsByModel[m.model_name] || []).slice(0, 7),
    };
  });

  const sum = apiJson.summary || {};
  const most = sum.most_affected_model || FALLBACK_CROSS_MODEL_DATA.summary.most_affected;
  const least = sum.least_affected_model || FALLBACK_CROSS_MODEL_DATA.summary.least_affected;

  return {
    ...FALLBACK_CROSS_MODEL_DATA,
    run_id: apiJson.run_id || FALLBACK_CROSS_MODEL_DATA.run_id,
    total_stream_records: apiJson.total_stream_records || FALLBACK_CROSS_MODEL_DATA.total_stream_records,
    summary: {
      most_affected: {
        ...most,
        degradation_pct: most.performance_degradation_pct ?? most.degradation_pct,
      },
      least_affected: {
        ...least,
        degradation_pct: least.performance_degradation_pct ?? least.degradation_pct,
      },
      degraded_count: (sum.degraded_models || []).length,
      improved_count: (sum.improved_models || []).length,
      shared_drift_count: (sum.shared_data_drift_models || []).length,
    },
    models,
  };
}

export default function App() {
  const [data, setData] = useState(FALLBACK_CROSS_MODEL_DATA);
  const [liveSummary, setLiveSummary] = useState(null);
  const [isLiveApi, setIsLiveApi] = useState(false);

  useEffect(() => {
    let cancelled = false;

    const refreshLiveTelemetry = async () => {
      const [crossPayload, overviewPayload] = await Promise.all([
        fetchLiveDriftGuardSnapshot(),
        fetchLiveOverviewSnapshot(),
      ]);
      if (cancelled) return;
      if (crossPayload) {
        setData(mergeApiPayload(crossPayload));
        setIsLiveApi(true);
      }
      if (overviewPayload) {
        setLiveSummary(overviewPayload);
        setIsLiveApi(true);
        if (overviewPayload.is_live && overviewPayload.window_count > 0) {
          const cov =
            overviewPayload.label_coverage_pct != null
              ? `${Number(overviewPayload.label_coverage_pct).toFixed(1)}%`
              : "pending";
          const liveFeed = [
            {
              color:
                overviewPayload.latest_alert_status === "CRITICAL"
                  ? "bg-red-400"
                  : overviewPayload.latest_alert_status === "WARNING"
                  ? "bg-amber-400"
                  : "bg-emerald-400",
              text: `Shared live stream @ ${overviewPayload.latest_window_id || `Win #${overviewPayload.window_count}`} (${overviewPayload.total_events_processed ?? 0} events)`,
              time: overviewPayload.latest_alert_status || "LIVE",
            },
            {
              color: "bg-blue-400",
              text: `SQLite LabelStore synced ${overviewPayload.labels_received ?? 0} delayed labels`,
              time: `${cov} cov`,
            },
            ...FALLBACK_CROSS_MODEL_DATA.activity.slice(0, 2),
          ];
          setData((prev) => ({ ...prev, activity: liveFeed }));
        }
      }
    };

    refreshLiveTelemetry();
    const timer = setInterval(refreshLiveTelemetry, 10000);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, []);

  return (
    <div className="min-h-screen bg-[#050814] text-slate-100">
      <Navbar isLiveApi={isLiveApi} liveSummary={liveSummary} />
      <main>
        <Hero data={data} liveSummary={liveSummary} />
        <DriftImpactSection data={data} />
        <SignalsSection />
      </main>
      <Footer />
    </div>
  );
}
