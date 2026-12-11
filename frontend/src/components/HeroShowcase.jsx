import { useState } from "react";
import { motion } from "framer-motion";
import {
  Send,
  Sparkles,
  TrendingUp,
  CheckCircle2,
  Cpu,
  Database,
  Globe,
} from "lucide-react";

const SHORT_NAMES = {
  logistic_regression: "LR",
  decision_tree: "DT",
  random_forest: "RF",
  xgboost: "XGB",
  lightgbm: "LGBM",
};

const QUICK_PROMPTS = [
  "Why did Logistic Regression drop?",
  "Did XGBoost suffer degradation?",
  "Show label coverage status",
];

function getAssistantReply(query, models) {
  const q = query.toLowerCase();
  const lr = models.find((m) => m.model_name === "logistic_regression");
  const xgb = models.find((m) => m.model_name === "xgboost");
  if (q.includes("xgb") || q.includes("improve") || q.includes("resilient")) {
    return `XGBoost remained drift-resilient: ΔF1 ${xgb ? (xgb.f1_change >= 0 ? "+" : "") + xgb.f1_change.toFixed(4) : "+0.0403"} (Post F1 ${xgb?.post_f1.toFixed(3)} vs Base ${xgb?.baseline_f1.toFixed(3)}) across 680 matched labels.`;
  }
  if (q.includes("label") || q.includes("coverage")) {
    return "SQLite LabelStore matched 680 / 1,000 post-drift records (68.0% coverage, exceeding the 20% and 30-sample safety gates).";
  }
  return `MonthlyCharges shifted 2.0x (PSI 5.18, KS p=0.0). Logistic Regression dropped ΔF1 ${lr ? lr.f1_change.toFixed(4) : "-0.5929"} (-100%), while 4 tree/boosted models stayed resilient.`;
}

function buildSvgLinePoints(values) {
  const w = 280;
  const h = 88;
  const padX = 10;
  const padY = 10;
  const minV = 0.0;
  const maxV = 0.72;
  const stepX = (w - padX * 2) / Math.max(1, values.length - 1);

  const pts = values.map((v, i) => {
    const x = padX + i * stepX;
    const norm = Math.max(0, Math.min(1, (v - minV) / (maxV - minV)));
    const y = h - padY - norm * (h - padY * 2);
    return [x, y];
  });
  const linePath = pts.map(([x, y], idx) => `${idx === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
  const areaPath = `${linePath} L${pts[pts.length - 1][0].toFixed(1)},${h} L${pts[0][0].toFixed(1)},${h} Z`;
  return { pts, linePath, areaPath };
}

export default function HeroShowcase({ data, liveSummary }) {
  const models = data.models || [];
  const [activeModelKey, setActiveModelKey] = useState("xgboost");
  const [promptInput, setPromptInput] = useState("");
  const [assistantText, setAssistantText] = useState(
    "Confirmed: shared MonthlyCharges shift (PSI 5.18) triggered CRITICAL on Logistic Regression (ΔF1 -0.5929), while XGBoost gained +0.0403."
  );

  const activeModel = models.find((m) => m.model_name === activeModelKey) || models[0];
  const liveTrendF1 =
    liveSummary?.is_live &&
    Array.isArray(liveSummary?.performance_trend) &&
    liveSummary.performance_trend.length >= 2 &&
    activeModelKey === "xgboost"
      ? liveSummary.performance_trend.map((t) => Number(t.f1_score ?? 0))
      : null;
  const chartValues = liveTrendF1 || activeModel?.window_f1 || [0.58, 0.59, 0.6, 0.61, 0.61];
  const { pts, linePath, areaPath } = buildSvgLinePoints(chartValues);

  const handleAsk = (text) => {
    const trimmed = text.trim();
    if (!trimmed) return;
    setAssistantText(getAssistantReply(trimmed, models));
    setPromptInput("");
  };

  return (
    <div className="relative mx-auto w-full max-w-[740px] pt-2 pb-6 lg:pt-0 lg:pb-8">
      {/* Ambient orbital halo behind the dashboard frame */}
      <div className="pointer-events-none absolute -inset-6 rounded-full bg-[radial-gradient(circle_at_center,rgba(37,99,235,0.28),rgba(14,165,233,0.08)_45%,transparent_72%)] blur-2xl" />

      {/* TOP ROW: Intelligence Overview + RCA Assistant floating cleanly side-by-side */}
      <div className="relative z-10 grid grid-cols-1 items-start gap-3 lg:grid-cols-12">
        {/* 1. MAIN CENTER MOCKUP FRAME (Intelligence Overview) */}
        <motion.div
          initial={{ opacity: 0, y: 24, scale: 0.97 }}
          animate={{ opacity: 1, y: 0, scale: 1 }}
          transition={{ duration: 0.65, ease: "easeOut" }}
          className="dg-glass-panel relative rounded-2xl p-4 pb-7 sm:p-5 sm:pb-8 lg:col-span-8"
        >
        {/* Top chrome bar */}
        <div className="mb-4 flex items-center justify-between border-b border-slate-800/80 pb-3">
          <div className="flex items-center gap-2">
            <span className="h-2.5 w-2.5 rounded-full bg-slate-700" />
            <span className="text-[11px] font-semibold tracking-wider text-slate-300 uppercase">
              Intelligence Overview
            </span>
          </div>
          <div className="flex items-center gap-2">
            <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-0.5 text-[10px] font-semibold text-emerald-300">
              <span className="h-1.5 w-1.5 rounded-full bg-emerald-400 animate-pulse" />
              {liveSummary?.is_live ? `LIVE · WIN #${liveSummary.window_count}` : "LIVE"}
            </span>
          </div>
        </div>

        {/* 4 Mini KPI Tiles */}
        <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
          <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-2.5">
            <p className="text-[9px] font-semibold tracking-wider text-slate-400 uppercase">Models Tracked</p>
            <p className="mt-1 text-lg font-bold text-white">5 / 5</p>
            <p className="text-[10px] text-emerald-400">Identical splits</p>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-2.5">
            <p className="text-[9px] font-semibold tracking-wider text-slate-400 uppercase">Shared PSI</p>
            <p className="mt-1 text-lg font-bold text-white">{data.shared_psi.toFixed(2)}</p>
            <p className="text-[10px] text-amber-400">KS p = 0.000</p>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-2.5">
            <p className="text-[9px] font-semibold tracking-wider text-slate-400 uppercase">LogReg ΔF1</p>
            <p className="mt-1 text-lg font-bold text-red-400">-0.5929</p>
            <p className="text-[10px] text-red-400">Most affected</p>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-2.5">
            <p className="text-[9px] font-semibold tracking-wider text-slate-400 uppercase">
              {liveSummary?.is_live && liveSummary.latest_f1_score != null ? "Live F1 Score" : "XGBoost ΔF1"}
            </p>
            {liveSummary?.is_live && liveSummary.latest_f1_score != null ? (
              <>
                <p
                  className={`mt-1 text-lg font-bold ${
                    (liveSummary.f1_delta ?? 0) < -0.02
                      ? "text-red-400"
                      : "text-emerald-400"
                  }`}
                >
                  {liveSummary.latest_f1_score.toFixed(3)}
                </p>
                <p
                  className={`text-[10px] ${
                    (liveSummary.f1_delta ?? 0) < -0.02
                      ? "text-red-400"
                      : "text-emerald-400"
                  }`}
                >
                  {liveSummary.f1_delta != null
                    ? `${liveSummary.f1_delta >= 0 ? "↑ +" : "↓ "}${liveSummary.f1_delta.toFixed(3)} vs prev`
                    : `Acc ${liveSummary.latest_accuracy != null ? liveSummary.latest_accuracy.toFixed(3) : "—"}`}
                </p>
              </>
            ) : (
              <>
                <p className="mt-1 text-lg font-bold text-emerald-400">+0.0403</p>
                <p className="text-[10px] text-emerald-400">Most resilient</p>
              </>
            )}
          </div>
        </div>

        {/* Middle chart + pipeline status bars */}
        <div className="mt-3.5 grid grid-cols-1 gap-3 sm:grid-cols-12">
          <div className="rounded-xl border border-slate-800/90 bg-slate-950/65 p-3 sm:col-span-7">
            <div className="mb-1.5 flex items-center justify-between">
              <span className="text-[10px] font-semibold tracking-wider text-slate-400 uppercase">
                F1 Trajectory — {activeModel?.display_name}
              </span>
              <span className="font-mono-tech text-[10px] text-blue-400">
                W1–W7 ({activeModel?.outcome})
              </span>
            </div>

            <svg viewBox="0 0 280 88" className="h-24 w-full overflow-visible">
              <defs>
                <linearGradient id="dgAreaFill" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="#3B82F6" stopOpacity="0.38" />
                  <stop offset="100%" stopColor="#3B82F6" stopOpacity="0.0" />
                </linearGradient>
              </defs>
              {/* Drift start dashed line at Window 3 */}
              <line
                x1="96"
                y1="4"
                x2="96"
                y2="86"
                stroke="#F59E0B"
                strokeDasharray="3 3"
                strokeOpacity="0.45"
              />
              <path d={areaPath} fill="url(#dgAreaFill)" />
              <motion.path
                key={activeModel?.model_name}
                initial={{ pathLength: 0.2, opacity: 0.4 }}
                animate={{ pathLength: 1, opacity: 1 }}
                transition={{ duration: 0.55 }}
                d={linePath}
                fill="none"
                stroke={activeModel?.outcome === "DEGRADED" ? "#F87171" : "#60A5FA"}
                strokeWidth="2.4"
                strokeLinecap="round"
              />
              {pts.map(([cx, cy], idx) => (
                <circle
                  key={idx}
                  cx={cx}
                  cy={cy}
                  r="3"
                  fill={activeModel?.outcome === "DEGRADED" ? "#EF4444" : "#38BDF8"}
                  stroke="#050814"
                  strokeWidth="1.2"
                />
              ))}
            </svg>

            {/* Interactive Model Switcher Pills inside Main Mockup */}
            <div className="mt-2 flex flex-wrap gap-1.5">
              {models.map((m) => {
                const selected = m.model_name === activeModel?.model_name;
                return (
                  <button
                    key={m.model_name}
                    type="button"
                    onClick={() => setActiveModelKey(m.model_name)}
                    className={`rounded-md px-2 py-0.5 text-[10px] font-medium transition ${
                      selected
                        ? "bg-blue-600 text-white shadow-sm shadow-blue-500/40"
                        : "bg-slate-900 text-slate-400 hover:bg-slate-800 hover:text-slate-200"
                    }`}
                  >
                    {SHORT_NAMES[m.model_name] || m.short}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="rounded-xl border border-slate-800/90 bg-slate-950/65 p-3 sm:col-span-5">
            <p className="mb-2.5 text-[10px] font-semibold tracking-wider text-slate-400 uppercase">
              Signal Pipeline
            </p>
            <div className="space-y-2.5 text-[10px]">
              {[
                { label: "Data Drift (BH-FDR)", pct: "100%", bar: "w-full bg-gradient-to-r from-amber-500 to-orange-400" },
                { label: "Prediction Shift", pct: "94%", bar: "w-[94%] bg-gradient-to-r from-blue-500 to-cyan-400" },
                { label: "Data Quality", pct: "100%", bar: "w-full bg-gradient-to-r from-emerald-500 to-teal-400" },
                { label: "Label Matching", pct: "68%", bar: "w-[68%] bg-gradient-to-r from-indigo-500 to-purple-400" },
                { label: "Alert Gating", pct: "LIVE", bar: "w-[88%] bg-gradient-to-r from-sky-500 to-blue-400" },
              ].map((row) => (
                <div key={row.label}>
                  <div className="mb-1 flex justify-between text-slate-300">
                    <span>{row.label}</span>
                    <span className="font-mono-tech text-slate-400">{row.pct}</span>
                  </div>
                  <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                    <div className={`h-full rounded-full ${row.bar}`} />
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </motion.div>

      {/* 2. FLOATING TOP-RIGHT: DIAGNOSTIC ASSISTANT */}
      <motion.div
        initial={{ opacity: 0, x: 24, y: -12 }}
        animate={{ opacity: 1, x: 0, y: 0 }}
        transition={{ duration: 0.65, delay: 0.15 }}
        whileHover={{ y: -3 }}
        className="dg-glass-panel relative z-20 rounded-xl p-3.5 lg:col-span-4 lg:mt-3"
      >
        <div className="mb-2.5 flex items-center justify-between">
          <span className="flex items-center gap-1.5 text-[10px] font-semibold tracking-wider text-blue-300 uppercase">
            <Sparkles className="h-3 w-3 text-blue-400" />
            RCA Assistant
          </span>
          <span className="h-2 w-2 rounded-full bg-emerald-400" />
        </div>

        <div className="space-y-2 text-[11px]">
          <div className="rounded-lg border border-slate-800 bg-slate-900/90 p-2 text-slate-300">
            Drift anomaly on <span className="font-semibold text-white">MonthlyCharges</span>. Check F1 impact across all 5 models?
          </div>
          <div className="flex flex-wrap gap-1">
            {QUICK_PROMPTS.map((qp) => (
              <button
                key={qp}
                type="button"
                onClick={() => handleAsk(qp)}
                className="rounded-md border border-blue-500/30 bg-blue-600/20 px-2 py-1 text-left text-[10px] text-blue-200 transition hover:bg-blue-600/35"
              >
                {qp}
              </button>
            ))}
          </div>
          <div className="rounded-lg border border-emerald-500/20 bg-slate-950/90 p-2 text-[10.5px] leading-relaxed text-slate-200">
            {assistantText}
          </div>
        </div>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            handleAsk(promptInput);
          }}
          className="mt-2.5 flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-950 px-2 py-1"
        >
          <input
            type="text"
            value={promptInput}
            onChange={(e) => setPromptInput(e.target.value)}
            placeholder="Ask DriftGuard..."
            className="w-full bg-transparent text-[11px] text-slate-200 placeholder-slate-500 outline-none"
          />
          <button
            type="submit"
            aria-label="Ask diagnostic assistant"
            className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-blue-600 text-white hover:bg-blue-500"
          >
            <Send className="h-2.5 w-2.5" />
          </button>
        </form>
      </motion.div>
      </div>

      {/* 3. FLOATING BOTTOM ROW OVERLAP */}
      <div className="relative z-20 mt-4 grid grid-cols-1 gap-3 sm:grid-cols-12 lg:-mt-4 lg:px-2">
        {/* Bottom-Left: Automation & Alert Activity Feed */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.65, delay: 0.25 }}
          whileHover={{ y: -3 }}
          className="dg-glass-panel rounded-xl p-3.5 sm:col-span-6"
        >
          <div className="mb-2.5 flex items-center justify-between">
            <span className="text-[10px] font-semibold tracking-wider text-slate-300 uppercase">
              Monitoring Activity
            </span>
            <a href="#impact" className="text-[10px] font-medium text-blue-400 hover:text-blue-300">
              View all →
            </a>
          </div>
          <div className="space-y-2">
            {data.activity.slice(0, 4).map((item, idx) => (
              <div
                key={idx}
                className="flex items-start justify-between gap-2 border-b border-slate-800/60 pb-1.5 last:border-none last:pb-0 text-[10.5px]"
              >
                <div className="flex items-start gap-2">
                  <span className={`mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full ${item.color}`} />
                  <span className="text-slate-300 leading-snug">{item.text}</span>
                </div>
                <span className="font-mono-tech shrink-0 text-[9.5px] text-slate-500">
                  {item.time}
                </span>
              </div>
            ))}
          </div>
        </motion.div>

        {/* Bottom-Center: Cross-Model Vertical Bar Chart */}
        <motion.div
          initial={{ opacity: 0, y: 22 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.65, delay: 0.3 }}
          whileHover={{ y: -3 }}
          className="dg-glass-panel rounded-xl p-3.5 sm:col-span-4"
        >
          <div className="mb-2 flex items-center justify-between">
            <span className="text-[10px] font-semibold tracking-wider text-slate-300 uppercase">
              Post-Drift F1
            </span>
            <span className="text-[10px] text-cyan-400">680 lbls</span>
          </div>
          <div className="flex h-28 items-end justify-between gap-2 pt-3">
            {models.map((m) => {
              const heightPct = Math.max(10, Math.round(m.post_f1 * 145));
              const isDegraded = m.outcome === "DEGRADED";
              return (
                <div key={m.model_name} className="group flex flex-1 flex-col items-center gap-1">
                  <span className="font-mono-tech text-[9px] text-slate-400 group-hover:text-white">
                    {m.post_f1.toFixed(2)}
                  </span>
                  <div className="flex h-16 w-full items-end rounded-md bg-slate-900/70 p-0.5">
                    <motion.div
                      initial={{ height: 0 }}
                      animate={{ height: `${heightPct}%` }}
                      transition={{ duration: 0.7, delay: 0.2 }}
                      className={`w-full rounded ${
                        isDegraded
                          ? "bg-gradient-to-t from-red-600 to-rose-400"
                          : m.model_name === "xgboost"
                            ? "bg-gradient-to-t from-indigo-600 via-blue-500 to-cyan-400"
                            : "bg-gradient-to-t from-blue-700 to-blue-400"
                      }`}
                    />
                  </div>
                  <span className="font-mono-tech text-[9px] text-slate-400">{m.short}</span>
                </div>
              );
            })}
          </div>
        </motion.div>

        {/* Bottom-Right: Mini Telemetry Stack */}
        <motion.div
          initial={{ opacity: 0, x: 18, y: 18 }}
          animate={{ opacity: 1, x: 0, y: 0 }}
          transition={{ duration: 0.65, delay: 0.35 }}
          className="flex flex-col gap-2 sm:col-span-2"
        >
          <div className="dg-glass-panel rounded-xl p-2.5">
            <div className="flex items-center justify-between text-[9px] text-slate-400">
              <span>Best F1</span>
              <TrendingUp className="h-3 w-3 text-emerald-400" />
            </div>
            <p className="mt-1 font-mono-tech text-xs font-bold text-emerald-400">+0.0403</p>
            <p className="text-[9px] text-slate-500">XGBoost</p>
          </div>
          <div className="dg-glass-panel rounded-xl p-2.5">
            <div className="flex items-center justify-between text-[9px] text-slate-400">
              <span>Latency</span>
              <Cpu className="h-3 w-3 text-blue-400" />
            </div>
            <p className="mt-1 font-mono-tech text-xs font-bold text-white">11.5ms</p>
            <p className="text-[9px] text-slate-500">LightGBM</p>
          </div>
          <div className="dg-glass-panel rounded-xl p-2.5">
            <div className="flex items-center justify-between text-[9px] text-slate-400">
              <span>Labels</span>
              <Database className="h-3 w-3 text-cyan-400" />
            </div>
            <p className="mt-1 font-mono-tech text-xs font-bold text-emerald-300">LIVE</p>
            <p className="text-[9px] text-slate-500 flex items-center gap-1">
              <CheckCircle2 className="h-2.5 w-2.5 text-emerald-400" />
              SQLite
            </p>
          </div>
          <div className="dg-glass-panel hidden rounded-xl p-2 lg:block">
            <div className="flex items-center gap-1 text-[9px] text-slate-400">
              <Globe className="h-2.5 w-2.5 text-blue-400" />
              <span>Isolation</span>
            </div>
            <p className="mt-0.5 text-[9px] text-emerald-400">5/5 active</p>
          </div>
        </motion.div>
      </div>
    </div>
  );
}
