import { useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { AlertTriangle, TrendingUp, CheckCircle2, Filter } from "lucide-react";

const FILTERS = ["All Models", "Degraded Only", "Improved / Resilient"];

export default function DriftImpactSection({ data }) {
  const [filter, setFilter] = useState("All Models");

  const filteredModels = (data.models || []).filter((m) => {
    if (filter === "Degraded Only") return m.outcome === "DEGRADED";
    if (filter === "Improved / Resilient") return m.outcome !== "DEGRADED";
    return true;
  });

  return (
    <section id="impact" className="relative py-16 sm:py-22 border-b border-slate-800/60">
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        <div className="flex flex-col gap-5 sm:flex-row sm:items-end sm:justify-between">
          <div>
            <span className="inline-flex items-center gap-1.5 rounded-full border border-blue-500/25 bg-blue-500/10 px-3 py-1 text-[11px] font-semibold tracking-wider text-blue-300 uppercase">
              Same Data Drift · Different Model Impact
            </span>
            <h2 className="mt-3 text-2xl font-bold tracking-tight text-white sm:text-3xl">
              Cross-Model Drift Impact Comparison
            </h2>
            <p className="mt-2 max-w-2xl text-sm text-slate-400">
              Identical <span className="font-semibold text-slate-200">{data.drifted_feature}</span>{" "}
              ({data.drift_magnitude.toFixed(1)}x {data.drift_type}) injection across all five classifiers
              and {data.matched_post_labels} identical post-drift ground-truth labels.
            </p>
          </div>

          {/* Interactive Filter Pills */}
          <div className="inline-flex items-center gap-1.5 rounded-xl border border-slate-800 bg-slate-900/70 p-1">
            <Filter className="ml-2 h-3.5 w-3.5 text-slate-500" />
            {FILTERS.map((f) => {
              const active = f === filter;
              return (
                <button
                  key={f}
                  type="button"
                  onClick={() => setFilter(f)}
                  className={`rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                    active
                      ? "bg-blue-600 text-white shadow shadow-blue-600/30"
                      : "text-slate-400 hover:text-white"
                  }`}
                >
                  {f}
                </button>
              );
            })}
          </div>
        </div>

        {/* Summary Cards */}
        <div className="mt-8 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div className="dg-glass-panel rounded-xl p-4 border-l-2 border-l-red-500">
            <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Most Affected Model
            </p>
            <p className="mt-1.5 text-lg font-bold text-red-400">
              {data.summary.most_affected.display_name}
            </p>
            <p className="mt-1 font-mono-tech text-xs text-slate-300">
              ΔF1 {data.summary.most_affected.f1_change.toFixed(4)} (Deg +{data.summary.most_affected.degradation_pct.toFixed(1)}%)
            </p>
          </div>

          <div className="dg-glass-panel rounded-xl p-4 border-l-2 border-l-emerald-500">
            <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Least Affected Model
            </p>
            <p className="mt-1.5 text-lg font-bold text-emerald-400">
              {data.summary.least_affected.display_name}
            </p>
            <p className="mt-1 font-mono-tech text-xs text-slate-300">
              ΔF1 +{data.summary.least_affected.f1_change.toFixed(4)} (Deg {data.summary.least_affected.degradation_pct.toFixed(1)}%)
            </p>
          </div>

          <div className="dg-glass-panel rounded-xl p-4 border-l-2 border-l-blue-500">
            <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Shared Drift Exposure
            </p>
            <p className="mt-1.5 text-lg font-bold text-blue-300">5 / 5 Models</p>
            <p className="mt-1 font-mono-tech text-xs text-slate-400">
              Max PSI {data.shared_psi.toFixed(4)} · KS p=0.000
            </p>
          </div>

          <div className="dg-glass-panel rounded-xl p-4 border-l-2 border-l-indigo-500">
            <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Model-Specific Degradation
            </p>
            <p className="mt-1.5 text-lg font-bold text-white">
              {data.summary.degraded_count} / 5 Degraded
            </p>
            <p className="mt-1 font-mono-tech text-xs text-slate-400">
              {data.summary.improved_count} remained drift-resilient
            </p>
          </div>
        </div>

        {/* Interactive Comparison Table + Visual F1 Bars */}
        <div className="dg-glass-panel mt-6 overflow-hidden rounded-2xl">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-slate-800 bg-slate-900/60 text-[11px] font-semibold tracking-wider text-slate-400 uppercase">
                <tr>
                  <th className="px-5 py-3.5">Model</th>
                  <th className="px-4 py-3.5">Baseline F1</th>
                  <th className="px-4 py-3.5">Post-Drift F1</th>
                  <th className="px-4 py-3.5">F1 Change (Post − Base)</th>
                  <th className="px-4 py-3.5">Degradation (%)</th>
                  <th className="px-4 py-3.5">Matched Labels</th>
                  <th className="px-4 py-3.5">Outcome</th>
                  <th className="px-5 py-3.5 w-44">Before vs After F1</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                <AnimatePresence mode="popLayout">
                  {filteredModels.map((m) => {
                    const isDegraded = m.outcome === "DEGRADED";
                    return (
                      <motion.tr
                        key={m.model_name}
                        layout
                        initial={{ opacity: 0, y: 8 }}
                        animate={{ opacity: 1, y: 0 }}
                        exit={{ opacity: 0, y: -8 }}
                        transition={{ duration: 0.25 }}
                        className="transition-colors hover:bg-slate-900/50"
                      >
                        <td className="px-5 py-4 font-semibold text-white">
                          <div className="flex items-center gap-2">
                            <span className="inline-flex h-6 w-10 items-center justify-center rounded bg-slate-800 font-mono-tech text-[10px] text-blue-300">
                              {m.short}
                            </span>
                            <span>{m.display_name}</span>
                          </div>
                        </td>
                        <td className="px-4 py-4 font-mono-tech text-slate-300">
                          {m.baseline_f1.toFixed(4)}
                        </td>
                        <td className="px-4 py-4 font-mono-tech font-semibold text-white">
                          {m.post_f1.toFixed(4)}
                        </td>
                        <td
                          className={`px-4 py-4 font-mono-tech font-semibold ${
                            isDegraded ? "text-red-400" : "text-emerald-400"
                          }`}
                        >
                          {m.f1_change >= 0 ? "+" : ""}
                          {m.f1_change.toFixed(4)}
                        </td>
                        <td
                          className={`px-4 py-4 font-mono-tech ${
                            isDegraded ? "text-red-400" : "text-emerald-400"
                          }`}
                        >
                          {m.degradation_pct >= 0 ? "+" : ""}
                          {m.degradation_pct.toFixed(2)}%
                        </td>
                        <td className="px-4 py-4 font-mono-tech text-xs text-slate-400">
                          {m.matched_labels} / {m.post_predictions}
                        </td>
                        <td className="px-4 py-4">
                          <span
                            className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
                              isDegraded
                                ? "bg-red-500/15 text-red-300 ring-1 ring-red-500/30"
                                : "bg-emerald-500/15 text-emerald-300 ring-1 ring-emerald-500/30"
                            }`}
                          >
                            {isDegraded ? (
                              <AlertTriangle className="h-3 w-3" />
                            ) : (
                              <CheckCircle2 className="h-3 w-3" />
                            )}
                            {m.outcome}
                          </span>
                        </td>
                        <td className="px-5 py-4">
                          <div className="space-y-1">
                            <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                              <div
                                className="h-full rounded-full bg-indigo-400"
                                style={{ width: `${Math.round(m.baseline_f1 * 100)}%` }}
                              />
                            </div>
                            <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                              <div
                                className={`h-full rounded-full ${
                                  isDegraded ? "bg-red-500" : "bg-emerald-400"
                                }`}
                                style={{ width: `${Math.max(4, Math.round(m.post_f1 * 100))}%` }}
                              />
                            </div>
                          </div>
                        </td>
                      </motion.tr>
                    );
                  })}
                </AnimatePresence>
              </tbody>
            </table>
          </div>
          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-800/80 bg-slate-950/60 px-5 py-3 text-xs text-slate-500">
            <span className="flex items-center gap-1.5">
              <TrendingUp className="h-3.5 w-3.5 text-blue-400" />
              Formulas: F1 Change = Post-drift F1 − Baseline F1 · Degradation (%) = ((Baseline − Post) / Baseline) × 100
            </span>
            <span>Indigo bar: Baseline F1 · Emerald / Red bar: Post-Drift F1</span>
          </div>
        </div>
      </div>
    </section>
  );
}
