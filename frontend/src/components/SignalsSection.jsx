import { motion } from "framer-motion";
import { Radar, Activity, ShieldAlert, Database, SearchCheck } from "lucide-react";

const SIGNALS = [
  {
    id: "01",
    title: "Data Drift (BH-FDR)",
    desc: "Two-sample KS tests, Chi-Square categorical tests, PSI (≥0.25), and Benjamini-Hochberg multiplicity correction prevent spurious drift alarms.",
    metric: "PSI 5.18 · KS p=0.0",
    icon: Radar,
    accent: "text-blue-400 border-blue-500/30 bg-blue-500/10",
  },
  {
    id: "02",
    title: "Prediction Shift",
    desc: "Monitors predicted churn class rates and confidence distribution shifts independently of input features so silent calibration breaks surface early.",
    metric: "Score 0.6088 (LR)",
    icon: Activity,
    accent: "text-cyan-400 border-cyan-500/30 bg-cyan-500/10",
  },
  {
    id: "03",
    title: "Data Quality & Schema",
    desc: "Strict column typing, missing-value rate thresholds, categorical range checks, and rejected malformed record quarantining before inference.",
    metric: "0 Schema Failures",
    icon: ShieldAlert,
    accent: "text-emerald-400 border-emerald-500/30 bg-emerald-500/10",
  },
  {
    id: "04",
    title: "SQLite Delayed Labels",
    desc: "Matches out-of-order delayed ground-truth labels cleanly by event ID; gates performance evaluation with INSUFFICIENT_EVIDENCE until coverage meets thresholds.",
    metric: "680 / 1,000 Matched",
    icon: Database,
    accent: "text-indigo-400 border-indigo-500/30 bg-indigo-500/10",
  },
  {
    id: "05",
    title: "Non-Causal Root Cause",
    desc: "Synthesizes feature shift, prediction skew, label coverage, and alert history into ranked, evidence-bounded diagnostic recommendations.",
    metric: "5-Level Escalation",
    icon: SearchCheck,
    accent: "text-purple-400 border-purple-500/30 bg-purple-500/10",
  },
];

export default function SignalsSection() {
  return (
    <section id="signals" className="relative py-16 sm:py-22 border-b border-slate-800/60">
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        <div id="architecture" className="max-w-2xl">
          <span className="inline-flex items-center gap-1.5 rounded-full border border-indigo-500/25 bg-indigo-500/10 px-3 py-1 text-[11px] font-semibold tracking-wider text-indigo-300 uppercase">
            Multi-Signal Label-Aware Architecture
          </span>
          <h2 className="mt-3 text-2xl font-bold tracking-tight text-white sm:text-3xl">
            Distinguish Input Shift From Actual Performance Loss
          </h2>
          <p className="mt-2 text-sm text-slate-400">
            Every model maintains isolated SQLite label stores, monitoring state logs, and
            five-level alert history so data drift alone never fabricates degraded accuracy.
          </p>
        </div>

        <div className="mt-10 grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-3">
          {SIGNALS.map((sig, idx) => {
            const Icon = sig.icon;
            return (
              <motion.div
                key={sig.id}
                initial={{ opacity: 0, y: 18 }}
                whileInView={{ opacity: 1, y: 0 }}
                viewport={{ once: true, amount: 0.25 }}
                transition={{ duration: 0.45, delay: idx * 0.06 }}
                whileHover={{ y: -4 }}
                className="dg-glass-panel rounded-2xl p-5 flex flex-col justify-between"
              >
                <div>
                  <div className="flex items-center justify-between">
                    <span className={`flex h-9 w-9 items-center justify-center rounded-xl border ${sig.accent}`}>
                      <Icon className="h-4.5 w-4.5" />
                    </span>
                    <span className="font-mono-tech text-xs text-slate-500">{sig.id}</span>
                  </div>
                  <h3 className="mt-4 text-base font-bold text-white">{sig.title}</h3>
                  <p className="mt-2 text-xs leading-relaxed text-slate-400">{sig.desc}</p>
                </div>
                <div className="mt-4 pt-3 border-t border-slate-800/80 flex items-center justify-between text-[11px]">
                  <span className="text-slate-500">Observed Telemetry</span>
                  <span className="font-mono-tech font-semibold text-blue-300">{sig.metric}</span>
                </div>
              </motion.div>
            );
          })}
        </div>
      </div>
    </section>
  );
}
