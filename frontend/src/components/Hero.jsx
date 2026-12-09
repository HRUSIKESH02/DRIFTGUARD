import { motion } from "framer-motion";
import { ArrowRight, Play, Star } from "lucide-react";
import { DASHBOARD_URL } from "../data/driftguardData";
import HeroShowcase from "./HeroShowcase";

const MODEL_CHIPS = ["LR", "DT", "RF", "XG", "LG"];

const FEATURE_BADGES = [
  "Label-Gated Escalation",
  "BH-FDR Multiplicity",
  "5-Model Isolation",
  "Non-Causal Diagnostics",
];

export default function Hero({ data, liveSummary }) {
  return (
    <section
      id="platform"
      className="dg-hero-grid relative overflow-hidden border-b border-slate-800/70 pt-10 pb-16 sm:pt-14 sm:pb-24"
    >
      <div className="mx-auto grid max-w-7xl grid-cols-1 items-center gap-12 px-4 sm:px-6 lg:grid-cols-12 lg:gap-10 lg:px-8">
        {/* LEFT COLUMN */}
        <motion.div
          initial={{ opacity: 0, x: -24 }}
          animate={{ opacity: 1, x: 0 }}
          transition={{ duration: 0.6, ease: "easeOut" }}
          className="lg:col-span-5"
        >
          {/* Eyebrow pill */}
          <div className="mb-6 inline-flex items-center gap-2 rounded-full border border-blue-500/30 bg-blue-500/10 px-3.5 py-1.5 text-[11px] font-semibold tracking-wider text-blue-300 uppercase">
            <span className="h-1.5 w-1.5 rounded-full bg-blue-400" />
            <span>Label-Aware ML Monitoring Platform</span>
          </div>

          {/* 3-line stacked Display Headline */}
          <h1 className="text-4xl font-extrabold tracking-tight text-white sm:text-5xl lg:text-[3.5rem] lg:leading-[1.06]">
            Infrastructure
            <br />
            <span className="bg-gradient-to-r from-blue-400 via-sky-400 to-indigo-400 bg-clip-text text-transparent">
              Built for Drift
            </span>
            <br />
            at Scale.
          </h1>

          {/* Accent hairline divider */}
          <div className="my-6 flex items-center gap-2">
            <span className="h-1 w-10 rounded-full bg-blue-500" />
            <span className="h-0.5 w-14 rounded-full bg-slate-800" />
          </div>

          <p className="max-w-md text-base leading-relaxed text-slate-400 sm:text-[17px]">
            Monitor data drift, prediction shift, data quality, and delayed ground-truth labels
            across all five models simultaneously — unified without false alarms.
          </p>

          {/* CTA Buttons */}
          <div className="mt-8 flex flex-wrap items-center gap-3.5">
            <a
              href={DASHBOARD_URL}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-blue-600 to-indigo-600 px-6 py-3 text-sm font-semibold text-white shadow-xl shadow-blue-600/30 ring-1 ring-white/15 transition hover:brightness-110 active:scale-[0.98]"
            >
              <span>Open Live Dashboard</span>
              <ArrowRight className="h-4 w-4" />
            </a>

            <a
              href="#impact"
              className="inline-flex items-center gap-2 rounded-xl border border-slate-700/80 bg-slate-900/75 px-5 py-3 text-sm font-semibold text-slate-200 backdrop-blur transition hover:border-blue-500/50 hover:bg-slate-800/80"
            >
              <Play className="h-3.5 w-3.5 fill-blue-400 text-blue-400" />
              <span>Inspect Drift Impact</span>
            </a>
          </div>

          {/* Model Trust Bar */}
          <div className="mt-9">
            <p className="text-xs font-medium text-slate-500">
              Controlled cross-model benchmark · {data.total_stream_records.toLocaleString()} held-out stream records
            </p>
            <div className="mt-2.5 flex flex-wrap items-center gap-3">
              <div className="flex -space-x-1.5">
                {MODEL_CHIPS.map((chip) => (
                  <span
                    key={chip}
                    className="flex h-7 w-7 items-center justify-center rounded-full border border-slate-700 bg-slate-900 font-mono-tech text-[10px] font-bold text-slate-200 ring-2 ring-[#050814]"
                  >
                    {chip}
                  </span>
                ))}
              </div>
              <div className="flex items-center gap-1 text-amber-400">
                {Array.from({ length: 5 }).map((_, i) => (
                  <Star key={i} className="h-3.5 w-3.5 fill-amber-400" />
                ))}
              </div>
              <span className="font-mono-tech text-xs font-semibold text-slate-300">
                5 / 5 Models Isolated
              </span>
            </div>
          </div>

          {/* Bottom feature pills */}
          <div className="mt-7 flex flex-wrap gap-2">
            {FEATURE_BADGES.map((badge) => (
              <span
                key={badge}
                className="inline-flex items-center gap-1.5 rounded-full border border-slate-800 bg-slate-900/70 px-3 py-1 text-[11px] font-medium text-slate-400"
              >
                <span className="h-1.5 w-1.5 rounded-full bg-blue-500" />
                {badge}
              </span>
            ))}
          </div>
        </motion.div>

        {/* RIGHT COLUMN: Floating Bento Dashboard Showcase */}
        <div className="lg:col-span-7">
          <HeroShowcase data={data} liveSummary={liveSummary} />
        </div>
      </div>
    </section>
  );
}
