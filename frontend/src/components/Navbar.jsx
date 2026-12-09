import { motion } from "framer-motion";
import { ShieldCheck, ExternalLink, Activity } from "lucide-react";
import { DASHBOARD_URL } from "../data/driftguardData";

const NAV_LINKS = [
  { label: "Platform", href: "#platform" },
  { label: "Cross-Model Impact", href: "#impact" },
  { label: "Signals", href: "#signals" },
  { label: "Architecture", href: "#architecture" },
];

export default function Navbar({ isLiveApi, liveSummary }) {
  const liveLabel = liveSummary?.is_live
    ? `Live stream · Win #${liveSummary.window_count}`
    : isLiveApi
    ? "Live API connected"
    : "All monitors operational";
  return (
    <motion.header
      initial={{ opacity: 0, y: -14 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.45, ease: "easeOut" }}
      className="sticky top-0 z-50 border-b border-slate-800/70 bg-[#050814]/80 backdrop-blur-xl"
    >
      <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-3.5 sm:px-6 lg:px-8">
        <div className="flex items-center gap-4">
          <a href="#" className="flex items-center gap-2.5 group">
            <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-blue-500 to-indigo-600 shadow-lg shadow-blue-500/25 ring-1 ring-white/15">
              <ShieldCheck className="h-4.5 w-4.5 text-white" />
            </span>
            <span className="text-base font-bold tracking-tight text-white">DriftGuard</span>
          </a>

          <div className="hidden items-center gap-2 rounded-full border border-emerald-500/25 bg-emerald-500/10 px-3 py-1 text-xs font-medium text-emerald-300 md:flex">
            <span className="relative flex h-2 w-2">
              <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald-400 opacity-75" />
              <span className="relative inline-flex h-2 w-2 rounded-full bg-emerald-400" />
            </span>
            <span>{liveLabel}</span>
          </div>
        </div>

        <nav className="hidden items-center gap-7 text-sm font-medium text-slate-400 lg:flex">
          {NAV_LINKS.map((link) => (
            <a
              key={link.label}
              href={link.href}
              className="transition-colors hover:text-white"
            >
              {link.label}
            </a>
          ))}
        </nav>

        <div className="flex items-center gap-3">
          <a
            href="#impact"
            className="hidden text-sm font-medium text-slate-300 transition hover:text-white sm:inline-flex items-center gap-1.5"
          >
            <Activity className="h-3.5 w-3.5 text-blue-400" />
            <span>Compare Models</span>
          </a>

          <a
            href={DASHBOARD_URL}
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1.5 rounded-lg bg-gradient-to-r from-blue-600 to-blue-500 px-4 py-2 text-xs sm:text-sm font-semibold text-white shadow-lg shadow-blue-600/30 ring-1 ring-blue-400/30 transition hover:brightness-110 active:scale-[0.98]"
          >
            <span>Open Dashboard</span>
            <ExternalLink className="h-3.5 w-3.5" />
          </a>
        </div>
      </div>
    </motion.header>
  );
}
