import { DASHBOARD_URL } from "../data/driftguardData";

export default function Footer() {
  return (
    <footer className="border-t border-slate-900 bg-[#040711] py-6">
      <div className="mx-auto flex max-w-7xl flex-col items-center justify-between gap-4 px-4 text-xs text-slate-500 sm:flex-row sm:px-6 lg:px-8">
        <div className="flex items-center gap-6">
          <span>© 2026 DriftGuard ML Observability</span>
          <a href="#platform" className="hover:text-slate-300 transition">Platform</a>
          <a href="#impact" className="hover:text-slate-300 transition">Drift Impact</a>
          <a href={DASHBOARD_URL} target="_blank" rel="noreferrer" className="hover:text-slate-300 transition">
            Streamlit Console
          </a>
        </div>
        <div className="flex items-center gap-2 text-slate-400">
          <span>Monitoring the future of reliable ML</span>
          <span className="h-2 w-2 rounded-full bg-emerald-400 shadow-sm shadow-emerald-400/50" />
        </div>
      </div>
    </footer>
  );
}
