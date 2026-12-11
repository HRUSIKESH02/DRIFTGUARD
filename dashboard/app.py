"""Main Streamlit entrypoint for DriftGuard interactive ML observability dashboard.

Run locally on Windows:
    .venv\\Scripts\\python.exe -m streamlit run dashboard/app.py
"""

from __future__ import annotations

from pathlib import Path
import sys
import threading
import time

import streamlit as st

# Ensure repository root is importable when invoked via `streamlit run dashboard/app.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from dashboard.components.styles import inject_dashboard_css
from dashboard.config import ACCENT_CYAN, DASHBOARD_PAGES, TEXT_MUTED
from dashboard.data_loader import DriftGuardDashboardDataLoader, reset_live_monitoring_data
from dashboard.pages import (
    alerts_diagnostics,
    model_comparison,
    monitoring_signals,
    overview,
)
from src.streaming import LiveMonitoringRunner

st.set_page_config(
    page_title="DriftGuard | ML Monitoring & Diagnostics",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource
def _get_cloud_stream_lock() -> threading.Lock:
    """Shared process lock so concurrent cloud users safely append live batches one at a time."""
    return threading.Lock()


def _execute_single_live_batch(config) -> str:
    """Run one 200-record randomized live monitoring batch safely into isolated data/live/ storage."""
    lock = _get_cloud_stream_lock()
    with lock:
        with LiveMonitoringRunner(
            config=config,
            mode="finite",
            batch_size=50,
            window_size=200,
            interval_seconds=0.0,
            max_records=200,
            dynamic_stream=True,
        ) as runner:
            summary = runner.run(flush_remaining_labels_on_end=True)
    return summary.window_ids[-1] if summary.window_ids else "batch"


@st.cache_resource(ttl=30)
def get_cached_loader(cache_buster: int, selected_model_id: str | None = None) -> DriftGuardDashboardDataLoader:
    """Short-lived cache for read-only DriftGuard loader (invalidated manually via Refresh)."""
    _ = cache_buster
    return DriftGuardDashboardDataLoader(project_root=_REPO_ROOT, selected_model_id=selected_model_id)


def _resolve_pending_navigation(raw_target: str) -> str:
    aliases = {
        "Overview": "Home Overview",
        "Model Comparison": "Cross-Model Drift Impact",
        "Data Drift": "Monitoring Signals",
        "Prediction Drift": "Monitoring Signals",
        "Data Quality": "Monitoring Signals",
        "Label Monitoring": "Monitoring Signals",
        "Model Performance": "Monitoring Signals",
        "Alert Center": "Alerts & Root Cause",
        "Root Cause Analysis": "Alerts & Root Cause",
        "Recommendations": "Alerts & Root Cause",
    }
    return aliases.get(raw_target, raw_target)


def main() -> None:
    """Configure modern top-nav tabs, model selector pills, and render active view."""
    inject_dashboard_css()

    if "dg_refresh_counter" not in st.session_state:
        st.session_state["dg_refresh_counter"] = 0
    if "_dg_pending_scope" in st.session_state:
        st.session_state["dg_model_scope"] = st.session_state.pop("_dg_pending_scope")
    if "_dg_pending_nav" in st.session_state:
        pending_nav = _resolve_pending_navigation(str(st.session_state.pop("_dg_pending_nav")))
        if pending_nav in DASHBOARD_PAGES:
            st.session_state["dg_nav_page"] = pending_nav
    if "_dg_pending_alert_label" in st.session_state:
        pending_alert_lbl = st.session_state.pop("_dg_pending_alert_label")
        st.session_state["rca_alert_select"] = pending_alert_lbl
        st.session_state["rec_alert_select"] = pending_alert_lbl
    if "dg_model_scope" not in st.session_state:
        st.session_state["dg_model_scope"] = "default"
    if "dg_nav_page" not in st.session_state or st.session_state["dg_nav_page"] not in DASHBOARD_PAGES:
        st.session_state["dg_nav_page"] = DASHBOARD_PAGES[0]

    base_loader = get_cached_loader(st.session_state["dg_refresh_counter"], None)
    registered_models = base_loader.list_available_models()
    scope_options = ["default"] + [m["model_name"] for m in registered_models]
    scope_labels: dict[str, str] = {"default": "Default Live Pipeline"}
    for m in registered_models:
        tag = " ★" if m.get("is_best_validation_model") else ""
        scope_labels[m["model_name"]] = f"{m['display_name']} ({m['version']}){tag}"

    if st.session_state["dg_model_scope"] not in scope_options:
        st.session_state["dg_model_scope"] = "default"

    # Top bar: Brand + Stream Batch + Auto-Stream + Refresh + Reset Live Data
    top_l, top_s, top_a, top_m, top_r = st.columns([3.2, 1.05, 1.0, 0.95, 0.95])
    with top_l:
        st.markdown(
            f"<div style='display:flex; align-items:baseline; gap:14px; flex-wrap:wrap;'>"
            f"<span style='font-size:1.65rem; font-weight:700;'>🛡️ DriftGuard</span>"
            f"<span style='color:{ACCENT_CYAN}; font-size:0.92rem; font-weight:500;'>"
            f"Multi-Model, Label-Aware ML Monitoring & Drift Impact Framework"
            f"</span>"
            f"</div>",
            unsafe_allow_html=True,
        )
    with top_s:
        if st.button("▶️ Stream Batch", key="dg_top_stream", use_container_width=True):
            win_id = _execute_single_live_batch(base_loader.config)
            st.session_state["_dg_reset_notice"] = f"Streamed new live batch ({win_id})."
            st.cache_data.clear()
            st.session_state["dg_refresh_counter"] += 1
            st.rerun()
    with top_a:
        auto_stream = st.toggle("Auto-Stream", value=False, key="dg_auto_stream")
    with top_m:
        if st.button("🔄 Refresh Data", key="dg_top_refresh", use_container_width=True):
            st.cache_resource.clear()
            st.cache_data.clear()
            st.session_state["dg_refresh_counter"] += 1
            st.rerun()
    with top_r:
        if st.button("🗑️ Reset Live", key="dg_top_reset", use_container_width=True):
            res = reset_live_monitoring_data(project_root=_REPO_ROOT)
            if res["scheduled_reset_dirs"]:
                st.session_state["_dg_reset_notice"] = (
                    f"Cleared {res['deleted_files']} files ({res['freed_mb']:.2f} MB) and signaled active streams to reset cleanly on next batch."
                )
            else:
                st.session_state["_dg_reset_notice"] = (
                    f"Live monitoring data reset ({res['deleted_files']} files, {res['freed_mb']:.2f} MB freed)."
                )
            st.cache_resource.clear()
            st.cache_data.clear()
            st.session_state["dg_refresh_counter"] += 1
            st.rerun()

    if auto_stream:
        @st.fragment(run_every=10)
        def _cloud_auto_stream_tick() -> None:
            now = time.monotonic()
            last_ts = float(st.session_state.get("_dg_last_stream_ts", 0.0))
            if (now - last_ts) >= 9.0:
                win_id = _execute_single_live_batch(base_loader.config)
                st.session_state["_dg_last_stream_ts"] = time.monotonic()
                st.session_state["_dg_last_stream_win"] = win_id
                st.cache_data.clear()
                st.session_state["dg_refresh_counter"] += 1
                st.rerun(scope="app")
            else:
                last_win = st.session_state.get("_dg_last_stream_win", "live")
                st.caption(f"🟢 Cloud Auto-Stream active — latest batch: `{last_win}` (ticks every 10s)")

        _cloud_auto_stream_tick()

    if "_dg_reset_notice" in st.session_state:
        st.toast(st.session_state.pop("_dg_reset_notice"))

    # Horizontal Modern Top-Nav Tabs
    selected_page = st.radio(
        "Top Navigation",
        options=list(DASHBOARD_PAGES),
        horizontal=True,
        label_visibility="collapsed",
        key="dg_nav_page",
    )

    # Interactive Model Selector Pill Bar directly beneath Top-Nav
    selected_scope = st.radio(
        "Monitored Model Scope",
        options=scope_options,
        horizontal=True,
        format_func=lambda k: scope_labels.get(k, k),
        key="dg_model_scope",
    )

    loader = get_cached_loader(
        st.session_state["dg_refresh_counter"],
        None if selected_scope == "default" else selected_scope,
    )

    with st.sidebar:
        st.markdown("## 🛡️ DriftGuard Info")
        live_active = loader.is_live_active()
        mode_badge = "🟢 LIVE MONITORING" if live_active else "📦 HISTORICAL SNAPSHOT"
        active_model_label = (
            f"{loader.selected_model_entry.get('display_name', selected_scope)} ({loader.selected_model_entry.get('latest_version', 'v1')})"
            if loader.selected_model_entry
            else f"{loader.config.model.model_name} ({loader.config.model.adapter_type})"
        )
        st.markdown(
            f"<div style='font-size:0.82rem; color:{TEXT_MUTED}; line-height:1.65;'>"
            f"<b>Source Mode:</b> {mode_badge}<br>"
            f"<b>Dataset:</b> {loader.config.data.dataset_name}<br>"
            f"<b>Active Model:</b> {active_model_label}<br>"
            f"<b>Registered Models:</b> {len(registered_models)}<br>"
            f"<b>Env:</b> {loader.config.environment}<br>"
            f"<b>Policy:</b> Strictly Read-Only"
            f"</div>",
            unsafe_allow_html=True,
        )

    page_handlers = {
        "Home Overview": overview.render,
        "Cross-Model Drift Impact": model_comparison.render,
        "Monitoring Signals": monitoring_signals.render,
        "Alerts & Root Cause": alerts_diagnostics.render,
    }
    handler = page_handlers.get(selected_page, overview.render)
    handler(loader)


if __name__ == "__main__":
    main()
