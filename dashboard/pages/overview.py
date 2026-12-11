"""Page 1: Main Overview — streaming, drift, label, performance, and alert health."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ..components.charts import (
    build_alert_distribution_chart,
    build_alert_timeline_chart,
    build_event_timeline_chart,
    build_performance_trend_chart,
    build_prediction_distribution_chart,
)
from ..components.widgets import (
    render_kpi_row,
    render_page_header,
    render_provenance_footer,
    render_unavailable_notice,
)
from ..config import ACCENT_AMBER, ACCENT_CYAN, ACCENT_GREEN, ACCENT_RED, STATUS_COLORS
from ..data_loader import DriftGuardDashboardDataLoader


def render(loader: DriftGuardDashboardDataLoader) -> None:
    """Render the DriftGuard Overview page cleanly without simulator clutter."""
    overview = loader.load_overview()
    kpis = overview["kpis"]
    alert_status = str(kpis["current_alert_status"])
    data_mode = overview.get("data_mode", "HISTORICAL EXPERIMENT")
    render_page_header(
        title=f"DriftGuard Monitoring Overview ({data_mode})",
        subtitle=(
            "Live streaming ingestion, SQLite delayed-label matching, and multi-signal monitoring."
            if overview.get("is_live")
            else "Historical Phase 3-7 experiment snapshot."
        ),
        status=alert_status,
    )

    if overview.get("is_live") and overview.get("replay_notice"):
        st.info(f"**LIVE SOURCE NOTICE:** {overview['replay_notice']}")
    elif not overview.get("is_live"):
        st.caption("Showing **HISTORICAL EXPERIMENT** baseline data because `data/live/` has not received live streaming batches yet.")

    cmd = loader.load_cross_model_drift_comparison()
    imp = cmd.get("summary") or {}
    if cmd.get("available") and imp.get("most_affected_model"):
        most_m = imp["most_affected_model"]
        least_m = imp.get("least_affected_model")
        degraded_n = len(imp.get("model_specific_degradation_models") or [])
        shared_n = len(imp.get("shared_data_drift_models") or [])
        st.success(
            f"**Cross-Model Drift Finding:** Shared input drift hit **{shared_n} / 5 models** — "
            f"**{degraded_n}** suffered confirmed degradation (**{most_m['display_name']}** `ΔF1 {most_m['f1_change']:+.4f}`, `Deg {most_m['performance_degradation_pct']:+.1f}%`), "
            f"while **{least_m['display_name'] if least_m else 'tree models'}** remained resilient."
        )

    perf = kpis["current_performance"]
    if perf.get("available") and perf.get("f1_score") is not None:
        perf_val = f"Acc {perf['accuracy']:.3f} | F1 {perf['f1_score']:.3f}"
        f1_d = perf.get("f1_delta")
        acc_d = perf.get("accuracy_delta")
        if f1_d is not None and acc_d is not None:
            f1_arrow = "↑" if f1_d > 0 else ("↓" if f1_d < 0 else "→")
            acc_arrow = "↑" if acc_d > 0 else ("↓" if acc_d < 0 else "→")
            delta_prefix = f"F1 {f1_arrow} {f1_d:+.3f} | Acc {acc_arrow} {acc_d:+.3f}"
        else:
            delta_prefix = ""
        prec_rec = (
            f"Prec {perf['precision']:.3f} | Rec {perf['recall']:.3f}"
            if perf.get("precision") is not None and perf.get("recall") is not None
            else ""
        )
        roc_txt = f"AUC {perf['roc_auc']:.3f}" if perf.get("roc_auc") is not None else "AUC N/A"
        perf_delta = " | ".join(part for part in (delta_prefix, prec_rec, roc_txt) if part)
        if f1_d is not None and f1_d <= -0.05:
            perf_accent = ACCENT_RED
        elif f1_d is not None and f1_d < 0:
            perf_accent = ACCENT_AMBER
        else:
            perf_accent = ACCENT_GREEN
    else:
        perf_val = "INSUFFICIENT_EVIDENCE"
        perf_delta = "Coverage or label threshold not met"
        perf_accent = ACCENT_AMBER

    cov_pct = kpis.get("label_coverage_pct")
    cov_str = f"{cov_pct:.1f}%" if cov_pct is not None else "Unavailable"
    pend_str = f"{kpis['pending_labels']}" if kpis.get("pending_labels") is not None else "Unavailable"

    render_kpi_row(
        [
            {
                "label": "Total Events Processed",
                "value": f"{kpis['total_events_processed']:,}",
                "delta": "Streaming ingestion records",
            },
            {
                "label": "Successful Predictions",
                "value": f"{kpis['successful_predictions']:,}",
                "delta": "Model inference completed",
                "accent": ACCENT_GREEN,
            },
            {
                "label": "Failed Events",
                "value": f"{kpis['failed_events']:,}",
                "delta": "Corrupted / rejected inputs",
                "accent": ACCENT_RED if kpis["failed_events"] > 0 else ACCENT_CYAN,
            },
            {
                "label": "Current Alert Status",
                "value": alert_status,
                "delta": f"Severity: {str(kpis['current_alert_severity']).upper()}",
                "accent": STATUS_COLORS.get(alert_status, ACCENT_CYAN),
            },
            {
                "label": "Drifted Features (BH-FDR)",
                "value": f"{kpis['total_drifted_features_fdr']} / {kpis['total_features_evaluated']}",
                "delta": "Multiplicity-controlled features",
                "accent": ACCENT_AMBER if kpis["total_drifted_features_fdr"] > 0 else ACCENT_GREEN,
            },
            {
                "label": "Label Coverage",
                "value": cov_str,
                "delta": "Matched vs total predictions",
            },
            {
                "label": "Pending Labels",
                "value": pend_str,
                "delta": "Excluded from accuracy",
            },
            {
                "label": "Current Model Performance",
                "value": perf_val,
                "delta": perf_delta,
                "accent": perf_accent,
            },
        ],
        columns_per_row=4,
    )

    perf_trend = list(overview.get("performance_trend") or [])
    if perf.get("available") and perf.get("previous_f1_score") is not None:
        prev_win = str(perf.get("previous_window_id") or "prev").replace("live:", "")
        cur_win = str(perf.get("latest_window_id") or "latest").replace("live:", "")
        f1_d = float(perf.get("f1_delta") or 0.0)
        acc_d = float(perf.get("accuracy_delta") or 0.0)
        direction_txt = (
            "improved" if f1_d > 0.005 else ("dropped" if f1_d < -0.005 else "held steady")
        )
        banner_fn = st.warning if f1_d <= -0.05 else st.info
        banner_fn(
            f"**Window-over-Window Trajectory ({prev_win} → {cur_win}):** "
            f"F1 **{direction_txt}** from **{perf['previous_f1_score']:.3f}** → **{perf['f1_score']:.3f}** (`{f1_d:+.3f}`) | "
            f"Accuracy **{perf['previous_accuracy']:.3f}** → **{perf['accuracy']:.3f}** (`{acc_d:+.3f}`)"
        )

    nav_cols = st.columns(4)
    quick_targets = [
        ("⚖️ Cross-Model Drift Impact", "Cross-Model Drift Impact", "ov_btn_cmp"),
        ("📡 Inspect All 5 Signals", "Monitoring Signals", "ov_btn_dd"),
        ("🚨 Open Alerts & Root Cause", "Alerts & Root Cause", "ov_btn_al"),
    ]
    for idx, (label, target_page, btn_key) in enumerate(quick_targets):
        if nav_cols[idx].button(label, key=btn_key, use_container_width=True):
            st.session_state["_dg_pending_nav"] = target_page
            st.rerun()

    chart_mode = nav_cols[3].selectbox(
        "Chart View",
        options=["All Charts", "Events & Predictions", "Alerts & Timeline"],
        label_visibility="collapsed",
        key="ov_chart_mode",
    )

    if chart_mode == "All Charts" and perf_trend:
        st.plotly_chart(build_performance_trend_chart(perf_trend), use_container_width=True)

    if chart_mode in {"All Charts", "Events & Predictions"}:
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(build_event_timeline_chart(overview["event_timeline"]), use_container_width=True)
        with col2:
            pred_cmp = overview["prediction_comparison"]
            st.plotly_chart(
                build_prediction_distribution_chart(
                    pred_cmp["reference_class_counts"],
                    pred_cmp["incoming_class_counts"],
                    title="Reference vs Incoming Prediction Distribution",
                ),
                use_container_width=True,
            )

    if chart_mode in {"All Charts", "Alerts & Timeline"}:
        col3, col4 = st.columns(2)
        with col3:
            st.plotly_chart(build_alert_distribution_chart(overview["alert_distribution"]), use_container_width=True)
        with col4:
            st.plotly_chart(
                build_alert_timeline_chart(overview["alert_records"], overview["phase6_windows"]),
                use_container_width=True,
            )

    if not overview["alert_records"]:
        render_unavailable_notice(
            "Alert Timeline Snapshot",
            "No live or diagnostic alert records found; displaying available summary only.",
        )
    else:
        rows = [
            {
                "Batch / Window": a["batch_id"],
                "Status": a["status"],
                "Severity": a["severity"],
                "Primary Signal": a["primary_contributing_signal"] or "none",
                "Evidence Quality": a["evidence_quality"],
                "Source": a["source"],
            }
            for a in overview["alert_records"]
        ]
        st.markdown('<div class="dg-section-title">Recorded Alert Snapshots</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    render_provenance_footer(overview["provenance"])
