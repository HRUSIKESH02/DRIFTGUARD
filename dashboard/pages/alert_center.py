"""Page 7: Read-Only Alert Management & Multi-Model History Center."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ..components.charts import build_alert_distribution_chart
from ..components.styles import severity_badge_html, status_badge_html
from ..components.widgets import (
    render_kpi_row,
    render_page_header,
    render_provenance_footer,
    render_unavailable_notice,
)
from ..config import STATUS_COLORS
from ..data_loader import DriftGuardDashboardDataLoader


def render(loader: DriftGuardDashboardDataLoader) -> None:
    """Render the read-only Alert Center page."""
    unfiltered = loader.load_alerts_and_diagnostics()
    meta = unfiltered["filters_meta"]

    render_page_header(
        title="Alert Center",
        subtitle="Read-only alert records partitioned by pipeline & model. Alerts cannot be suppressed or mutated here.",
        status=unfiltered["alerts"][0]["status"] if unfiltered["alerts"] else "UNAVAILABLE",
    )

    f1, f2, f3, f4 = st.columns(4)
    status_choice = f1.selectbox("Status Filter", options=["ALL", "NORMAL", "WARNING", "CRITICAL", "INSUFFICIENT_EVIDENCE"], key="ac_status")
    severity_choice = f2.selectbox("Severity Filter", options=["ALL"] + meta["severities"], key="ac_severity")
    pipeline_choice = f3.selectbox("Pipeline ID", options=["ALL"] + meta["pipelines"], key="ac_pipeline")
    model_choice = f4.selectbox("Model ID", options=["ALL"] + meta["models"], key="ac_model")

    use_date_filter = st.checkbox("Filter by ISO date range", value=False, key="ac_use_dates")
    start_iso = None
    end_iso = None
    if use_date_filter:
        d1, d2 = st.columns(2)
        start_iso = d1.text_input("Start Timestamp (ISO-8601)", value="2026-01-01T00:00:00+00:00", key="ac_start")
        end_iso = d2.text_input("End Timestamp (ISO-8601)", value="2030-01-01T00:00:00+00:00", key="ac_end")

    bundle = loader.load_alerts_and_diagnostics(
        status_filter=status_choice,
        severity_filter=severity_choice,
        pipeline_filter=pipeline_choice,
        model_filter=model_choice,
        start_date=start_iso,
        end_date=end_iso,
    )
    alerts = bundle["alerts"]

    render_kpi_row(
        [
            {"label": "Matching Alerts", "value": f"{len(alerts)} / {bundle['total_unfiltered_alerts']}"},
            {"label": "NORMAL (Phase 6)", "value": f"{bundle['status_distribution'].get('NORMAL', 0)}", "accent": STATUS_COLORS["NORMAL"]},
            {"label": "WARNING (Phase 6)", "value": f"{bundle['status_distribution'].get('WARNING', 0)}", "accent": STATUS_COLORS["WARNING"]},
            {"label": "CRITICAL / INSUFFICIENT", "value": f"{bundle['status_distribution'].get('CRITICAL', 0)} / {bundle['status_distribution'].get('INSUFFICIENT_EVIDENCE', 0)}", "accent": STATUS_COLORS["CRITICAL"]},
        ],
        columns_per_row=4,
    )

    if not alerts:
        render_unavailable_notice("No Matching Alerts", "No alerts match the current status/severity/pipeline/model/date filters.")
    else:
        table_df = pd.DataFrame(
            [
                {
                    "Alert ID": a["alert_id"],
                    "Timestamp": a["timestamp"],
                    "Pipeline ID": a["pipeline_id"],
                    "Model ID": a["model_id"],
                    "Status": a["status"],
                    "Severity": a["severity"],
                    "Primary Signal": a["primary_contributing_signal"] or "none",
                    "Evidence Quality": a["evidence_quality"],
                    "Batch": a["batch_id"],
                }
                for a in alerts
            ]
        )
        st.dataframe(table_df, use_container_width=True, hide_index=True)

        labels_map = {f"{a['batch_id']} | {a['status']} ({a['alert_id'][:8]})": a for a in alerts}
        selected_key = st.selectbox("Inspect Alert Details", options=list(labels_map.keys()), key="ac_inspect")
        selected = labels_map[selected_key]

        st.markdown(
            f"{status_badge_html(selected['status'])} &nbsp; {severity_badge_html(selected['severity'])} "
            f"&nbsp; **Alert ID:** `{selected['alert_id']}` &nbsp; **Timestamp:** `{selected['timestamp']}`",
            unsafe_allow_html=True,
        )
        st.write(f"**Summary:** {selected.get('description') or 'No narrative summary recorded.'}")
        st.write(
            f"**Pipeline / Model:** `{selected['pipeline_id']}` / `{selected['model_id']}` | "
            f"**Primary Contributing Signal:** `{selected['primary_contributing_signal'] or 'none'}` | "
            f"**Evidence Quality:** `{selected['evidence_quality']}` | "
            f"**Retraining Review Flag:** `{selected['requires_retraining_review']}`"
        )
        ac_b1, ac_b2 = st.columns(2)
        if ac_b1.button("🔍 Diagnose in Root Cause Analysis", key="ac_goto_rca", use_container_width=True):
            st.session_state["_dg_pending_alert_label"] = selected_key
            st.session_state["_dg_pending_nav"] = "Root Cause Analysis"
            st.rerun()
        if ac_b2.button("💡 View Advisory Recommendations", key="ac_goto_rec", use_container_width=True):
            st.session_state["_dg_pending_alert_label"] = selected_key
            st.session_state["_dg_pending_nav"] = "Recommendations"
            st.rerun()

    st.plotly_chart(build_alert_distribution_chart(bundle["status_distribution"]), use_container_width=True)
    render_provenance_footer(bundle["provenance"])
