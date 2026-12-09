"""Page 9: Advisory-Only Actionable Recommendations."""

from __future__ import annotations

import html
import streamlit as st

from ..components.styles import priority_badge_html, status_badge_html
from ..components.widgets import (
    render_page_header,
    render_provenance_footer,
    render_unavailable_notice,
)
from ..data_loader import DriftGuardDashboardDataLoader


def render(loader: DriftGuardDashboardDataLoader) -> None:
    """Render advisory-only recommendations from Phase 7 RecommendationEngine."""
    initial = loader.load_recommendations()
    avail_alerts = initial["available_alerts"]

    render_page_header(
        title="Recommendations (Advisory Only)",
        subtitle="Evidence-grounded next investigation steps. DriftGuard never automatically retrains, deploys, or modifies models.",
        status=initial["selected_alert"]["status"] if initial["selected_alert"] else "UNAVAILABLE",
    )

    if not avail_alerts:
        render_unavailable_notice("No Recommendations", "No alert diagnostic recommendations available.")
        render_provenance_footer(initial["provenance"])
        return

    c1, c2 = st.columns([2, 1])
    options = {f"{a['batch_id']} | {a['status']} ({a['alert_id'][:8]})": a["alert_id"] for a in avail_alerts}
    if st.session_state.get("rec_alert_select") not in options:
        st.session_state["rec_alert_select"] = next(iter(options.keys()))
    chosen_lbl = c1.selectbox("Select Alert", options=list(options.keys()), key="rec_alert_select")
    prio_filter = c2.selectbox("Priority Filter", options=["ALL", "high", "medium", "low"], key="rec_prio_select")

    rc1, rc2 = st.columns(2)
    if rc1.button("🔍 Inspect Root Cause", key="rec_goto_rca", use_container_width=True):
        st.session_state["_dg_pending_alert_label"] = chosen_lbl
        st.session_state["_dg_pending_nav"] = "Root Cause Analysis"
        st.rerun()
    if rc2.button("← Back to Alert Center", key="rec_back_ac", use_container_width=True):
        st.session_state["_dg_pending_nav"] = "Alert Center"
        st.rerun()

    bundle = loader.load_recommendations(alert_id=options[chosen_lbl])
    recs = bundle["recommendations"]
    if prio_filter != "ALL":
        recs = [r for r in recs if str(r.get("priority", "")).lower() == prio_filter]

    selected_alert = bundle["selected_alert"] or {}
    st.markdown(
        f"**Selected Alert:** `{selected_alert.get('batch_id')}` &nbsp; {status_badge_html(selected_alert.get('status', 'UNAVAILABLE'))}",
        unsafe_allow_html=True,
    )

    if not recs:
        render_unavailable_notice("No Matching Recommendations", "No recommendations match the selected alert and priority filter.")
    else:
        for idx, rec in enumerate(recs, start=1):
            prio = str(rec.get("priority", "low")).lower()
            rec_txt = html.escape(str(rec.get("recommendation", "")))
            reason_txt = html.escape(str(rec.get("reason", "N/A")))
            sig_txt = html.escape(str(rec.get("supporting_signal", "N/A")))
            step_txt = html.escape(str(rec.get("next_investigation_step", "N/A")))
            st.markdown(
                f"""
                <div class="dg-panel">
                    <div style="display:flex; justify-content:space-between; align-items:center; gap:8px; margin-bottom:8px;">
                        <strong>#{idx}. {rec_txt}</strong>
                        {priority_badge_html(prio)}
                    </div>
                    <p style="margin:4px 0;"><strong>Reason:</strong> {reason_txt}</p>
                    <p style="margin:4px 0;"><strong>Supporting Signal:</strong> <code>{sig_txt}</code></p>
                    <p style="margin:4px 0;"><strong>Next Investigation Step:</strong> {step_txt}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            with st.expander(f"Supporting Evidence JSON (Recommendation #{idx})", expanded=False):
                st.json(rec.get("supporting_evidence") or {})

    render_provenance_footer(bundle["provenance"])
