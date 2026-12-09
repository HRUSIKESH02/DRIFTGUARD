"""Page 8: Phase 7 Root Cause Validation & Diagnostic Intelligence."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ..components.charts import build_diagnostic_rank_chart
from ..components.styles import severity_badge_html, status_badge_html
from ..components.widgets import (
    render_kpi_row,
    render_page_header,
    render_provenance_footer,
    render_unavailable_notice,
)
from ..config import ACCENT_AMBER, ACCENT_CYAN, ACCENT_GREEN, ACCENT_RED
from ..data_loader import DriftGuardDashboardDataLoader


def render(loader: DriftGuardDashboardDataLoader) -> None:
    """Render the Phase 7 Root Cause Analysis page."""
    bundle = loader.load_alerts_and_diagnostics()
    alerts = [a for a in bundle["alerts"] if a.get("diagnostic_report")]

    if not alerts:
        render_page_header("Root Cause Analysis", "Phase 7 structured DiagnosticReport viewer.", status="UNAVAILABLE")
        render_unavailable_notice("No Diagnostic Reports", "No Phase 7 DiagnosticReport artifacts were found.")
        render_provenance_footer(bundle["provenance"])
        return

    choices = {f"{a['batch_id']} | {a['status']} ({a['alert_id'][:8]})": a for a in alerts}
    if st.session_state.get("rca_alert_select") not in choices:
        st.session_state["rca_alert_select"] = next(iter(choices.keys()))
    chosen_label = st.selectbox("Select Alert / Diagnostic Report", options=list(choices.keys()), key="rca_alert_select")
    selected = choices[chosen_label]
    diag = selected["diagnostic_report"]

    rc_b1, rc_b2 = st.columns(2)
    if rc_b1.button("← Back to Alert Center", key="rca_back_ac", use_container_width=True):
        st.session_state["_dg_pending_nav"] = "Alert Center"
        st.rerun()
    if rc_b2.button("💡 View Advisory Recommendations for This Alert", key="rca_goto_rec", use_container_width=True):
        st.session_state["_dg_pending_alert_label"] = chosen_label
        st.session_state["_dg_pending_nav"] = "Recommendations"
        st.rerun()

    render_page_header(
        title="Root Cause Analysis & Diagnostic Validation",
        subtitle=f"Alert `{diag.get('alert_id')}` | Batch `{diag.get('batch_id')}`",
        status=str(diag.get("status", "UNAVAILABLE")),
    )

    eq = str(diag.get("evidence_quality", "unavailable"))
    eq_color = ACCENT_GREEN if eq == "strong_statistical_evidence" else (ACCENT_AMBER if eq == "weak_or_borderline_evidence" else ACCENT_RED)
    render_kpi_row(
        [
            {"label": "Primary Contributing Signal", "value": str(diag.get("primary_contributing_signal") or "NONE")},
            {"label": "Secondary Signals", "value": ", ".join(diag.get("secondary_contributing_signals") or []) or "None"},
            {"label": "Evidence Quality", "value": eq.replace("_", " ").upper(), "delta": diag.get("evidence_quality_reason", ""), "accent": eq_color},
            {"label": "Retraining Review", "value": "REQUIRED" if diag.get("requires_retraining_review") else "NOT REQUIRED", "accent": ACCENT_RED if diag.get("requires_retraining_review") else ACCENT_CYAN},
        ],
        columns_per_row=4,
    )

    st.markdown(
        f"{status_badge_html(diag.get('status', 'UNAVAILABLE'))} &nbsp; {severity_badge_html(diag.get('severity', 'none'))}",
        unsafe_allow_html=True,
    )
    st.info(f"**Primary Diagnosis:** {diag.get('primary_diagnosis', 'Unavailable')}")

    # Feature contribution ranking chart + statistical evidence table
    affected_features = list(diag.get("affected_features") or [])
    st.plotly_chart(build_diagnostic_rank_chart(affected_features), use_container_width=True)

    if affected_features:
        st.markdown('<div class="dg-section-title">Affected Features & Statistical Evidence</div>', unsafe_allow_html=True)
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Feature": f.get("feature_name"),
                        "Type": f.get("feature_type"),
                        "Method": f.get("statistical_method"),
                        "Rank Score": f.get("rank_score"),
                        "Effect Size": f.get("effect_size"),
                        "Test Stat": f.get("test_statistic"),
                        "p-value": f.get("p_value"),
                        "BH-FDR q-value": f.get("fdr_q_value"),
                        "Ref n": f.get("reference_sample_size"),
                        "Inc n": f.get("incoming_sample_size"),
                    }
                    for f in affected_features
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )

    contribs = list(diag.get("contributing_signals") or [])
    if contribs:
        st.markdown('<div class="dg-section-title">Multi-Signal Attribution Roles</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(contribs), use_container_width=True, hide_index=True)

    # Strictly separate Observed Evidence, Confirmed Facts, Possible Explanations
    rc = diag.get("root_cause") or {}
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('<div class="dg-section-title">Observed Evidence</div>', unsafe_allow_html=True)
        for item in rc.get("observed_evidence") or ["None recorded."]:
            st.markdown(f"- {item}")
    with col2:
        st.markdown('<div class="dg-section-title">Confirmed Facts</div>', unsafe_allow_html=True)
        for item in rc.get("confirmed_facts") or ["None recorded."]:
            st.markdown(f"- {item}")
    with col3:
        st.markdown('<div class="dg-section-title">Possible Explanations (Non-Causal)</div>', unsafe_allow_html=True)
        for item in rc.get("possible_explanations") or ["None recorded."]:
            st.markdown(f"- {item}")

    limitations = list(diag.get("diagnostic_limitations") or [])
    if limitations:
        st.markdown('<div class="dg-section-title">Diagnostic Limitations & Epistemic Caveats</div>', unsafe_allow_html=True)
        for lim in limitations:
            st.warning(lim)

    render_provenance_footer(bundle["provenance"])
