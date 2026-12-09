"""Page 4: Data Quality & Failed Ingestion Events Monitoring."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ..components.charts import (
    build_feature_issue_comparison_chart,
    build_missing_values_chart,
    build_quality_issue_distribution_chart,
)
from ..components.widgets import (
    render_kpi_row,
    render_page_header,
    render_provenance_footer,
    render_unavailable_notice,
)
from ..config import ACCENT_AMBER, ACCENT_GREEN, ACCENT_RED
from ..data_loader import DriftGuardDashboardDataLoader


def render(loader: DriftGuardDashboardDataLoader) -> None:
    """Render the Data Quality monitoring page."""
    init = loader.load_data_quality_data()
    windows = init["available_windows"]
    selected_window = st.selectbox(
        "Monitoring Window / Experiment",
        options=windows if windows else ["unavailable"],
        index=0,
        key="dq_window_select",
    )
    data = loader.load_data_quality_data(window_id=None if selected_window == "unavailable" else selected_window)
    meta = data["metadata"]

    badge = "INSUFFICIENT_EVIDENCE" if data["status"] == "insufficient_samples" else ("WARNING" if data["detected"] else "NORMAL")
    render_page_header(
        title="Data Quality Monitoring",
        subtitle=data.get("explanation") or "Schema compliance, missingness, range bounds, and failed ingestion tracking.",
        status=badge,
    )

    overall_miss = float(meta.get("overall_missing_rate", 0.0)) * 100.0
    invalid_rate = float(meta.get("invalid_value_rate", 0.0)) * 100.0
    render_kpi_row(
        [
            {
                "label": "Quality Monitor Status",
                "value": str(data["status"]).upper(),
                "delta": f"Severity: {str(data['severity']).upper()}",
                "accent": ACCENT_RED if data["detected"] else ACCENT_GREEN,
            },
            {
                "label": "Overall Missing Rate",
                "value": f"{overall_miss:.2f}%",
                "delta": f"Max missing col: {meta.get('max_missing_column') or 'none'}",
                "accent": ACCENT_AMBER if overall_miss > 0 else ACCENT_GREEN,
            },
            {
                "label": "Invalid Cell Rate",
                "value": f"{invalid_rate:.2f}%",
                "delta": f"Invalid values: {meta.get('total_invalid_values', 0)}",
                "accent": ACCENT_RED if invalid_rate > 0 else ACCENT_GREEN,
            },
            {
                "label": "Failed Ingestion Events",
                "value": f"{data['failed_ingestion_count']}",
                "delta": f"Batch rows inspected: {data['sample_size']}",
                "accent": ACCENT_RED if data["failed_ingestion_count"] > 0 else ACCENT_GREEN,
            },
        ],
        columns_per_row=4,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(build_missing_values_chart(data["missing_by_column"]), use_container_width=True)
    with c2:
        st.plotly_chart(build_quality_issue_distribution_chart(data["issue_type_counts"]), use_container_width=True)

    st.plotly_chart(
        build_feature_issue_comparison_chart(
            data["missing_by_column"],
            data["unexpected_categories_by_column"],
            data["range_violations_by_column"],
        ),
        use_container_width=True,
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<div class="dg-section-title">Unexpected Categories & Range Violations</div>', unsafe_allow_html=True)
        if data["unexpected_categories_by_column"] or data["range_violations_by_column"] or data["schema_mismatches"]:
            if data["unexpected_categories_by_column"]:
                st.write("**Unexpected Categories:**", data["unexpected_categories_by_column"])
            if data["range_violations_by_column"]:
                st.write("**Numeric Range Violations:**", data["range_violations_by_column"])
            if data["schema_mismatches"]:
                st.write("**Schema / Dtype Mismatches:**", data["schema_mismatches"])
        else:
            st.success("No unexpected categories, range violations, or schema mismatches detected in this window.")

    with col_b:
        st.markdown('<div class="dg-section-title">Failed Ingestion Events (Streaming)</div>', unsafe_allow_html=True)
        if data["failed_ingestion_events"]:
            st.dataframe(pd.DataFrame(data["failed_ingestion_events"]), use_container_width=True, hide_index=True)
        else:
            render_unavailable_notice(
                "Zero Failed Ingestion Events",
                "No failed ingestion records exist in stream_failed_events.jsonl (or the stream had 0 rejected records).",
            )

    if data["checks"]:
        chk_df = pd.DataFrame(
            [
                {
                    "Check": c.get("signal_name"),
                    "Method": c.get("statistical_method"),
                    "Detected": c.get("detected"),
                    "Severity": c.get("severity"),
                    "Stat": c.get("test_statistic"),
                    "Explanation": c.get("explanation"),
                }
                for c in data["checks"]
            ]
        )
        st.markdown('<div class="dg-section-title">DataQualityMonitor Check Details</div>', unsafe_allow_html=True)
        st.dataframe(chk_df, use_container_width=True, hide_index=True)

    render_provenance_footer(data["provenance"])
