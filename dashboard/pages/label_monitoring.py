"""Page 6: Delayed & Partial Ground-Truth Label Store Monitoring."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ..components.charts import (
    build_label_coverage_gauge_chart,
    build_label_delay_histogram,
    build_matched_vs_pending_chart,
)
from ..components.widgets import (
    render_kpi_row,
    render_page_header,
    render_provenance_footer,
    render_unavailable_notice,
)
from ..config import ACCENT_AMBER, ACCENT_CYAN, ACCENT_GREEN, ACCENT_RED
from ..data_loader import DriftGuardDashboardDataLoader


def render(loader: DriftGuardDashboardDataLoader) -> None:
    """Render the SQLite Label Monitoring page."""
    init = loader.load_label_monitoring_data()
    stores = init["available_stores"]
    selected_store = st.selectbox(
        "SQLite Label Store",
        options=stores if stores else ["unavailable"],
        index=0,
        key="lbl_store_select",
    )
    data = loader.load_label_monitoring_data(store_id=None if selected_store == "unavailable" else selected_store)
    avail = data["availability"]

    cov_pct = avail.get("label_coverage_pct")
    thresh_pct = float(avail.get("coverage_threshold", 0.2)) * 100.0
    badge = "INSUFFICIENT_EVIDENCE" if (cov_pct is None or cov_pct < thresh_pct) else "NORMAL"
    render_page_header(
        title="Delayed & Partial Label Monitoring",
        subtitle=f"Read-only SQLite label store inspection ({selected_store}).",
        status=badge,
    )

    if not avail:
        render_unavailable_notice("SQLite Label Store Unavailable", "No Phase 5 or live SQLite label store was found.")
    else:
        avg_d = avail.get("average_delay_seconds")
        med_d = avail.get("median_delay_seconds")
        render_kpi_row(
            [
                {"label": "Total Predictions", "value": f"{avail.get('total_predictions', 0):,}"},
                {
                    "label": "Matched Labels",
                    "value": f"{avail.get('labels_received', 0):,}",
                    "delta": f"Coverage: {cov_pct:.1f}%" if cov_pct is not None else "N/A",
                    "accent": ACCENT_GREEN if (cov_pct or 0) >= thresh_pct else ACCENT_AMBER,
                },
                {
                    "label": "Pending Labels",
                    "value": f"{avail.get('pending_labels', 0):,}",
                    "delta": "Awaiting delayed ground truth",
                    "accent": ACCENT_AMBER if avail.get("pending_labels", 0) > 0 else ACCENT_CYAN,
                },
                {
                    "label": "Mean / Median Delay",
                    "value": f"{avg_d:.1f}s / {med_d:.1f}s" if avg_d is not None and med_d is not None else "N/A",
                    "delta": f"Min {avail.get('min_delay_seconds', 0)}s | Max {avail.get('max_delay_seconds', 0)}s" if avg_d is not None else "No matched arrivals",
                },
                {
                    "label": "Duplicate Labels",
                    "value": f"{avail.get('duplicate_labels', 0):,}",
                    "delta": "Strict idempotency guard",
                },
                {
                    "label": "Invalid Labels",
                    "value": f"{avail.get('invalid_labels', 0):,}",
                    "delta": "Rejected by schema mapping",
                    "accent": ACCENT_RED if avail.get("invalid_labels", 0) > 0 else ACCENT_GREEN,
                },
                {
                    "label": "Unknown Event IDs",
                    "value": f"{avail.get('unknown_event_ids', 0):,}",
                    "delta": "Unmatched label arrivals",
                    "accent": ACCENT_AMBER if avail.get("unknown_event_ids", 0) > 0 else ACCENT_GREEN,
                },
                {
                    "label": "Coverage Sufficient",
                    "value": "YES" if avail.get("coverage_sufficient") else "NO",
                    "delta": f"Threshold: {thresh_pct:.0f}%",
                    "accent": ACCENT_GREEN if avail.get("coverage_sufficient") else ACCENT_RED,
                },
            ],
            columns_per_row=4,
        )

        c1, c2 = st.columns([1, 2])
        with c1:
            st.plotly_chart(build_label_coverage_gauge_chart(cov_pct, threshold_pct=thresh_pct), use_container_width=True)
        with c2:
            st.plotly_chart(
                build_matched_vs_pending_chart(
                    matched=int(avail.get("labels_received", 0)),
                    pending=int(avail.get("pending_labels", 0)),
                    duplicates=int(avail.get("duplicate_labels", 0)),
                    invalids=int(avail.get("invalid_labels", 0)),
                    unknowns=int(avail.get("unknown_event_ids", 0)),
                ),
                use_container_width=True,
            )

        st.plotly_chart(build_label_delay_histogram(data["delay_seconds"]), use_container_width=True)

    if data["all_store_summaries"]:
        st.markdown('<div class="dg-section-title">All Recorded Phase 5 Label Experiments</div>', unsafe_allow_html=True)
        summary_df = pd.DataFrame(
            [
                {
                    "Experiment ID": r.get("experiment_id"),
                    "Scenario": r.get("title"),
                    "Total Preds": r.get("total_predictions"),
                    "Matched": r.get("labels_received"),
                    "Pending": r.get("pending_labels"),
                    "Coverage (%)": r.get("label_coverage_pct"),
                    "Duplicates": r.get("duplicate_labels"),
                    "Invalid": r.get("invalid_labels"),
                    "Unknown IDs": r.get("unknown_event_ids"),
                    "Avg Delay (s)": r.get("average_delay_seconds"),
                }
                for r in data["all_store_summaries"]
            ]
        )
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

    render_provenance_footer(data["provenance"])
