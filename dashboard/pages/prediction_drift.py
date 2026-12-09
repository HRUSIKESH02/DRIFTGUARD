"""Page 3: Prediction Class & Probability Drift Monitoring."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ..components.charts import (
    build_prediction_distribution_chart,
    build_probability_histogram_chart,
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
    """Render the Prediction Drift page."""
    init = loader.load_prediction_drift_data()
    windows = init["available_windows"]
    selected_window = st.selectbox(
        "Monitoring Window / Experiment",
        options=windows if windows else ["unavailable"],
        index=0,
        key="pd_window_select",
    )
    data = loader.load_prediction_drift_data(window_id=None if selected_window == "unavailable" else selected_window)

    badge = "INSUFFICIENT_EVIDENCE" if data["status"] == "insufficient_samples" else ("WARNING" if data["detected"] else "NORMAL")
    render_page_header(
        title="Prediction Drift Monitoring",
        subtitle=data.get("explanation") or "Model-independent predicted class & probability shift detection.",
        status=badge,
    )

    render_kpi_row(
        [
            {
                "label": "Prediction Drift Status",
                "value": str(data["status"]).upper(),
                "delta": f"Severity: {str(data['severity']).upper()}",
                "accent": ACCENT_RED if data["detected"] else ACCENT_GREEN,
            },
            {
                "label": "Max Summary Effect Size",
                "value": f"{data['summary_score']:.4f}" if data.get("summary_score") is not None else "N/A",
                "delta": "KS / Cramér's V magnitude",
            },
            {
                "label": "Probability Output",
                "value": "SUPPORTED" if data["supports_probabilities"] else "UNAVAILABLE",
                "delta": "predict_proba comparison",
                "accent": ACCENT_CYAN if data["supports_probabilities"] else ACCENT_AMBER,
            },
            {
                "label": "Incoming / Reference Count",
                "value": f"{sum(data['incoming_class_counts'].values())} / {sum(data['reference_class_counts'].values())}",
                "delta": "Scored records",
            },
        ],
        columns_per_row=4,
    )

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(
            build_prediction_distribution_chart(
                data["reference_class_counts"],
                data["incoming_class_counts"],
                title="Reference vs Incoming Predicted Class Distribution",
            ),
            use_container_width=True,
        )
    with col2:
        if data["supports_probabilities"] and (data["reference_probabilities"] or data["incoming_probabilities"]):
            st.plotly_chart(
                build_probability_histogram_chart(
                    data["reference_probabilities"],
                    data["incoming_probabilities"],
                ),
                use_container_width=True,
            )
            if data["probability_note"]:
                st.caption(data["probability_note"])
        else:
            render_unavailable_notice(
                "Prediction Probabilities Unavailable",
                data["probability_note"] or "The selected model does not expose probability estimates.",
            )

    # Class count table
    all_classes = sorted(set(data["reference_class_counts"].keys()) | set(data["incoming_class_counts"].keys()))
    if all_classes:
        class_df = pd.DataFrame(
            [
                {
                    "Class Label": cls_name,
                    "Reference Count": data["reference_class_counts"].get(cls_name, 0),
                    "Incoming Count": data["incoming_class_counts"].get(cls_name, 0),
                }
                for cls_name in all_classes
            ]
        )
        st.markdown('<div class="dg-section-title">Predicted Class Counts</div>', unsafe_allow_html=True)
        st.dataframe(class_df, use_container_width=True, hide_index=True)

    if data["checks"]:
        checks_df = pd.DataFrame(
            [
                {
                    "Check": c.get("signal_name"),
                    "Method": c.get("statistical_method"),
                    "Statistic": c.get("test_statistic"),
                    "Effect Size": c.get("effect_size"),
                    "p-value": c.get("p_value"),
                    "Detected": c.get("detected"),
                    "Status": c.get("status"),
                    "Explanation": c.get("explanation"),
                }
                for c in data["checks"]
            ]
        )
        st.markdown('<div class="dg-section-title">Prediction Drift Statistical Checks</div>', unsafe_allow_html=True)
        st.dataframe(checks_df, use_container_width=True, hide_index=True)

    render_provenance_footer(data["provenance"])
