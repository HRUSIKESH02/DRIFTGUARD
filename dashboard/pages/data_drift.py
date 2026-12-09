"""Page 2: Feature-Level Data Drift & BH-FDR Significance Inspection."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ..components.charts import (
    build_categorical_feature_distribution_chart,
    build_drifted_donut_chart,
    build_feature_drift_bar_chart,
    build_numerical_feature_distribution_chart,
    build_significance_comparison_chart,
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
    """Render the Data Drift monitoring page."""
    initial = loader.load_drift_data()
    windows = initial["available_windows"]
    selected_window = st.selectbox(
        "Monitoring Window / Experiment",
        options=windows if windows else ["unavailable"],
        index=0,
        key="dd_window_select",
    )
    payload = loader.load_drift_data(window_id=None if selected_window == "unavailable" else selected_window)
    summary = payload["summary"]
    features = payload["features"]

    status_badge = "INSUFFICIENT_EVIDENCE" if summary.get("insufficient_samples") else ("WARNING" if summary["fdr_drifted_count"] > 0 else "NORMAL")
    render_page_header(
        title="Data Drift Monitoring",
        subtitle=f"Window: {summary.get('title') or summary.get('window_id') or 'N/A'} | Source: {summary.get('data_source') or 'N/A'}",
        status=status_badge,
    )

    if summary.get("notes"):
        st.caption(summary["notes"])

    fdr_cnt = int(summary["fdr_drifted_count"])
    raw_only_cnt = max(0, int(summary["raw_drifted_count"]) - fdr_cnt)
    stable_cnt = max(0, int(summary["total_features"]) - fdr_cnt - raw_only_cnt)

    render_kpi_row(
        [
            {"label": "Evaluated Features", "value": f"{summary['total_features']}"},
            {
                "label": "BH-FDR Confirmed Drift",
                "value": f"{fdr_cnt}",
                "delta": f"alpha = {summary['alpha']:.2f}",
                "accent": ACCENT_RED if fdr_cnt > 0 else ACCENT_GREEN,
            },
            {
                "label": "Raw-Only Hits (Filtered)",
                "value": f"{raw_only_cnt}",
                "delta": "Suppressed by BH-FDR",
                "accent": ACCENT_AMBER if raw_only_cnt > 0 else ACCENT_GREEN,
            },
            {
                "label": "Sample Sizes (Inc / Ref)",
                "value": f"{summary['sample_size']} / {summary.get('reference_sample_size') or 'N/A'}",
                "delta": f"Detector status: {summary['status']}",
            },
        ],
        columns_per_row=4,
    )

    f_c1, f_c2, f_c3 = st.columns([1.1, 1.4, 1.5])
    only_drifted = f_c1.toggle("Show Only Drifted Features", value=False, key="dd_only_drifted")
    custom_alpha = f_c2.slider(
        "Interactive Significance Alpha",
        min_value=0.01,
        max_value=0.10,
        value=float(summary["alpha"]),
        step=0.01,
        key="dd_alpha_slider",
    )
    name_filter = f_c3.text_input(
        "Filter Features by Name",
        value="",
        placeholder="e.g. MonthlyCharges, Contract...",
        key="dd_name_filter",
    ).strip().lower()

    filtered_features = [
        f
        for f in features
        if (not only_drifted or f.get("fdr_detected") or (f.get("p_value") is not None and float(f["p_value"]) < custom_alpha))
        and (not name_filter or name_filter in str(f.get("feature_name", "")).lower())
    ]

    st.plotly_chart(build_feature_drift_bar_chart(filtered_features), use_container_width=True)

    c1, c2 = st.columns([2, 1])
    with c1:
        st.plotly_chart(
            build_significance_comparison_chart(filtered_features, alpha=float(custom_alpha)),
            use_container_width=True,
        )
    with c2:
        st.plotly_chart(
            build_drifted_donut_chart(fdr_cnt, raw_only_cnt, stable_cnt),
            use_container_width=True,
        )

    st.markdown('<div class="dg-section-title">Feature Distribution & Statistical Test Comparison</div>', unsafe_allow_html=True)
    if not features:
        render_unavailable_notice("Feature Checks", "No feature-level drift checks were found for this window.")
    else:
        feat_names = [f["feature_name"] for f in features]
        chosen_feature = st.selectbox("Inspect Feature", options=feat_names, key="dd_feature_select")
        cmp_data = loader.load_feature_comparison(
            feature_name=chosen_feature,
            window_id=summary.get("window_id"),
        )
        chk = cmp_data["check"] or {}
        ftype = chk.get("feature_type", "categorical")

        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Statistical Test", str(chk.get("statistical_method", "N/A")))
        d2.metric("Test Statistic / Effect", f"{chk.get('test_statistic'):.4f}" if chk.get("test_statistic") is not None else "N/A")
        d3.metric("Raw p-value", f"{chk.get('p_value'):.4g}" if chk.get("p_value") is not None else "N/A")
        d4.metric("BH-FDR q-value", f"{chk.get('fdr_q_value'):.4g}" if chk.get("fdr_q_value") is not None else "N/A")

        st.caption(
            f"Reference n={chk.get('reference_sample_size') or 'N/A'} | "
            f"Incoming n={chk.get('sample_size') or 'N/A'} | "
            f"BH-FDR Confirmed Drift={chk.get('fdr_detected')} | "
            f"{chk.get('explanation', '')}"
        )

        if ftype == "numerical":
            use_box = st.toggle("Show Boxplot instead of Histogram", value=False, key="dd_num_box")
            st.plotly_chart(
                build_numerical_feature_distribution_chart(
                    chosen_feature,
                    cmp_data["reference_values"],
                    cmp_data["incoming_values"],
                    use_boxplot=use_box,
                ),
                use_container_width=True,
            )
        else:
            st.plotly_chart(
                build_categorical_feature_distribution_chart(
                    chosen_feature,
                    cmp_data["reference_values"],
                    cmp_data["incoming_values"],
                ),
                use_container_width=True,
            )

        if not cmp_data["incoming_distribution_available"]:
            render_unavailable_notice(
                "Incoming Row-Level Distribution Unavailable",
                cmp_data["incoming_note"],
            )
            if chk.get("metadata"):
                st.json(chk["metadata"])

        table_df = pd.DataFrame(
            [
                {
                    "Feature": f["feature_name"],
                    "Type": f["feature_type"],
                    "Method": f["statistical_method"],
                    "Effect Size": f["effect_size"],
                    "Raw p-value": f["p_value"],
                    "BH-FDR q-value": f["fdr_q_value"],
                    "BH-FDR Drift": f["fdr_detected"],
                    "Raw Drift": f["raw_detected"],
                    "Sample Size": f["sample_size"],
                }
                for f in filtered_features
            ]
        )
        st.markdown('<div class="dg-section-title">Filtered Feature Checks</div>', unsafe_allow_html=True)
        st.dataframe(table_df, use_container_width=True, hide_index=True)

    render_provenance_footer(payload["provenance"])
