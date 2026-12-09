"""Page 5: Matched-Label Model Performance Monitoring."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ..components.charts import (
    build_confusion_matrix_heatmap,
    build_performance_comparison_chart,
    build_performance_trend_chart,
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
    """Render the Model Performance page using matched ground-truth labels only."""
    init = loader.load_performance_data()
    windows = init["available_windows"]
    selected_window = st.selectbox(
        "Labeled Evaluation Window / Experiment",
        options=windows if windows else ["unavailable"],
        index=0,
        key="perf_window_select",
    )
    data = loader.load_performance_data(window_id=None if selected_window == "unavailable" else selected_window)
    avail = data["availability"]
    ev = data["evaluation_metrics"]
    base = data["baseline_metrics"]
    sufficient = bool(data["evidence_sufficient"])

    status_key = "INSUFFICIENT_EVIDENCE" if not sufficient else ("WARNING" if data["performance_monitor"].get("detected") else "NORMAL")
    data_mode = data.get("data_mode", "HISTORICAL EXPERIMENT")
    render_page_header(
        title=f"Model Performance Monitoring ({data_mode})",
        subtitle=f"Window: {data.get('title') or data.get('window_id') or 'N/A'} (Pending labels excluded from evaluation)",
        status=status_key,
    )
    if data.get("replay_notice"):
        st.info(f"**{data_mode} NOTICE:** {data['replay_notice']}")

    if not sufficient:
        render_unavailable_notice(
            "INSUFFICIENT_EVIDENCE",
            (
                f"Matched labels={ev.get('sample_count', 0)}, Pending excluded={ev.get('pending_excluded_count', avail.get('pending_labels', 0))}, "
                f"Coverage={avail.get('label_coverage_pct', 0.0):.1f}% (threshold={avail.get('coverage_threshold', 0.2)*100:.0f}%). "
                "Pending or missing labels are never treated as incorrect predictions."
            ),
        )

    def _fmt(val: object) -> str:
        return f"{float(val):.4f}" if sufficient and val is not None else "INSUFFICIENT"

    render_kpi_row(
        [
            {
                "label": "Evaluation Status",
                "value": data["status"],
                "delta": f"Matched={ev.get('sample_count', 0)} | Pending Excluded={ev.get('pending_excluded_count', avail.get('pending_labels', 0))}",
                "accent": ACCENT_AMBER if not sufficient else ACCENT_CYAN,
            },
            {
                "label": "Accuracy",
                "value": _fmt(ev.get("accuracy")),
                "delta": f"Baseline: {base.get('accuracy'):.4f}" if base.get("accuracy") is not None else "No baseline",
                "accent": ACCENT_GREEN if sufficient else ACCENT_AMBER,
            },
            {
                "label": "Precision / Recall",
                "value": f"{_fmt(ev.get('precision'))} / {_fmt(ev.get('recall'))}" if sufficient else "INSUFFICIENT",
                "delta": "Matched labeled subset only",
            },
            {
                "label": "F1-Score / ROC-AUC",
                "value": (
                    f"{float(ev['f1_score']):.4f} / {float(ev['roc_auc']):.4f}"
                    if sufficient and ev.get("roc_auc") is not None
                    else (_fmt(ev.get("f1_score")) if sufficient else "INSUFFICIENT")
                ),
                "delta": ev.get("roc_auc_reason") or "Baseline comparison active",
                "accent": ACCENT_RED if data["performance_monitor"].get("detected") and sufficient else ACCENT_GREEN,
            },
        ],
        columns_per_row=4,
    )

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(
            build_performance_comparison_chart(base, ev, evidence_sufficient=sufficient),
            use_container_width=True,
        )
    with col2:
        st.plotly_chart(
            build_confusion_matrix_heatmap(
                ev.get("confusion_matrix") if sufficient else None,
                ev.get("class_labels"),
            ),
            use_container_width=True,
        )

    st.plotly_chart(build_performance_trend_chart(data["trend"]), use_container_width=True)

    checks = data["performance_monitor"].get("checks") or []
    if checks:
        st.markdown('<div class="dg-section-title">Performance Monitor Checks</div>', unsafe_allow_html=True)
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Check": c.get("signal_name"),
                        "Drop / Stat": c.get("test_statistic"),
                        "Threshold": c.get("configured_threshold"),
                        "Detected": c.get("detected"),
                        "Status": c.get("status"),
                        "Explanation": c.get("explanation"),
                    }
                    for c in checks
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )

    render_provenance_footer(data["provenance"])
