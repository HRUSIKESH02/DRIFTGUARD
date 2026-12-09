"""Consolidated Monitoring Signals view with interactive sub-tabs for all 5 signals."""

from __future__ import annotations

import streamlit as st

from ..components.widgets import render_kpi_row
from ..config import ACCENT_AMBER, ACCENT_CYAN, ACCENT_GREEN, ACCENT_RED
from ..data_loader import DriftGuardDashboardDataLoader
from . import (
    data_drift,
    data_quality,
    label_monitoring,
    model_performance,
    prediction_drift,
)


def render(loader: DriftGuardDashboardDataLoader) -> None:
    """Render all 5 monitoring signals inside clean interactive tabs."""
    dd = loader.load_drift_data()
    pd_data = loader.load_prediction_drift_data()
    dq = loader.load_data_quality_data()
    perf = loader.load_performance_data()
    avail = perf.get("availability") or {}

    dd_cnt = int((dd.get("summary") or {}).get("fdr_drifted_count") or 0)
    dd_tot = int((dd.get("summary") or {}).get("total_features") or 0)
    pd_det = bool(pd_data.get("detected"))
    dq_det = bool(dq.get("detected"))
    cov_pct = avail.get("label_coverage_pct")
    perf_ok = bool(perf.get("evidence_sufficient"))
    perf_drop = bool((perf.get("performance_monitor") or {}).get("detected"))

    render_kpi_row(
        [
            {
                "label": "1. Data Drift (BH-FDR)",
                "value": f"{dd_cnt} / {dd_tot} Shifted" if dd_cnt else f"Stable ({dd_tot})",
                "delta": "KS & Chi-Square + PSI",
                "accent": ACCENT_AMBER if dd_cnt else ACCENT_GREEN,
            },
            {
                "label": "2. Prediction Drift",
                "value": "SHIFTED" if pd_det else "STABLE",
                "delta": f"Score {pd_data['summary_score']:.3f}" if pd_data.get("summary_score") is not None else "Score N/A",
                "accent": ACCENT_AMBER if pd_det else ACCENT_GREEN,
            },
            {
                "label": "3. Data Quality",
                "value": "ISSUE DETECTED" if dq_det else "CLEAN",
                "delta": "Missing / Schema checks",
                "accent": ACCENT_RED if dq_det else ACCENT_GREEN,
            },
            {
                "label": "4. Labels & 5. Perf",
                "value": ("DEGRADED" if perf_drop else "HEALTHY") if perf_ok else "PENDING LABELS",
                "delta": f"Coverage: {cov_pct:.1f}%" if cov_pct is not None else "Coverage N/A",
                "accent": (ACCENT_RED if perf_drop else ACCENT_GREEN) if perf_ok else ACCENT_CYAN,
            },
        ],
        columns_per_row=4,
    )

    tab_dd, tab_pd, tab_dq, tab_lbl, tab_perf = st.tabs(
        [
            "📊 Data Drift (KS & PSI)",
            "🎯 Prediction Drift",
            "🧹 Data Quality",
            "🏷️ Label Availability",
            "📈 Model Performance",
        ]
    )
    with tab_dd:
        data_drift.render(loader)
    with tab_pd:
        prediction_drift.render(loader)
    with tab_dq:
        data_quality.render(loader)
    with tab_lbl:
        label_monitoring.render(loader)
    with tab_perf:
        model_performance.render(loader)
