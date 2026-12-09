"""Consolidated Alerts, Root Cause Analysis, and Advisory Recommendations view."""

from __future__ import annotations

import streamlit as st

from ..data_loader import DriftGuardDashboardDataLoader
from . import alert_center, recommendations, root_cause


def render(loader: DriftGuardDashboardDataLoader) -> None:
    """Render alert history, root-cause diagnostics, and advisory recommendations in clean tabs."""
    tab_alerts, tab_rca, tab_recs = st.tabs(
        [
            "🚨 Alert History & Filters",
            "🔬 Root Cause Validation",
            "💡 Advisory Recommendations",
        ]
    )
    with tab_alerts:
        alert_center.render(loader)
    with tab_rca:
        root_cause.render(loader)
    with tab_recs:
        recommendations.render(loader)
