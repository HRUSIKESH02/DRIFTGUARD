"""Shared Streamlit UI widgets (KPI grid, banners, provenance footer) for DriftGuard."""

from __future__ import annotations

import html
from typing import Any, Sequence

import streamlit as st

from ..config import BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY
from .styles import status_badge_html


def render_page_header(title: str, subtitle: str, status: str | None = None) -> None:
    """Render a consistent dark observability page header with optional status badge."""
    badge = status_badge_html(status) if status else ""
    st.markdown(
        f"""
        <div class="dg-header-banner">
            <div style="display:flex; justify-content:space-between; align-items:center; gap:12px; flex-wrap:wrap;">
                <div>
                    <div class="dg-header-title">{html.escape(title)}</div>
                    <p class="dg-header-subtitle">{html.escape(subtitle)}</p>
                </div>
                <div>{badge}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_row(items: Sequence[dict[str, Any]], columns_per_row: int = 4) -> None:
    """Render responsive rows of dark KPI cards."""
    if not items:
        return
    for start in range(0, len(items), columns_per_row):
        chunk = items[start : start + columns_per_row]
        cols = st.columns(columns_per_row)
        for col, item in zip(cols, chunk):
            label = html.escape(str(item.get("label", "")))
            value = html.escape(str(item.get("value", "N/A")))
            delta = html.escape(str(item.get("delta", "")))
            accent = str(item.get("accent", TEXT_PRIMARY))
            with col:
                st.markdown(
                    f"""
                    <div class="dg-kpi-card">
                        <div class="dg-kpi-label">{label}</div>
                        <div class="dg-kpi-value" style="color:{accent};">{value}</div>
                        <div class="dg-kpi-delta">{delta}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def render_unavailable_notice(title: str, reason: str) -> None:
    """Explicitly indicate unavailable or insufficient monitoring evidence instead of fabricating data."""
    st.info(f"**{title}:** {reason}")


def render_provenance_footer(provenance: dict[str, Any]) -> None:
    """Display data source paths, load timestamp, record counts, and any missing/corrupt warnings."""
    warnings = list(provenance.get("warnings") or [])
    if warnings:
        for warn in warnings:
            st.warning(warn)

    with st.expander("Data Provenance & Source Integrity", expanded=False):
        st.caption(
            f"Last loaded (UTC): `{provenance.get('last_updated', 'unknown')}` | "
            f"Records loaded: `{provenance.get('records_loaded', {})}`"
        )
        sources = provenance.get("data_sources") or []
        if sources:
            st.dataframe(sources, use_container_width=True, hide_index=True)
        else:
            st.markdown(
                f"<span style='color:{TEXT_MUTED}; border-top:1px solid {BORDER_SUBTLE};'>No file sources recorded.</span>",
                unsafe_allow_html=True,
            )
