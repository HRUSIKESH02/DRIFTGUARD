"""Dark-navy/charcoal theme CSS and severity badge helpers for DriftGuard Streamlit UI."""

from __future__ import annotations

import html
import streamlit as st

from ..config import (
    ACCENT_CYAN,
    BG_CANVAS,
    BG_CARD,
    BG_SURFACE,
    BORDER_SUBTLE,
    PRIORITY_COLORS,
    SEVERITY_COLORS,
    STATUS_COLORS,
    TEXT_MUTED,
    TEXT_PRIMARY,
)


def inject_dashboard_css() -> None:
    """Inject clean dark-themed observability platform styling into Streamlit."""
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {BG_CANVAS};
            color: {TEXT_PRIMARY};
        }}
        .block-container {{
            padding-top: 3.1rem;
            padding-bottom: 2rem;
            max-width: 1380px;
        }}
        section[data-testid="stSidebar"] {{
            background-color: {BG_SURFACE};
            border-right: 1px solid {BORDER_SUBTLE};
        }}
        /* Modern horizontal top-nav pill styling */
        div[data-testid="stRadio"][aria-label="Top Navigation"] > div {{
            flex-direction: row;
            gap: 8px;
            flex-wrap: wrap;
            background: {BG_SURFACE};
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 12px;
            padding: 6px;
        }}
        div[data-testid="stRadio"] > div[role="radiogroup"] label {{
            border-radius: 8px;
            padding: 6px 14px;
            transition: background-color 0.15s ease, border-color 0.15s ease;
        }}
        .dg-header-banner {{
            background: linear-gradient(135deg, {BG_SURFACE} 0%, {BG_CARD} 100%);
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 10px;
            padding: 16px 20px;
            margin-bottom: 16px;
        }}
        .dg-header-title {{
            font-size: 1.45rem;
            font-weight: 700;
            color: {TEXT_PRIMARY};
            margin: 0 0 4px 0;
        }}
        .dg-header-subtitle {{
            font-size: 0.90rem;
            color: {TEXT_MUTED};
            margin: 0;
        }}
        .dg-kpi-card {{
            background-color: {BG_SURFACE};
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 10px;
            padding: 14px 16px;
            min-height: 104px;
            margin-bottom: 10px;
            transition: border-color 0.2s ease, transform 0.15s ease;
        }}
        .dg-kpi-card:hover {{
            border-color: {ACCENT_CYAN}88;
        }}
        .dg-kpi-label {{
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {TEXT_MUTED};
            margin-bottom: 6px;
        }}
        .dg-kpi-value {{
            font-size: 1.55rem;
            font-weight: 700;
            color: {TEXT_PRIMARY};
            line-height: 1.15;
            margin-bottom: 4px;
        }}
        .dg-kpi-delta {{
            font-size: 0.80rem;
            color: {ACCENT_CYAN};
        }}
        .dg-panel {{
            background-color: {BG_SURFACE};
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 10px;
            padding: 16px 18px;
            margin-bottom: 14px;
        }}
        .dg-badge {{
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.03em;
            border: 1px solid transparent;
        }}
        .dg-section-title {{
            font-size: 1.05rem;
            font-weight: 600;
            color: {TEXT_PRIMARY};
            margin: 12px 0 8px 0;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def status_badge_html(status: str) -> str:
    """Return an inline HTML pill badge styled for an AlertStatus."""
    key = str(status or "UNAVAILABLE").upper()
    color = STATUS_COLORS.get(key, "#64748B")
    safe_text = html.escape(key)
    return (
        f'<span class="dg-badge" style="color:{color}; '
        f'background-color:{color}20; border-color:{color}55;">{safe_text}</span>'
    )


def severity_badge_html(severity: str) -> str:
    """Return an inline HTML pill badge styled for AlertSeverity."""
    key = str(severity or "none").lower()
    color = SEVERITY_COLORS.get(key, "#64748B")
    safe_text = html.escape(key.upper())
    return (
        f'<span class="dg-badge" style="color:{color}; '
        f'background-color:{color}20; border-color:{color}55;">{safe_text}</span>'
    )


def priority_badge_html(priority: str) -> str:
    """Return an inline HTML pill badge styled for Recommendation priority."""
    key = str(priority or "low").lower()
    color = PRIORITY_COLORS.get(key, "#38BDF8")
    safe_text = html.escape(key.upper())
    return (
        f'<span class="dg-badge" style="color:{color}; '
        f'background-color:{color}20; border-color:{color}55;">{safe_text} PRIORITY</span>'
    )
