"""Theme configuration, navigation registry, and path settings for the DriftGuard dashboard."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import plotly.graph_objects as go

from src.core import ConfigManager, DriftGuardConfig

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DASHBOARD_PAGES: tuple[str, ...] = (
    "Home Overview",
    "Cross-Model Drift Impact",
    "Monitoring Signals",
    "Alerts & Root Cause",
)

# Dark navy / charcoal ML observability color palette
BG_CANVAS = "#0B1120"
BG_SURFACE = "#111827"
BG_CARD = "#1E293B"
BORDER_SUBTLE = "#334155"
TEXT_PRIMARY = "#F8FAFC"
TEXT_MUTED = "#94A3B8"
ACCENT_CYAN = "#38BDF8"
ACCENT_INDIGO = "#818CF8"
ACCENT_TEAL = "#2DD4BF"
ACCENT_AMBER = "#F59E0B"
ACCENT_RED = "#EF4444"
ACCENT_GREEN = "#22C55E"
ACCENT_PURPLE = "#A78BFA"

STATUS_COLORS: dict[str, str] = {
    "NORMAL": "#22C55E",
    "WATCH": "#EAB308",
    "WARNING": "#F59E0B",
    "CRITICAL": "#EF4444",
    "INSUFFICIENT_EVIDENCE": "#64748B",
    "UNAVAILABLE": "#475569",
}

SEVERITY_COLORS: dict[str, str] = {
    "none": "#22C55E",
    "info": "#38BDF8",
    "low": "#FBBF24",
    "medium": "#F59E0B",
    "high": "#F97316",
    "critical": "#EF4444",
}

PRIORITY_COLORS: dict[str, str] = {
    "high": "#EF4444",
    "medium": "#F59E0B",
    "low": "#38BDF8",
}


@dataclass(frozen=True, slots=True)
class DashboardPaths:
    """Resolved read-only paths inspected by the DriftGuard dashboard and API."""

    project_root: Path
    config_file: Path
    reference_dataset: Path
    model_path: Path
    stream_predictions_file: Path
    stream_labels_file: Path
    stream_failed_events_file: Path
    baseline_evaluation_json: Path
    phase4_experiments_json: Path
    phase5_experiments_json: Path
    phase6_experiments_json: Path
    phase7_experiments_json: Path
    phase5_stores_dir: Path
    live_data_dir: Path
    live_predictions_file: Path
    live_labels_file: Path
    live_failed_events_file: Path
    live_monitoring_state_file: Path
    live_labels_db: Path
    live_alerts_db: Path
    legacy_labels_db: Path
    legacy_alerts_db: Path
    models_registry_json: Path
    multi_model_evaluation_json: Path
    multi_model_dir: Path
    multi_model_summary_json: Path
    cross_model_drift_json: Path


def resolve_dashboard_paths(
    project_root: Path = PROJECT_ROOT,
    config_path: Path = Path("configs/default_config.json"),
) -> tuple[DriftGuardConfig, DashboardPaths]:
    """Load DriftGuard config and resolve read-only artifact paths without mutating files."""
    root = Path(project_root).resolve()
    cfg_file = config_path if config_path.is_absolute() else (root / config_path)
    cfg_manager = ConfigManager(project_root=root)
    config = cfg_manager.load(cfg_file)

    exp_dir = Path(config.paths.experiments_dir)
    paths = DashboardPaths(
        project_root=root,
        config_file=cfg_file,
        reference_dataset=Path(config.data.reference_file),
        model_path=Path(config.model.model_path),
        stream_predictions_file=Path(config.streaming.predictions_output_file),
        stream_labels_file=Path(config.streaming.labels_output_file),
        stream_failed_events_file=Path(config.streaming.failed_events_file),
        baseline_evaluation_json=exp_dir / "baseline_evaluation.json",
        phase4_experiments_json=exp_dir / "phase4_drift_experiments.json",
        phase5_experiments_json=exp_dir / "phase5_label_experiments.json",
        phase6_experiments_json=exp_dir / "phase6_escalation_experiments.json",
        phase7_experiments_json=exp_dir / "phase7_diagnostic_experiments.json",
        phase5_stores_dir=exp_dir / "phase5_stores",
        live_data_dir=Path(config.live.live_data_dir),
        live_predictions_file=Path(config.live.predictions_output_file),
        live_labels_file=Path(config.live.labels_output_file),
        live_failed_events_file=Path(config.live.failed_events_file),
        live_monitoring_state_file=Path(config.live.monitoring_state_file),
        live_labels_db=Path(config.live.labels_db_path),
        live_alerts_db=Path(config.live.alerts_db_path),
        legacy_labels_db=Path(config.labels.store_db_path),
        legacy_alerts_db=Path(config.alerting.alert_history_db_path),
        models_registry_json=root / "models" / "registry" / "registry.json",
        multi_model_evaluation_json=exp_dir / "multi_model_evaluation.json",
        multi_model_dir=root / "data" / "multi_model",
        multi_model_summary_json=root / "data" / "multi_model" / "multi_model_monitoring_summary.json",
        cross_model_drift_json=exp_dir / "cross_model_drift_comparison.json",
    )
    return config, paths


def apply_dark_layout(
    fig: go.Figure,
    title: str | None = None,
    height: int = 360,
    xaxis_title: str | None = None,
    yaxis_title: str | None = None,
    **kwargs: Any,
) -> go.Figure:
    """Apply consistent dark navy/charcoal ML observability styling to any Plotly figure."""
    layout_kwargs: dict[str, Any] = {
        "template": "plotly_dark",
        "paper_bgcolor": "rgba(17, 24, 39, 0.0)",
        "plot_bgcolor": "rgba(15, 23, 42, 0.72)",
        "font": {"family": "Inter, Segoe UI, sans-serif", "color": TEXT_PRIMARY, "size": 12},
        "height": height,
        "margin": {"l": 48, "r": 24, "t": 76 if title else 28, "b": 48},
        "legend": {
            "bgcolor": "rgba(17, 24, 39, 0.72)",
            "bordercolor": BORDER_SUBTLE,
            "borderwidth": 1,
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.01,
            "xanchor": "right",
            "x": 1.0,
        },
        "xaxis": {"gridcolor": "#1E293B", "zerolinecolor": BORDER_SUBTLE},
        "yaxis": {"gridcolor": "#1E293B", "zerolinecolor": BORDER_SUBTLE},
    }
    if title:
        layout_kwargs["title"] = {
            "text": title,
            "font": {"size": 14, "color": TEXT_PRIMARY},
            "x": 0.01,
            "y": 0.96,
            "xanchor": "left",
            "yanchor": "top",
        }
    if xaxis_title:
        layout_kwargs["xaxis"]["title"] = xaxis_title
    if yaxis_title:
        layout_kwargs["yaxis"]["title"] = yaxis_title

    layout_kwargs.update(kwargs)
    fig.update_layout(**layout_kwargs)
    return fig
