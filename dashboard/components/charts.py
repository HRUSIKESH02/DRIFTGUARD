"""Plotly chart builders for all DriftGuard monitoring, label, and diagnostic views.

Every builder accepts actual loaded monitoring outputs and handles empty/missing
datasets gracefully without fabricating metrics or distributions.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from ..config import (
    ACCENT_AMBER,
    ACCENT_CYAN,
    ACCENT_GREEN,
    ACCENT_INDIGO,
    ACCENT_PURPLE,
    ACCENT_RED,
    ACCENT_TEAL,
    BORDER_SUBTLE,
    STATUS_COLORS,
    TEXT_MUTED,
    TEXT_PRIMARY,
    apply_dark_layout,
)


def _empty_figure(title: str, message: str, height: int = 340) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font={"size": 13, "color": TEXT_MUTED},
    )
    apply_dark_layout(fig, title=title, height=height)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def build_event_timeline_chart(event_timeline: list[dict[str, Any]]) -> go.Figure:
    """Plot processed vs failed streaming events over recorded timestamps."""
    if not event_timeline:
        return _empty_figure("Event Processing Timeline", "No streaming event timestamps available.")

    df = pd.DataFrame(event_timeline)
    df["dt"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["dt"])
    if df.empty:
        return _empty_figure("Event Processing Timeline", "Event timestamps could not be parsed.")

    span_seconds = (df["dt"].max() - df["dt"].min()).total_seconds()
    freq = "1min" if span_seconds > 180 else "1s"
    df["bucket"] = df["dt"].dt.floor(freq)
    grouped = df.groupby(["bucket", "status"]).size().reset_index(name="count").sort_values("bucket")

    fig = go.Figure()
    for status_name, color in (("processed", ACCENT_CYAN), ("failed", ACCENT_RED)):
        sub = grouped[grouped["status"] == status_name]
        if not sub.empty:
            fig.add_trace(
                go.Bar(
                    x=sub["bucket"],
                    y=sub["count"],
                    name=status_name.title(),
                    marker_color=color,
                )
            )
    return apply_dark_layout(
        fig,
        title=f"Event Processing Timeline ({len(df)} recorded events, bucket={freq})",
        xaxis_title="Timestamp (UTC)",
        yaxis_title="Event Count",
        barmode="stack",
    )


def build_prediction_distribution_chart(
    reference_counts: dict[str, int],
    incoming_counts: dict[str, int],
    title: str = "Predicted Class Distribution (Reference vs Incoming)",
) -> go.Figure:
    """Compare normalized reference vs incoming predicted class proportions."""
    if not reference_counts and not incoming_counts:
        return _empty_figure(title, "Prediction class distributions unavailable.")

    classes = sorted(set(reference_counts.keys()) | set(incoming_counts.keys()))
    ref_total = max(1, sum(reference_counts.values()))
    inc_total = max(1, sum(incoming_counts.values()))

    fig = go.Figure()
    if reference_counts:
        ref_pct = [reference_counts.get(c, 0) / ref_total * 100.0 for c in classes]
        fig.add_trace(
            go.Bar(
                x=[f"Class {c}" for c in classes],
                y=ref_pct,
                name="Reference (%)",
                marker_color=ACCENT_INDIGO,
                text=[f"{p:.1f}% ({reference_counts.get(c, 0)})" for c, p in zip(classes, ref_pct)],
                textposition="auto",
            )
        )
    if incoming_counts:
        inc_pct = [incoming_counts.get(c, 0) / inc_total * 100.0 for c in classes]
        fig.add_trace(
            go.Bar(
                x=[f"Class {c}" for c in classes],
                y=inc_pct,
                name="Incoming (%)",
                marker_color=ACCENT_CYAN,
                text=[f"{p:.1f}% ({incoming_counts.get(c, 0)})" for c, p in zip(classes, inc_pct)],
                textposition="auto",
            )
        )
    return apply_dark_layout(
        fig,
        title=title,
        xaxis_title="Predicted Class",
        yaxis_title="Share (%)",
        barmode="group",
    )


def build_alert_distribution_chart(status_distribution: dict[str, int]) -> go.Figure:
    """Visualize NORMAL, WARNING, CRITICAL, INSUFFICIENT_EVIDENCE counts."""
    ordered = ["NORMAL", "WARNING", "CRITICAL", "INSUFFICIENT_EVIDENCE"]
    values = [int(status_distribution.get(s, 0)) for s in ordered]
    if sum(values) == 0:
        return _empty_figure("Alert Distribution", "No recorded alert evaluations found.")

    fig = go.Figure(
        data=[
            go.Bar(
                x=ordered,
                y=values,
                marker_color=[STATUS_COLORS[s] for s in ordered],
                text=values,
                textposition="auto",
            )
        ]
    )
    return apply_dark_layout(
        fig,
        title="Alert Status Distribution Across Recorded Windows",
        xaxis_title="Alert Status",
        yaxis_title="Window / Alert Count",
    )


def build_alert_timeline_chart(
    alert_records: list[dict[str, Any]],
    phase6_windows: list[dict[str, Any]],
) -> go.Figure:
    """Plot alert severity trajectory across recorded timestamps or window sequence."""
    status_score = {"NORMAL": 0, "INSUFFICIENT_EVIDENCE": 1, "WARNING": 2, "CRITICAL": 3}

    # Prefer genuine chronological records if multiple distinct timestamps exist in live alert store
    live_with_ts = [
        a for a in alert_records if a.get("source") == "live_sqlite_alert_store" and a.get("timestamp")
    ]
    if len(live_with_ts) >= 2:
        ordered = sorted(live_with_ts, key=lambda r: r["timestamp"])
        xs = [r["timestamp"] for r in ordered]
        ys = [status_score.get(r["status"], 0) for r in ordered]
        statuses = [r["status"] for r in ordered]
        title = "Alert Escalation Timeline (Live SQLite History)"
        xlab = "Recorded Timestamp (UTC)"
    elif phase6_windows:
        # Show the first seed (seed=101, 18 ordered windows) or full recorded evaluation trajectory honestly
        first_seed = phase6_windows[0].get("seed")
        seq = [w for w in phase6_windows if w.get("seed") == first_seed] or phase6_windows[:20]
        xs = [str(w.get("window_id", f"win-{i+1}")) for i, w in enumerate(seq)]
        ys = [status_score.get(str(w.get("driftguard_status")), 0) for w in seq]
        statuses = [str(w.get("driftguard_status")) for w in seq]
        title = f"Recorded Window Escalation Sequence (Phase 6 Seed {first_seed})"
        xlab = "Monitoring Window"
    elif alert_records:
        ordered = list(reversed(alert_records))
        xs = [str(a.get("batch_id") or a.get("alert_id")[:8]) for a in ordered]
        ys = [status_score.get(str(a.get("status")), 0) for a in ordered]
        statuses = [str(a.get("status")) for a in ordered]
        title = "Recorded Alert Snapshot Across Diagnostic Cases"
        xlab = "Diagnostic Case / Batch"
    else:
        return _empty_figure("Alert Timeline", "No historical alert records available.")

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="lines+markers",
            line={"color": ACCENT_CYAN, "width": 2},
            marker={
                "size": 10,
                "color": [STATUS_COLORS.get(s, ACCENT_CYAN) for s in statuses],
                "line": {"color": TEXT_PRIMARY, "width": 1},
            },
            text=statuses,
            hovertemplate="Window: %{x}<br>Status: %{text}<extra></extra>",
            name="Alert Status",
        )
    )
    apply_dark_layout(fig, title=title, xaxis_title=xlab, yaxis_title="Alert Level")
    fig.update_yaxes(
        tickmode="array",
        tickvals=[0, 1, 2, 3],
        ticktext=["NORMAL", "INSUFFICIENT_EVIDENCE", "WARNING", "CRITICAL"],
        range=[-0.3, 3.3],
    )
    return fig


def build_feature_drift_bar_chart(features: list[dict[str, Any]]) -> go.Figure:
    """Plot KS statistic (numerical) and Cramer's V / effect size (categorical) highlighting FDR drift."""
    if not features:
        return _empty_figure("Feature Drift Effect Sizes", "No feature drift checks available.")

    ordered = sorted(features, key=lambda f: float(f.get("effect_size") or 0.0), reverse=True)
    names = [f"{f['feature_name']} ({'KS' if f['feature_type']=='numerical' else 'Cramér V'})" for f in ordered]
    scores = [float(f.get("effect_size") or f.get("test_statistic") or 0.0) for f in ordered]
    colors = [
        ACCENT_RED if f["fdr_detected"] else (ACCENT_AMBER if f["raw_detected"] else ACCENT_CYAN)
        for f in ordered
    ]
    labels = [
        "Confirmed Drift (BH-FDR)" if f["fdr_detected"] else ("Raw-Only Hit" if f["raw_detected"] else "Stable")
        for f in ordered
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                x=names,
                y=scores,
                marker_color=colors,
                customdata=labels,
                hovertemplate="%{x}<br>Effect Size: %{y:.4f}<br>State: %{customdata}<extra></extra>",
            )
        ]
    )
    practical_thresh = float(ordered[0].get("practical_threshold") or 0.10)
    fig.add_hline(
        y=practical_thresh,
        line_dash="dash",
        line_color=ACCENT_AMBER,
        annotation_text=f"Practical threshold ({practical_thresh:.2f})",
        annotation_position="top right",
    )
    return apply_dark_layout(
        fig,
        title="Feature Drift Magnitude (KS Statistic / Cramér's V)",
        xaxis_title="Feature (Method)",
        yaxis_title="Effect Size",
        height=400,
    )


def build_significance_comparison_chart(features: list[dict[str, Any]], alpha: float = 0.05) -> go.Figure:
    """Plot raw p-values separately from BH-FDR adjusted q-values against alpha threshold."""
    valid = [f for f in features if f.get("p_value") is not None]
    if not valid:
        return _empty_figure("Statistical Significance (P-Values vs BH-FDR Q-Values)", "No hypothesis test p-values available.")

    ordered = sorted(valid, key=lambda f: float(f.get("fdr_q_value") if f.get("fdr_q_value") is not None else f["p_value"]))
    names = [f["feature_name"] for f in ordered]
    p_vals = [max(float(f["p_value"]), 1e-16) for f in ordered]
    q_vals = [max(float(f["fdr_q_value"]), 1e-16) if f.get("fdr_q_value") is not None else None for f in ordered]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=names,
            y=p_vals,
            name="Raw p-value",
            marker_color=ACCENT_INDIGO,
        )
    )
    fig.add_trace(
        go.Bar(
            x=names,
            y=q_vals,
            name="BH-FDR adjusted q-value",
            marker_color=ACCENT_TEAL,
        )
    )
    fig.add_hline(
        y=alpha,
        line_dash="dash",
        line_color=ACCENT_RED,
        annotation_text=f"alpha = {alpha:.2f}",
        annotation_position="top right",
    )
    apply_dark_layout(
        fig,
        title="Statistical Significance: Raw P-Values vs BH-FDR Q-Values",
        xaxis_title="Feature",
        yaxis_title="Probability (Log Scale)",
        barmode="group",
        height=400,
    )
    fig.update_yaxes(type="log")
    return fig


def build_drifted_donut_chart(fdr_drifted: int, raw_only: int, stable: int) -> go.Figure:
    """Show share of BH-FDR drifted, raw-only filtered, and stable features."""
    total = fdr_drifted + raw_only + stable
    if total == 0:
        return _empty_figure("Drifted vs Non-Drifted Features", "No evaluated features.")

    fig = go.Figure(
        data=[
            go.Pie(
                labels=["Confirmed Drifted (BH-FDR)", "Filtered Raw-Only", "Non-Drifted"],
                values=[fdr_drifted, raw_only, stable],
                hole=0.58,
                marker={"colors": [ACCENT_RED, ACCENT_AMBER, ACCENT_GREEN]},
                textinfo="label+value",
            )
        ]
    )
    return apply_dark_layout(fig, title="Feature Drift Status Breakdown", height=340)


def build_numerical_feature_distribution_chart(
    feature_name: str,
    ref_values: Sequence[float],
    inc_values: Sequence[float],
    use_boxplot: bool = False,
) -> go.Figure:
    """Compare numerical feature distribution across reference and incoming data."""
    if not ref_values and not inc_values:
        return _empty_figure(f"Feature Distribution: {feature_name}", "No numerical samples available.")

    fig = go.Figure()
    if use_boxplot:
        if ref_values:
            fig.add_trace(go.Box(y=list(ref_values), name="Reference", marker_color=ACCENT_INDIGO))
        if inc_values:
            fig.add_trace(go.Box(y=list(inc_values), name="Incoming", marker_color=ACCENT_CYAN))
        return apply_dark_layout(
            fig,
            title=f"Distribution Boxplot: {feature_name}",
            yaxis_title=feature_name,
        )

    if ref_values:
        fig.add_trace(
            go.Histogram(
                x=list(ref_values),
                name=f"Reference (n={len(ref_values)})",
                histnorm="probability density",
                opacity=0.65,
                marker_color=ACCENT_INDIGO,
            )
        )
    if inc_values:
        fig.add_trace(
            go.Histogram(
                x=list(inc_values),
                name=f"Incoming (n={len(inc_values)})",
                histnorm="probability density",
                opacity=0.65,
                marker_color=ACCENT_CYAN,
            )
        )
    return apply_dark_layout(
        fig,
        title=f"Normalized Distribution Histogram: {feature_name}",
        xaxis_title=feature_name,
        yaxis_title="Density",
        barmode="overlay",
    )


def build_categorical_feature_distribution_chart(
    feature_name: str,
    ref_values: Sequence[str],
    inc_values: Sequence[str],
) -> go.Figure:
    """Compare categorical feature category proportions."""
    if not ref_values and not inc_values:
        return _empty_figure(f"Category Frequencies: {feature_name}", "No categorical samples available.")

    ref_cnt = Counter(ref_values)
    inc_cnt = Counter(inc_values)
    cats = sorted(set(ref_cnt.keys()) | set(inc_cnt.keys()))
    ref_tot = max(1, len(ref_values))
    inc_tot = max(1, len(inc_values))

    fig = go.Figure()
    if ref_values:
        fig.add_trace(
            go.Bar(
                x=cats,
                y=[ref_cnt[c] / ref_tot * 100.0 for c in cats],
                name=f"Reference (n={len(ref_values)})",
                marker_color=ACCENT_INDIGO,
            )
        )
    if inc_values:
        fig.add_trace(
            go.Bar(
                x=cats,
                y=[inc_cnt[c] / inc_tot * 100.0 for c in cats],
                name=f"Incoming (n={len(inc_values)})",
                marker_color=ACCENT_CYAN,
            )
        )
    return apply_dark_layout(
        fig,
        title=f"Category Share Comparison: {feature_name}",
        xaxis_title="Category",
        yaxis_title="Percentage (%)",
        barmode="group",
    )


def build_probability_histogram_chart(ref_probs: Sequence[float], inc_probs: Sequence[float]) -> go.Figure:
    """Plot predicted probability density comparison when predict_proba is supported."""
    if not ref_probs and not inc_probs:
        return _empty_figure("Prediction Probability Distribution", "Probability outputs are unavailable.")

    fig = go.Figure()
    if ref_probs:
        fig.add_trace(
            go.Histogram(
                x=list(ref_probs),
                name=f"Reference Probabilities (n={len(ref_probs)})",
                histnorm="probability density",
                nbinsx=25,
                opacity=0.6,
                marker_color=ACCENT_INDIGO,
            )
        )
    if inc_probs:
        fig.add_trace(
            go.Histogram(
                x=list(inc_probs),
                name=f"Incoming Probabilities (n={len(inc_probs)})",
                histnorm="probability density",
                nbinsx=25,
                opacity=0.6,
                marker_color=ACCENT_CYAN,
            )
        )
    return apply_dark_layout(
        fig,
        title="Predicted Positive-Class Probability Distribution",
        xaxis_title="Predicted Probability",
        yaxis_title="Density",
        barmode="overlay",
    )


def build_missing_values_chart(missing_by_col: dict[str, int]) -> go.Figure:
    """Plot missing value counts by affected feature."""
    if not missing_by_col:
        return _empty_figure("Missing Values by Feature", "Zero missing values detected in this window.")

    ordered = sorted(missing_by_col.items(), key=lambda kv: kv[1], reverse=True)
    fig = go.Figure(
        data=[
            go.Bar(
                x=[k for k, _ in ordered],
                y=[v for _, v in ordered],
                marker_color=ACCENT_AMBER,
                text=[v for _, v in ordered],
                textposition="auto",
            )
        ]
    )
    return apply_dark_layout(fig, title="Missing Value Counts by Feature", xaxis_title="Feature", yaxis_title="Missing Count")


def build_quality_issue_distribution_chart(issue_counts: dict[str, int]) -> go.Figure:
    """Plot DataQualityMonitor issue counts across categories."""
    if not issue_counts or sum(issue_counts.values()) == 0:
        return _empty_figure("Data Quality Issue Distribution", "No data quality violations recorded in this window.")

    items = [(k, v) for k, v in issue_counts.items() if v > 0]
    fig = go.Figure(
        data=[
            go.Bar(
                x=[k for k, _ in items],
                y=[v for _, v in items],
                marker_color=ACCENT_RED,
                text=[v for _, v in items],
                textposition="auto",
            )
        ]
    )
    return apply_dark_layout(fig, title="Data Quality Violation Counts by Check Type", xaxis_title="Check", yaxis_title="Violation Count")


def build_feature_issue_comparison_chart(
    missing_by_col: dict[str, int],
    unexpected_by_col: dict[str, list[Any]],
    range_by_col: dict[str, Any],
) -> go.Figure:
    """Stacked feature-level comparison across missing, unexpected category, and range violations."""
    cols = sorted(set(missing_by_col.keys()) | set(unexpected_by_col.keys()) | set(range_by_col.keys()))
    if not cols:
        return _empty_figure("Feature-Level Quality Issues", "No feature-level quality issues recorded.")

    miss_y = [int(missing_by_col.get(c, 0)) for c in cols]
    unexp_y = [len(unexpected_by_col.get(c, [])) if isinstance(unexpected_by_col.get(c), list) else int(unexpected_by_col.get(c, 0) or 0) for c in cols]
    range_y = [
        int((range_by_col[c].get("below_min_count", 0) + range_by_col[c].get("above_max_count", 0)))
        if isinstance(range_by_col.get(c), dict)
        else int(range_by_col.get(c, 0) or 0)
        for c in cols
    ]

    fig = go.Figure()
    fig.add_trace(go.Bar(x=cols, y=miss_y, name="Missing Values", marker_color=ACCENT_AMBER))
    fig.add_trace(go.Bar(x=cols, y=unexp_y, name="Unexpected Categories (Distinct)", marker_color=ACCENT_PURPLE))
    fig.add_trace(go.Bar(x=cols, y=range_y, name="Range Violations", marker_color=ACCENT_RED))
    return apply_dark_layout(
        fig,
        title="Feature-Level Data Quality Issue Breakdown",
        xaxis_title="Feature",
        yaxis_title="Count",
        barmode="stack",
    )


def build_performance_comparison_chart(
    baseline_metrics: dict[str, Any],
    current_metrics: dict[str, Any],
    evidence_sufficient: bool,
) -> go.Figure:
    """Grouped bar chart comparing baseline vs current matched-label performance metrics."""
    if not baseline_metrics or not evidence_sufficient:
        return _empty_figure(
            "Baseline vs Current Performance",
            "Current labeled evidence is insufficient for reliable metric comparison."
            if baseline_metrics
            else "Baseline and current metrics unavailable.",
        )

    candidates = ("accuracy", "precision", "recall", "f1_score", "roc_auc")
    names = [m for m in candidates if baseline_metrics.get(m) is not None and current_metrics.get(m) is not None]
    if not names:
        return _empty_figure("Baseline vs Current Performance", "No comparable metrics available.")

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=[n.upper() for n in names],
            y=[float(baseline_metrics[n]) for n in names],
            name="Baseline",
            marker_color=ACCENT_INDIGO,
        )
    )
    fig.add_trace(
        go.Bar(
            x=[n.upper() for n in names],
            y=[float(current_metrics[n]) for n in names],
            name="Current (Matched Labels)",
            marker_color=ACCENT_CYAN,
        )
    )
    apply_dark_layout(
        fig,
        title="Baseline vs Current Model Performance",
        xaxis_title="Metric",
        yaxis_title="Score",
        barmode="group",
    )
    fig.update_yaxes(range=[0.0, 1.05])
    return fig


def build_performance_trend_chart(trend_rows: list[dict[str, Any]]) -> go.Figure:
    """Plot performance metrics across recorded evaluation windows with sufficient labels."""
    if not trend_rows:
        return _empty_figure("Recorded Performance Across Evaluation Windows", "No windows met label sufficiency thresholds.")

    df = pd.DataFrame(trend_rows)
    fig = go.Figure()
    for col, color in (
        ("accuracy", ACCENT_CYAN),
        ("precision", ACCENT_INDIGO),
        ("recall", ACCENT_AMBER),
        ("f1_score", ACCENT_TEAL),
        ("roc_auc", ACCENT_GREEN),
    ):
        if col in df.columns and df[col].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=df["window_id"],
                    y=df[col],
                    mode="lines+markers",
                    name=col.upper(),
                    line={"color": color, "width": 2},
                )
            )
    apply_dark_layout(
        fig,
        title="Performance Metrics Across Validated Labeled Windows",
        xaxis_title="Evaluation Window",
        yaxis_title="Score",
    )
    fig.update_yaxes(range=[0.0, 1.05])
    return fig


def build_confusion_matrix_heatmap(
    confusion_matrix: list[list[int]] | None,
    class_labels: list[Any] | None = None,
) -> go.Figure:
    """Render binary or KxK multiclass confusion matrix heatmap."""
    if not confusion_matrix:
        return _empty_figure("Confusion Matrix", "Confusion matrix unavailable without sufficient labeled samples.")

    arr = np.asarray(confusion_matrix, dtype=int)
    n_classes = arr.shape[0]
    labels = [str(lbl) for lbl in class_labels] if class_labels and len(class_labels) == n_classes else [str(i) for i in range(n_classes)]

    fig = go.Figure(
        data=[
            go.Heatmap(
                z=arr,
                x=[f"Pred {l}" for l in labels],
                y=[f"True {l}" for l in labels],
                colorscale="Blues",
                text=arr.astype(str),
                texttemplate="%{text}",
                showscale=True,
            )
        ]
    )
    apply_dark_layout(fig, title=f"Confusion Matrix ({n_classes}x{n_classes})", height=360)
    fig.update_yaxes(autorange="reversed")
    return fig


def build_label_coverage_gauge_chart(coverage_pct: float | None, threshold_pct: float = 20.0) -> go.Figure:
    """Render gauge showing label coverage percentage against minimum threshold."""
    if coverage_pct is None:
        return _empty_figure("Label Coverage", "Label coverage data unavailable.")

    bar_color = ACCENT_GREEN if coverage_pct >= threshold_pct else ACCENT_RED
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=float(coverage_pct),
            number={"suffix": "%"},
            title={"text": "Matched Label Coverage"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": bar_color},
                "bgcolor": "#1E293B",
                "threshold": {
                    "line": {"color": ACCENT_AMBER, "width": 3},
                    "thickness": 0.8,
                    "value": threshold_pct,
                },
            },
        )
    )
    return apply_dark_layout(fig, height=300)


def build_matched_vs_pending_chart(
    matched: int,
    pending: int,
    duplicates: int = 0,
    invalids: int = 0,
    unknowns: int = 0,
) -> go.Figure:
    """Visualize matched, pending, and audited anomaly label counts."""
    cats = ["Matched", "Pending", "Duplicates", "Invalid", "Unknown Event ID"]
    vals = [matched, pending, duplicates, invalids, unknowns]
    colors = [ACCENT_GREEN, ACCENT_AMBER, ACCENT_INDIGO, ACCENT_RED, ACCENT_PURPLE]
    fig = go.Figure(
        data=[
            go.Bar(
                x=cats,
                y=vals,
                marker_color=colors,
                text=vals,
                textposition="auto",
            )
        ]
    )
    return apply_dark_layout(fig, title="Label Ingestion & Matching Breakdown", xaxis_title="Category", yaxis_title="Count", height=320)


def build_label_delay_histogram(delays: Sequence[float]) -> go.Figure:
    """Plot ground-truth label arrival delay distribution in seconds."""
    if not delays:
        return _empty_figure("Label Arrival Delay Distribution", "No matched label delay timestamps available.")

    fig = go.Figure(
        data=[
            go.Histogram(
                x=list(delays),
                nbinsx=25,
                marker_color=ACCENT_CYAN,
            )
        ]
    )
    return apply_dark_layout(
        fig,
        title=f"Label Arrival Delay Distribution (n={len(delays)})",
        xaxis_title="Arrival Delay (seconds)",
        yaxis_title="Label Count",
    )


def build_diagnostic_rank_chart(affected_features: list[dict[str, Any]]) -> go.Figure:
    """Horizontal bar chart visualizing Phase 7 DiagnosticReport rank scores."""
    if not affected_features:
        return _empty_figure("Affected Feature Contribution Ranking", "No BH-FDR confirmed affected features for this alert.")

    ordered = sorted(affected_features, key=lambda f: float(f.get("rank_score") or 0.0))
    names = [f"{f['feature_name']} ({f.get('feature_type', '')})" for f in ordered]
    scores = [float(f.get("rank_score") or 0.0) for f in ordered]
    effs = [float(f.get("effect_size") or 0.0) for f in ordered]
    qvals = [f.get("fdr_q_value") for f in ordered]

    fig = go.Figure(
        data=[
            go.Bar(
                y=names,
                x=scores,
                orientation="h",
                marker_color=ACCENT_CYAN,
                customdata=list(zip(effs, [f"{q:.3g}" if q is not None else "N/A" for q in qvals])),
                hovertemplate="%{y}<br>Rank Score: %{x:.3f}<br>Effect Size: %{customdata[0]:.3f}<br>FDR q-value: %{customdata[1]}<extra></extra>",
            )
        ]
    )
    apply_dark_layout(
        fig,
        title="Diagnostic Feature Contribution Score (Combined Practical + BH-FDR Strength)",
        xaxis_title="Rank Score",
        yaxis_title="Affected Feature",
        height=max(260, 55 * len(ordered) + 100),
    )
    fig.update_xaxes(range=[0.0, 1.05])
    return fig


def build_multi_model_metrics_chart(
    models: list[dict[str, Any]],
    split_key: str = "test_metrics",
) -> go.Figure:
    """Grouped bar chart comparing Accuracy, Precision, Recall, F1, and ROC-AUC across models."""
    if not models:
        return _empty_figure("Multi-Model Classification Comparison", "Run 5-model training first to view metrics.")

    names = [str(m.get("display_name") or m.get("model_name")) for m in models]
    metrics_spec = [
        ("accuracy", "Accuracy", ACCENT_CYAN),
        ("precision", "Precision", ACCENT_INDIGO),
        ("recall", "Recall", ACCENT_AMBER),
        ("f1_score", "F1 Score", ACCENT_GREEN),
        ("roc_auc", "ROC-AUC", "#A855F7"),
    ]
    fig = go.Figure()
    for field_key, label, color in metrics_spec:
        vals = [float((m.get(split_key) or {}).get(field_key) or 0.0) for m in models]
        fig.add_trace(
            go.Bar(
                name=label,
                x=names,
                y=vals,
                marker_color=color,
                text=[f"{v:.3f}" for v in vals],
                textposition="outside",
            )
        )
    split_title = "Held-Out Test Split" if split_key == "test_metrics" else "Validation Split"
    apply_dark_layout(
        fig,
        title=f"Five-Model Performance Benchmark ({split_title})",
        xaxis_title="Model",
        yaxis_title="Score",
        barmode="group",
        height=410,
    )
    fig.update_yaxes(range=[0.0, 1.08])
    return fig


def build_multi_model_efficiency_chart(models: list[dict[str, Any]]) -> go.Figure:
    """Grouped bar comparison of training vs CV tuning time (seconds) per model."""
    if not models:
        return _empty_figure("Training & Tuning Efficiency", "No model efficiency telemetry available.")

    names = [str(m.get("display_name") or m.get("model_name")) for m in models]
    tune_s = [float((m.get("efficiency") or {}).get("tuning_time_seconds") or 0.0) for m in models]
    train_s = [float((m.get("efficiency") or {}).get("training_time_seconds") or 0.0) for m in models]

    fig = go.Figure(
        data=[
            go.Bar(
                name="CV Tuning Time (s)",
                x=names,
                y=tune_s,
                marker_color=ACCENT_INDIGO,
                text=[f"{v:.2f}s" for v in tune_s],
                textposition="auto",
            ),
            go.Bar(
                name="Final Fit Time (s)",
                x=names,
                y=train_s,
                marker_color=ACCENT_CYAN,
                text=[f"{v:.2f}s" for v in train_s],
                textposition="auto",
            ),
        ]
    )
    return apply_dark_layout(
        fig,
        title="Training & Hyperparameter Tuning Time Comparison",
        xaxis_title="Model",
        yaxis_title="Time (seconds)",
        barmode="group",
    )


def build_multi_model_latency_size_chart(models: list[dict[str, Any]]) -> go.Figure:
    """Compare per-record inference latency (ms/1000 rows or total ms) and serialized artifact size."""
    if not models:
        return _empty_figure("Inference Latency & Model Size", "No efficiency telemetry available.")

    names = [str(m.get("display_name") or m.get("model_name")) for m in models]
    latency_ms = [float((m.get("efficiency") or {}).get("inference_latency_ms_total") or 0.0) for m in models]
    size_mb = [float((m.get("efficiency") or {}).get("model_size_mb") or 0.0) for m in models]

    fig = go.Figure(
        data=[
            go.Bar(
                name="Batch Inference Latency (ms, n=1409)",
                x=names,
                y=latency_ms,
                marker_color=ACCENT_AMBER,
                text=[f"{v:.1f} ms" for v in latency_ms],
                textposition="auto",
            ),
            go.Bar(
                name="Artifact Size (MB)",
                x=names,
                y=size_mb,
                marker_color=ACCENT_GREEN,
                text=[f"{v:.3f} MB" for v in size_mb],
                textposition="auto",
            ),
        ]
    )
    return apply_dark_layout(
        fig,
        title="Batch Inference Latency (ms) & Serialized Artifact Size (MB)",
        xaxis_title="Model",
        yaxis_title="Value (ms / MB)",
        barmode="group",
    )


def build_multi_model_monitoring_trend_chart(
    trend_rows: list[dict[str, Any]],
    metric_key: str = "f1_score",
) -> go.Figure:
    """Overlay line chart comparing live monitoring window trajectories across all 5 models."""
    valid_rows = [r for r in trend_rows if r.get(metric_key) is not None]
    if not valid_rows:
        return _empty_figure(
            f"Multi-Model Live Monitoring Trajectory ({metric_key})",
            "Insufficient matched-label windows across models yet.",
        )

    palette = [ACCENT_CYAN, ACCENT_GREEN, ACCENT_AMBER, "#A855F7", ACCENT_RED]
    by_model: dict[str, list[dict[str, Any]]] = {}
    for r in valid_rows:
        by_model.setdefault(str(r.get("display_name") or r.get("model_name")), []).append(r)

    fig = go.Figure()
    for idx, (disp_name, rows) in enumerate(by_model.items()):
        rows_sorted = sorted(rows, key=lambda x: int(x.get("window_index", 0)))
        fig.add_trace(
            go.Scatter(
                x=[f"W{r['window_index']}" for r in rows_sorted],
                y=[float(r[metric_key]) for r in rows_sorted],
                mode="lines+markers",
                name=disp_name,
                line={"width": 2.5, "color": palette[idx % len(palette)]},
            )
        )
    metric_labels = {
        "f1_score": "Live F1 Score",
        "accuracy": "Live Accuracy",
        "prediction_drift_score": "Prediction Drift Score",
        "data_drift_ratio": "Drifted Feature Ratio",
    }
    return apply_dark_layout(
        fig,
        title=f"Cross-Model Live Trajectory: {metric_labels.get(metric_key, metric_key)}",
        xaxis_title="Monitoring Window",
        yaxis_title=metric_labels.get(metric_key, metric_key),
    )


def build_cross_model_before_after_f1_chart(models: list[dict[str, Any]]) -> go.Figure:
    """Compare Baseline, Pre-Drift, and Post-Drift F1 scores cleanly across all models."""
    if not models:
        return _empty_figure(
            "Before vs After Drift F1-Score Across Models",
            "Run the controlled cross-model drift experiment to inspect results.",
        )

    names = [str(m.get("display_name") or m.get("model_name")) for m in models]
    baseline_vals = [float((m.get("baseline_metrics") or {}).get("f1_score") or 0.0) for m in models]
    pre_vals = [
        float(((m.get("pre_drift") or {}).get("metrics") or {}).get("f1_score"))
        if ((m.get("pre_drift") or {}).get("evidence_sufficient") and ((m.get("pre_drift") or {}).get("metrics") or {}).get("f1_score") is not None)
        else None
        for m in models
    ]
    post_vals = [
        float(((m.get("post_drift") or {}).get("metrics") or {}).get("f1_score"))
        if ((m.get("post_drift") or {}).get("evidence_sufficient") and ((m.get("post_drift") or {}).get("metrics") or {}).get("f1_score") is not None)
        else None
        for m in models
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Baseline F1",
            x=names,
            y=baseline_vals,
            marker_color=ACCENT_INDIGO,
            text=[f"{v:.2f}" for v in baseline_vals],
            textposition="outside",
        )
    )
    if any(v is not None for v in pre_vals):
        fig.add_trace(
            go.Bar(
                name="Pre-Drift F1",
                x=names,
                y=[v if v is not None else 0.0 for v in pre_vals],
                marker_color=ACCENT_CYAN,
                text=[f"{v:.2f}" if v is not None else "INSUFFICIENT_EVIDENCE" for v in pre_vals],
                textposition="outside",
            )
        )
    if any(v is not None for v in post_vals):
        fig.add_trace(
            go.Bar(
                name="Post-Drift F1",
                x=names,
                y=[v if v is not None else 0.0 for v in post_vals],
                marker_color=ACCENT_AMBER,
                text=[f"{v:.2f}" if v is not None else "INSUFFICIENT_EVIDENCE" for v in post_vals],
                textposition="outside",
            )
        )
    else:
        fig.add_annotation(
            text="INSUFFICIENT_EVIDENCE (post-drift ground-truth labels unavailable or below coverage threshold)",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.92,
            showarrow=False,
            font={"color": ACCENT_AMBER, "size": 12},
        )

    apply_dark_layout(
        fig,
        title="Before vs After Drift F1",
        xaxis_title="Model",
        yaxis_title="F1 Score",
        barmode="group",
        height=410,
        margin={"l": 48, "r": 24, "t": 84, "b": 48},
    )
    fig.update_yaxes(range=[0.0, 1.12])
    return fig


def build_cross_model_degradation_latency_chart(models: list[dict[str, Any]]) -> go.Figure:
    """Compare F1 Degradation (%) vs Mean Inference Latency across models."""
    if not models:
        return _empty_figure(
            "Cross-Model F1 Degradation (%) & Inference Latency",
            "No controlled drift comparison records available.",
        )

    evaluated = [m for m in models if (m.get("degradation") or {}).get("performance_degradation_pct") is not None]
    if not evaluated:
        return _empty_figure(
            "Cross-Model F1 Degradation (%) — INSUFFICIENT_EVIDENCE",
            "INSUFFICIENT_EVIDENCE: ground-truth labels below threshold; degradation cannot be computed.",
        )

    names = [str(m.get("display_name") or m.get("model_name")) for m in models]
    deg_pcts = [float((m.get("degradation") or {}).get("performance_degradation_pct") or 0.0) for m in models]
    colors = [
        ACCENT_RED if (m.get("degradation") or {}).get("model_specific_degradation_detected") else ACCENT_GREEN
        for m in models
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                name="F1 Degradation (%)",
                x=names,
                y=deg_pcts,
                marker_color=colors,
                text=[f"{v:+.1f}%" for v in deg_pcts],
                textposition="outside",
            )
        ]
    )
    fig.add_hline(y=0.0, line_color=BORDER_SUBTLE, line_width=1)
    apply_dark_layout(
        fig,
        title="Relative F1 Degradation (%)",
        xaxis_title="Model",
        yaxis_title="Degradation (%)",
        height=410,
        margin={"l": 48, "r": 24, "t": 84, "b": 48},
    )
    y_min = min(-15.0, min(deg_pcts) * 1.35)
    y_max = max(15.0, max(deg_pcts) * 1.22)
    fig.update_yaxes(range=[y_min, y_max])
    return fig


def build_cross_model_drift_window_f1_chart(
    window_rows: list[dict[str, Any]],
    drift_start_window: int | None = None,
) -> go.Figure:
    """Plot window-by-window labelled F1 progression across all 5 models under shared drift."""
    valid = [r for r in window_rows if r.get("f1_score") is not None]
    if not valid:
        return _empty_figure(
            "Per-Window F1 Progression — INSUFFICIENT_EVIDENCE",
            "INSUFFICIENT_EVIDENCE: window F1 awaits matched labels meeting coverage thresholds.",
        )

    palette = [ACCENT_CYAN, ACCENT_GREEN, ACCENT_AMBER, ACCENT_PURPLE, ACCENT_RED]
    by_model: dict[str, list[dict[str, Any]]] = {}
    for r in valid:
        by_model.setdefault(str(r.get("display_name") or r.get("model_name")), []).append(r)

    fig = go.Figure()
    for idx, (disp_name, rows) in enumerate(by_model.items()):
        rows_sorted = sorted(rows, key=lambda x: int(x.get("window_index", 0)))
        fig.add_trace(
            go.Scatter(
                x=[int(r["window_index"]) for r in rows_sorted],
                y=[float(r["f1_score"]) for r in rows_sorted],
                mode="lines+markers",
                name=disp_name,
                line={"width": 2.4, "color": palette[idx % len(palette)]},
            )
        )
    if drift_start_window is not None and drift_start_window >= 1:
        fig.add_vline(
            x=drift_start_window,
            line_dash="dash",
            line_color=ACCENT_AMBER,
            annotation_text=f"Drift Start (W{drift_start_window})",
            annotation_position="top right",
        )
    apply_dark_layout(
        fig,
        title="Window-by-Window Labelled F1 Progression (Shared Input Drift)",
        xaxis_title="Window",
        yaxis_title="Labelled F1 Score",
        height=390,
    )
    fig.update_yaxes(range=[0.0, 1.05])
    fig.update_xaxes(dtick=1)
    return fig


def build_multi_signal_heatmap_chart(models: list[dict[str, Any]]) -> go.Figure:
    """Visual matrix showing all monitoring signals + combined alert status across the 5 models."""
    if not models:
        return _empty_figure(
            "Multi-Signal Alert Decision Matrix",
            "Run the cross-model drift comparison to see signal states.",
        )

    signal_cols = [
        "1. Data Drift",
        "2. Prediction Shift",
        "3. Data Quality",
        "4. Label Evidence",
        "5. Performance Drop",
        "Final Alert",
    ]
    model_names: list[str] = []
    z_grid: list[list[float]] = []
    text_grid: list[list[str]] = []

    # Value encoding: 0.0=OK/Normal, 0.35=Pending/Insufficient, 0.70=Triggered/Warning, 1.0=Degraded/Critical
    for m in models:
        post = m.get("post_drift") or {}
        deg = m.get("degradation") or {}
        disp = str(m.get("display_name") or m.get("model_name"))
        model_names.append(disp)

        dd_hit = bool(post.get("data_drift_detected"))
        pd_hit = bool(post.get("prediction_drift_detected"))
        dq_hit = bool(post.get("data_quality_issues_detected"))
        lbl_ok = bool(post.get("evidence_sufficient"))
        perf_drop = bool(deg.get("model_specific_degradation_detected"))
        alert_st = str(post.get("alert_status", "INSUFFICIENT_EVIDENCE")).upper()

        row_z = [
            0.70 if dd_hit else 0.0,
            0.70 if pd_hit else 0.0,
            1.0 if dq_hit else 0.0,
            0.0 if lbl_ok else 0.35,
            (1.0 if perf_drop else 0.0) if lbl_ok else 0.35,
            1.0 if alert_st == "CRITICAL" else (0.70 if alert_st in {"WARNING", "WATCH"} else (0.35 if alert_st == "INSUFFICIENT_EVIDENCE" else 0.0)),
        ]
        cov_pct = float(post.get("label_coverage_pct") or 0.0)
        row_txt = [
            f"DRIFT (PSI {post['max_psi']:.1f})" if dd_hit and post.get("max_psi") is not None else ("DRIFT" if dd_hit else "OK"),
            f"SHIFT ({post['max_prediction_drift_score']:.2f})" if pd_hit and post.get("max_prediction_drift_score") is not None else ("SHIFT" if pd_hit else "OK"),
            "ISSUE" if dq_hit else "CLEAN",
            f"READY ({cov_pct:.0f}%)" if lbl_ok else f"PENDING ({cov_pct:.0f}%)",
            ("DROPPED" if perf_drop else "STABLE") if lbl_ok else "PENDING",
            alert_st,
        ]
        z_grid.append(row_z)
        text_grid.append(row_txt)

    colorscale = [
        [0.0, "#16A34A"],   # Green OK/Normal
        [0.35, "#475569"],  # Slate Pending
        [0.70, "#D97706"],  # Amber Warning/Shift
        [1.0, "#DC2626"],   # Red Critical/Drop
    ]
    fig = go.Figure(
        data=[
            go.Heatmap(
                z=z_grid,
                x=signal_cols,
                y=model_names,
                text=text_grid,
                texttemplate="%{text}",
                textfont={"size": 11, "color": "#F8FAFC"},
                colorscale=colorscale,
                zmin=0.0,
                zmax=1.0,
                showscale=False,
                xgap=4,
                ygap=4,
            )
        ]
    )
    apply_dark_layout(
        fig,
        title="How All Monitoring Signals Combine Into Each Model's Alert",
        height=310,
        margin={"l": 135, "r": 24, "t": 64, "b": 36},
    )
    fig.update_yaxes(autorange="reversed")
    return fig
