"""Multi-Model Comparison Page — Drift Impact, Baseline Benchmarks, and Live Telemetry."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from ..components.charts import (
    build_cross_model_before_after_f1_chart,
    build_cross_model_degradation_latency_chart,
    build_cross_model_drift_window_f1_chart,
    build_multi_model_efficiency_chart,
    build_multi_model_latency_size_chart,
    build_multi_model_metrics_chart,
    build_multi_model_monitoring_trend_chart,
    build_multi_signal_heatmap_chart,
)
from ..components.widgets import (
    render_kpi_row,
    render_page_header,
    render_provenance_footer,
    render_unavailable_notice,
)
from ..config import ACCENT_AMBER, ACCENT_CYAN, ACCENT_GREEN, ACCENT_INDIGO, ACCENT_RED
from ..data_loader import DriftGuardDashboardDataLoader


def _format_score(value: object, digits: int = 4) -> str:
    if value is None:
        return "INSUFFICIENT"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def render(loader: DriftGuardDashboardDataLoader) -> None:
    """Render the 5-Model DriftGuard Comparison & Controlled Drift Impact page."""
    bundle = loader.load_multi_model_comparison()
    models = bundle.get("models") or []
    best_name = bundle.get("best_validation_model_name")
    best_entry = next((m for m in models if m.get("model_name") == best_name), models[0] if models else None)
    best_disp = str(best_entry.get("display_name")) if best_entry else "N/A"
    monitored_cnt = sum(1 for m in models if (m.get("monitoring") or {}).get("active"))

    render_page_header(
        title="Cross-Model Drift Impact & Benchmark Comparison",
        subtitle=(
            "Compare Logistic Regression, Decision Tree, Random Forest, XGBoost, and LightGBM on identical "
            "splits, identical shared drift, and isolated live monitoring signals."
        ),
        status="NORMAL" if models else "UNAVAILABLE",
    )

    if not models:
        render_unavailable_notice(
            "Multi-model registry missing",
            "Run `.\\.venv\\Scripts\\python.exe main.py --train-all-models` first.",
        )
        render_provenance_footer(bundle.get("provenance") or {})
        return

    tab_impact, tab_bench, tab_live = st.tabs(
        [
            "🔥 Cross-Model Drift Impact",
            "📊 Baseline Benchmarks & Speed",
            "🔄 Isolated Live Monitoring",
        ]
    )

    # ------------------------------------------------------------------ TAB 1
    with tab_impact:
        cmd_bundle = loader.load_cross_model_drift_comparison()
        cmd_models = cmd_bundle.get("models") or []

        with st.expander("⚙️ Configure / Re-Run Controlled Drift Experiment", expanded=False):
            with st.form("dg_cmdrift_form"):
                rc1, rc2, rc3, rc4 = st.columns(4)
                drifted_feature = rc1.selectbox(
                    "Drifted Feature",
                    options=["MonthlyCharges", "tenure", "TotalCharges", "Contract", "InternetService", "PaymentMethod"],
                    index=0,
                )
                drift_type = rc2.selectbox("Drift Type", options=["sudden", "gradual", "none"], index=0)
                drift_magnitude = rc3.slider("Drift Intensity (Multiplier)", min_value=1.0, max_value=3.0, value=2.0, step=0.1)
                drift_start_win = rc4.number_input("Drift Start Window", min_value=1, max_value=7, value=3, step=1)

                rc5, rc6, rc7 = st.columns(3)
                chunk_size = rc5.selectbox("Window Size", options=[100, 150, 200, 250], index=2)
                label_avail_pct = rc6.slider("Ground-Truth Label Availability (%)", min_value=0, max_value=100, value=85, step=5)
                label_delay_wins = rc7.number_input("Label Delay (Windows)", min_value=0, max_value=6, value=1, step=1)

                if st.form_submit_button("Run Controlled Drift Experiment", type="primary", use_container_width=True):
                    from src.evaluation import CrossModelDriftExperiment, CrossModelDriftExperimentConfig

                    with st.spinner("Running controlled drift experiment identically across all 5 models..."):
                        exp_cfg = CrossModelDriftExperimentConfig(
                            chunk_size=int(chunk_size),
                            drift_type=str(drift_type),
                            drift_start_window=int(drift_start_win),
                            drifted_feature=str(drifted_feature),
                            drift_magnitude=float(drift_magnitude),
                            label_availability_rate=float(label_avail_pct) / 100.0,
                            label_delay_windows=int(label_delay_wins),
                        )
                        CrossModelDriftExperiment(config=loader.config, experiment_config=exp_cfg).run(save_report=True)
                    st.cache_resource.clear()
                    st.cache_data.clear()
                    st.rerun()

        if not cmd_models:
            render_unavailable_notice(
                "No controlled cross-model drift experiment saved yet.",
                "Expand **Configure / Re-Run Controlled Drift Experiment** above or run "
                "`.\\.venv\\Scripts\\python.exe main.py --run-cross-model-drift`.",
            )
        else:
            exp_cfg_d = cmd_bundle.get("experiment_config") or {}
            imp = cmd_bundle.get("summary") or {}
            imp_status = str(imp.get("impact_status", "INSUFFICIENT_EVIDENCE")).upper()

            st.info(
                f"**Shared Drift Scenario (`run_id={cmd_bundle.get('run_id', 'n/a')}`):** "
                f"Feature = **{exp_cfg_d.get('drifted_feature', 'MonthlyCharges')}** | "
                f"Type = **{str(exp_cfg_d.get('drift_type', 'sudden')).upper()}** "
                f"(`{float(exp_cfg_d.get('drift_magnitude', 1.0)):.2f}x` starting Window **{exp_cfg_d.get('drift_start_window', 3)} / {cmd_bundle.get('total_windows', 7)}**) | "
                f"Stream = **{cmd_bundle.get('total_stream_records', 0):,}** identical records | "
                f"Label Availability = **{float(exp_cfg_d.get('label_availability_rate', 0.0)) * 100:.0f}%** "
                f"(Delay **{exp_cfg_d.get('label_delay_windows', 0)}** window(s))"
            )

            shared_dd_list = imp.get("shared_data_drift_models") or []
            degraded_list = imp.get("model_specific_degradation_models") or []
            resilient_list = imp.get("drift_resilient_models") or []
            most_m = imp.get("most_affected_model")
            least_m = imp.get("least_affected_model")

            render_kpi_row(
                [
                    {
                        "label": "Most Affected Model",
                        "value": str(most_m["display_name"]) if most_m else "INSUFFICIENT_EVIDENCE",
                        "delta": (
                            f"ΔF1 {most_m['f1_change']:+.4f} (Deg {most_m['performance_degradation_pct']:+.1f}%)"
                            if most_m and most_m.get("f1_change") is not None
                            else "Awaiting labelled evidence"
                        ),
                        "accent": ACCENT_RED if most_m else ACCENT_AMBER,
                    },
                    {
                        "label": "Least Affected Model",
                        "value": str(least_m["display_name"]) if least_m else "INSUFFICIENT_EVIDENCE",
                        "delta": (
                            f"ΔF1 {least_m['f1_change']:+.4f} (Deg {least_m['performance_degradation_pct']:+.1f}%)"
                            if least_m and least_m.get("f1_change") is not None
                            else "Awaiting labelled evidence"
                        ),
                        "accent": ACCENT_GREEN if least_m else ACCENT_AMBER,
                    },
                    {
                        "label": "Shared Input Drift Exposure",
                        "value": f"{len(shared_dd_list)} / {len(cmd_models)} Models",
                        "delta": "All models received identical shifted data",
                        "accent": ACCENT_CYAN,
                    },
                    {
                        "label": "Model-Specific Degradation",
                        "value": (
                            f"{len(degraded_list)} / {len(cmd_models)} Degraded"
                            if imp_status == "EVALUATED"
                            else "INSUFFICIENT_EVIDENCE"
                        ),
                        "delta": (
                            f"{len(resilient_list)} remained drift-resilient"
                            if imp_status == "EVALUATED"
                            else "Never inferred from confidence scores"
                        ),
                        "accent": ACCENT_INDIGO,
                    },
                ]
            )

            if imp_status != "EVALUATED":
                st.warning(imp.get("pending_reason") or "Post-drift labels unavailable; showing INSUFFICIENT_EVIDENCE.")

            flt1, flt2 = st.columns([1.4, 2])
            filter_mode = flt1.radio(
                "Filter Models",
                options=["All Models", "Degraded Only", "Resilient Only"],
                horizontal=True,
                key="dg_cmd_model_filter",
            )
            min_psi_filter = flt2.slider(
                "Minimum Post-Drift PSI Filter",
                min_value=0.0,
                max_value=5.5,
                value=0.0,
                step=0.1,
                key="dg_cmd_psi_filter",
            )

            filtered_cmd = []
            for m in cmd_models:
                is_deg = bool((m.get("degradation") or {}).get("model_specific_degradation_detected"))
                m_psi = float((m.get("post_drift") or {}).get("max_psi") or 0.0)
                if filter_mode == "Degraded Only" and not is_deg:
                    continue
                if filter_mode == "Resilient Only" and is_deg:
                    continue
                if m_psi < min_psi_filter:
                    continue
                filtered_cmd.append(m)

            st.plotly_chart(build_multi_signal_heatmap_chart(filtered_cmd), use_container_width=True)

            cmp_rows = []
            for m in filtered_cmd:
                pre = m.get("pre_drift") or {}
                post = m.get("post_drift") or {}
                deg = m.get("degradation") or {}
                eff = m.get("efficiency") or {}
                post_m = post.get("metrics") or {}
                pre_m = pre.get("metrics") or {}
                post_ok = bool(post.get("evidence_sufficient"))
                pre_ok = bool(pre.get("evidence_sufficient"))

                cmp_rows.append(
                    {
                        "Model": m.get("display_name"),
                        "Post Max PSI": f"{post['max_psi']:.3f}" if post.get("max_psi") is not None else "N/A",
                        "Post Min KS p": f"{post['min_ks_p_value']:.4f}" if post.get("min_ks_p_value") is not None else "N/A",
                        "Shared Drift": "DETECTED" if post.get("data_drift_detected") else "Stable",
                        "Pred +Rate (Pre→Post)": (
                            f"{(pre.get('prediction_positive_rate') or 0.0) * 100:.1f}% → {(post.get('prediction_positive_rate') or 0.0) * 100:.1f}%"
                        ),
                        "Pred Drift Score": f"{post['max_prediction_drift_score']:.3f}" if post.get("max_prediction_drift_score") is not None else "N/A",
                        "Data Quality": "ISSUE" if post.get("data_quality_issues_detected") else "Clean",
                        "Baseline F1": f"{deg['baseline_f1']:.4f}" if deg.get("baseline_f1") is not None else "INSUFFICIENT_EVIDENCE",
                        "Pre-Drift F1": f"{pre_m['f1_score']:.4f}" if pre_ok else "INSUFFICIENT_EVIDENCE",
                        "Post Acc": f"{post_m['accuracy']:.4f}" if post_ok else "INSUFFICIENT_EVIDENCE",
                        "Post F1": f"{post_m['f1_score']:.4f}" if post_ok else "INSUFFICIENT_EVIDENCE",
                        "Post AUC": f"{post_m['roc_auc']:.4f}" if (post_ok and post_m.get("roc_auc") is not None) else "INSUFFICIENT_EVIDENCE",
                        "F1 Change": f"{deg['f1_change']:+.4f}" if deg.get("f1_change") is not None else "INSUFFICIENT_EVIDENCE",
                        "Degradation (%)": f"{deg['performance_degradation_pct']:+.2f}%" if deg.get("performance_degradation_pct") is not None else "INSUFFICIENT_EVIDENCE",
                        "Outcome": str(deg.get("outcome") or "INSUFFICIENT_EVIDENCE"),
                        "Matched Labels": (
                            f"{post.get('matched_labels', 0)} / {post.get('total_predictions', 0)} "
                            f"({float(post.get('label_coverage_pct') or 0.0):.1f}%)"
                        ),
                        "Alert (Pre→Post)": f"{pre.get('alert_status', 'N/A')} → {post.get('alert_status', 'N/A')}",
                        "Latency (ms/rec)": f"{eff.get('mean_latency_ms_per_record', 0.0):.4f}",
                    }
                )
            st.dataframe(pd.DataFrame(cmp_rows), use_container_width=True, hide_index=True)

            d1, d2 = st.columns(2)
            with d1:
                st.plotly_chart(build_cross_model_before_after_f1_chart(filtered_cmd), use_container_width=True)
            with d2:
                st.plotly_chart(build_cross_model_degradation_latency_chart(filtered_cmd), use_container_width=True)

            cmd_trends = cmd_bundle.get("window_trends") or []
            filtered_names = {m["model_name"] for m in filtered_cmd}
            filtered_trends = [r for r in cmd_trends if r.get("model_name") in filtered_names]
            if filtered_trends:
                st.plotly_chart(
                    build_cross_model_drift_window_f1_chart(
                        filtered_trends,
                        drift_start_window=exp_cfg_d.get("drift_start_window"),
                    ),
                    use_container_width=True,
                )

    # ------------------------------------------------------------------ TAB 2
    with tab_bench:
        split_meta = bundle.get("split_metadata") or {}
        counts = split_meta.get("counts") or {}
        if counts:
            st.info(
                f"**Fair Stratified Split (`random_state={split_meta.get('random_state', 42)}`):** "
                f"Train = **{counts.get('train', 'N/A'):,}** (5-fold CV tuning only on train) | "
                f"Validation = **{counts.get('val', 'N/A'):,}** (selection) | "
                f"Held-out Test = **{counts.get('test', 'N/A'):,}** (untouched final evaluation)."
            )

        fastest_fit = min(
            models,
            key=lambda m: float((m.get("efficiency") or {}).get("training_time_seconds") or 1e9),
        )
        smallest_art = min(
            models,
            key=lambda m: float((m.get("efficiency") or {}).get("model_size_mb") or 1e9),
        )
        render_kpi_row(
            [
                {"label": "Models Registered", "value": f"{len(models)} / 5", "delta": f"{monitored_cnt} actively monitored", "accent": ACCENT_CYAN},
                {
                    "label": "Best Validation ROC-AUC",
                    "value": best_disp,
                    "delta": f"Val AUC {(best_entry.get('validation_metrics') or {}).get('roc_auc', 0.0):.4f}" if best_entry else "",
                    "accent": ACCENT_GREEN,
                },
                {
                    "label": "Fastest Fit Time",
                    "value": str(fastest_fit.get("display_name")),
                    "delta": f"{(fastest_fit.get('efficiency') or {}).get('training_time_seconds', 0.0):.3f}s",
                    "accent": ACCENT_INDIGO,
                },
                {
                    "label": "Smallest Artifact",
                    "value": str(smallest_art.get("display_name")),
                    "delta": f"{(smallest_art.get('efficiency') or {}).get('model_size_mb', 0.0):.4f} MB",
                    "accent": ACCENT_AMBER,
                },
            ]
        )

        split_choice = st.radio(
            "Evaluation Split",
            options=["Held-Out Test Split", "Validation Split"],
            horizontal=True,
            key="dg_cmp_split_choice",
        )
        split_key = "test_metrics" if split_choice == "Held-Out Test Split" else "validation_metrics"
        st.plotly_chart(build_multi_model_metrics_chart(models, split_key=split_key), use_container_width=True)

        eval_rows = []
        for m in models:
            val_m = m.get("validation_metrics") or {}
            tst_m = m.get("test_metrics") or {}
            eval_rows.append(
                {
                    "Model": m.get("display_name"),
                    "Version": m.get("version"),
                    "Adapter": m.get("adapter_type"),
                    "Selected": "BEST VAL" if m.get("is_best_validation_model") else "",
                    "Train CV AUC": _format_score(m.get("best_cv_score")),
                    "Val Accuracy": _format_score(val_m.get("accuracy")),
                    "Val F1": _format_score(val_m.get("f1_score")),
                    "Val ROC-AUC": _format_score(val_m.get("roc_auc")),
                    "Test Accuracy": _format_score(tst_m.get("accuracy")),
                    "Test Precision": _format_score(tst_m.get("precision")),
                    "Test Recall": _format_score(tst_m.get("recall")),
                    "Test F1": _format_score(tst_m.get("f1_score")),
                    "Test ROC-AUC": _format_score(tst_m.get("roc_auc")),
                }
            )
        st.dataframe(pd.DataFrame(eval_rows), use_container_width=True, hide_index=True)

        c_left, c_right = st.columns(2)
        with c_left:
            st.plotly_chart(build_multi_model_efficiency_chart(models), use_container_width=True)
        with c_right:
            st.plotly_chart(build_multi_model_latency_size_chart(models), use_container_width=True)

        with st.expander("Efficiency Footprints & Tuned Hyperparameters", expanded=False):
            eff_rows = []
            for m in models:
                eff = m.get("efficiency") or {}
                eff_rows.append(
                    {
                        "Model": m.get("display_name"),
                        "Tuning Time (s)": eff.get("tuning_time_seconds"),
                        "Fit Time (s)": eff.get("training_time_seconds"),
                        "Batch Inference (ms)": eff.get("inference_latency_ms_total"),
                        "Per-Record Latency (ms)": eff.get("inference_latency_ms_per_record"),
                        "Artifact Size (MB)": eff.get("model_size_mb"),
                        "Peak Train Mem (MB)": eff.get("peak_training_memory_mb"),
                        "Peak Inference Mem (MB)": eff.get("peak_inference_memory_mb"),
                        "Preprocessing": m.get("preprocessing_strategy"),
                        "Best Hyperparameters": json.dumps(m.get("best_hyperparameters") or {}),
                    }
                )
            st.dataframe(pd.DataFrame(eff_rows), use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------ TAB 3
    with tab_live:
        if monitored_cnt == 0:
            render_unavailable_notice(
                "No isolated multi-model monitoring runs persisted",
                "Run `.\\.venv\\Scripts\\python.exe main.py --run-multi-model-monitor --multi-mode finite` first.",
            )
        else:
            mon_rows = []
            for m in models:
                mon = m.get("monitoring") or {}
                cov = mon.get("label_coverage_pct")
                mon_rows.append(
                    {
                        "Model": m.get("display_name"),
                        "Windows": mon.get("windows_evaluated", 0),
                        "Predictions": mon.get("total_predictions_persisted", 0),
                        "Labels Matched": mon.get("labels_matched", 0),
                        "Pending": mon.get("pending_labels", 0),
                        "Coverage (%)": f"{cov:.1f}%" if cov is not None else "N/A",
                        "Live Accuracy": _format_score(mon.get("live_accuracy")) if mon.get("evidence_sufficient") else "INSUFFICIENT",
                        "Live F1": _format_score(mon.get("live_f1_score")) if mon.get("evidence_sufficient") else "INSUFFICIENT",
                        "Data Drift": "DETECTED" if mon.get("data_drift_detected") else "Stable",
                        "Pred Drift": "DETECTED" if mon.get("prediction_drift_detected") else "Stable",
                        "Data Quality": "ISSUE" if mon.get("data_quality_detected") else "Clean",
                        "Alert Status": mon.get("latest_alert_status", "UNAVAILABLE"),
                        "Non-Normal Alerts": mon.get("non_normal_alerts", 0),
                    }
                )
            st.dataframe(pd.DataFrame(mon_rows), use_container_width=True, hide_index=True)

            trend_rows = bundle.get("monitoring_trends") or []
            if trend_rows:
                metric_opts = {
                    "f1_score": "Live F1 Score",
                    "accuracy": "Live Accuracy",
                    "prediction_drift_score": "Prediction Drift Score",
                    "data_drift_ratio": "Drifted Feature Ratio",
                }
                t1, t2 = st.columns(2)
                with t1:
                    m_left = st.selectbox(
                        "Left Trajectory Metric",
                        options=list(metric_opts.keys()),
                        index=0,
                        format_func=lambda k: metric_opts[k],
                        key="dg_cmp_trend_left",
                    )
                    st.plotly_chart(build_multi_model_monitoring_trend_chart(trend_rows, metric_key=m_left), use_container_width=True)
                with t2:
                    m_right = st.selectbox(
                        "Right Trajectory Metric",
                        options=list(metric_opts.keys()),
                        index=2,
                        format_func=lambda k: metric_opts[k],
                        key="dg_cmp_trend_right",
                    )
                    st.plotly_chart(build_multi_model_monitoring_trend_chart(trend_rows, metric_key=m_right), use_container_width=True)

        st.divider()
        st.markdown("#### Inspect Individual Model Signals")
        cols = st.columns(len(models))
        for idx, m in enumerate(models):
            m_key = str(m["model_name"])
            disp = str(m.get("display_name") or m_key)
            with cols[idx]:
                if st.button(f"Inspect {disp}", key=f"dg_inspect_{m_key}", use_container_width=True):
                    st.session_state["_dg_pending_scope"] = m_key
                    st.session_state["_dg_pending_nav"] = "Monitoring Signals"
                    st.rerun()

    render_provenance_footer(bundle.get("provenance") or {})
