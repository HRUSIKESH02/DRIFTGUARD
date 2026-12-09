"""Evidence-based root-cause validation and diagnostic intelligence for DriftGuard."""

from __future__ import annotations

from math import log10
from typing import Any, Optional

from .alert_schema import (
    AffectedFeatureDiagnostic,
    AggregatedSignalsBundle,
    AlertSeverity,
    AlertStatus,
    DiagnosticReport,
    EvidenceQualityLevel,
    NormalizedSignal,
    RecommendationItem,
    RootCauseDiagnostic,
    SignalContribution,
    SignalReliabilityStatus,
)

_PRIORITY_BASE: dict[str, float] = {
    "model_performance": 4.0,
    "data_quality": 3.5,
    "prediction_drift": 2.5,
    "data_drift": 2.0,
    "label_availability": 1.0,
}


class RootCauseAnalyzer:
    """Builds transparent, non-causal diagnostics grounded strictly in detector evidence.

    Separates observed statistical evidence, possible contributing explanations, and
    confirmed facts while ranking signals and features by combined statistical and
    practical effect strength.
    """

    def analyze(
        self,
        bundle: AggregatedSignalsBundle,
        status: AlertStatus,
    ) -> RootCauseDiagnostic:
        """Synthesize backward-compatible RootCauseDiagnostic for Phase 6 callers."""
        report = self.diagnose(
            bundle=bundle,
            status=status,
            severity=AlertSeverity.NONE,
            alert_id="preview",
        )
        return report.root_cause

    def diagnose(
        self,
        bundle: AggregatedSignalsBundle,
        status: AlertStatus,
        severity: AlertSeverity,
        alert_id: str,
        triggering_signals: Optional[list[str]] = None,
        supporting_evidence: Optional[dict[str, Any]] = None,
        recommendations: Optional[list[RecommendationItem]] = None,
        requires_retraining_review: bool = False,
    ) -> DiagnosticReport:
        """Produce a complete structured DiagnosticReport for alerts, dashboards, and APIs."""
        observed: list[str] = []
        possible: list[str] = []
        confirmed: list[str] = []
        limitations: list[str] = []

        dd = bundle.get("data_drift")
        pd_sig = bundle.get("prediction_drift")
        dq = bundle.get("data_quality")
        la = bundle.get("label_availability")
        perf = bundle.get("model_performance")

        # 1. Rank affected features from BH-FDR confirmed checks (statistical + practical score)
        affected_features = self._rank_affected_features(dd)
        quality_columns = self._extract_quality_columns(dq)
        perf_summary = self._extract_performance_summary(perf, bundle)

        # 2. Data quality diagnostics (distinguish input corruption from model failure)
        if dq is not None and dq.present:
            if dq.adjusted_detected:
                for chk in dq.supporting_checks:
                    observed.append(f"Data quality ({chk['check']}): {chk['explanation']}")
                affected_cols_list = sorted(quality_columns.get("affected_columns", []))
                col_note = f" on column(s): {', '.join(affected_cols_list)}" if affected_cols_list else ""
                confirmed.append(
                    f"Confirmed input data quality or schema violation(s){col_note}; "
                    "this indicates upstream data/ingestion issues distinct from model concept drift."
                )
                possible.append(
                    "Evidence suggests an upstream ingestion, ETL, or schema change may be corrupting incoming records."
                )
            elif dq.reliability == SignalReliabilityStatus.RELIABLE:
                observed.append(
                    f"Data quality checks passed across n={dq.sample_size} record(s)."
                )
            else:
                limitations.append(f"Data quality reliability limited ({dq.reliability.value}): {dq.explanation}")
        else:
            limitations.append("Data quality signal was not supplied for this window.")

        # 3. Feature-level data drift diagnostics (BH-FDR + practical effect size)
        if dd is not None and dd.present:
            if dd.reliability == SignalReliabilityStatus.RELIABLE:
                if dd.adjusted_detected and affected_features:
                    num_feats = [f.feature_name for f in affected_features if f.feature_type == "numerical"]
                    cat_feats = [f.feature_name for f in affected_features if f.feature_type == "categorical"]
                    for feat_diag in affected_features:
                        observed.append(feat_diag.summary)
                    confirmed.append(
                        "Confirmed covariate distribution shift after BH-FDR correction on ranked feature(s): "
                        + ", ".join(f.feature_name for f in affected_features)
                        + "."
                    )
                    if any(f.details.get("sparse_expected_cells") for f in affected_features):
                        limitations.append(
                            "One or more categorical features had sparse expected cell counts and used rare-category pooling or permutation testing."
                        )
                    if num_feats and cat_feats:
                        possible.append(
                            "Combined shifts across numerical and categorical features suggest a broader population or behavioral change; possible contributing factor to downstream score shifts."
                        )
                    elif num_feats:
                        possible.append(
                            "Numerical feature shifts are a possible contributing factor reflecting changes in continuous customer attributes or traffic composition."
                        )
                    elif cat_feats:
                        possible.append(
                            "Categorical feature shifts suggest changing category proportions or newly observed segments in incoming traffic."
                        )
                else:
                    observed.append(
                        f"Feature distributions remained within BH-FDR and practical effect bounds "
                        f"(n={dd.sample_size}, filtered_minor={len(dd.suppressed_checks)})."
                    )
                    if dd.suppressed_checks:
                        filtered_names = [str(c.get("feature")) for c in dd.suppressed_checks[:5]]
                        limitations.append(
                            f"Minor unadjusted or low-effect feature variation on {filtered_names} was filtered by BH-FDR/practical thresholds."
                        )
            else:
                limitations.append(f"Data drift evaluation limited ({dd.reliability.value}): {dd.explanation}")
        else:
            limitations.append("Data drift signal was not supplied for this window.")

        # 4. Prediction drift diagnostics (Scenario E: avoid assuming input change without data drift)
        if pd_sig is not None and pd_sig.present:
            if pd_sig.reliability == SignalReliabilityStatus.RELIABLE:
                if pd_sig.adjusted_detected:
                    for chk in pd_sig.supporting_checks:
                        stat = chk.get("test_statistic")
                        stat_str = f", stat={stat:.3f}" if stat is not None else ""
                        observed.append(
                            f"Prediction signal '{chk['signal']}' shifted "
                            f"(method={chk['method']}{stat_str}, effect={float(chk['effect_size']):.3f}, p={chk['p_value']:.3g})."
                        )
                    confirmed.append("Confirmed shift in model prediction outputs/probabilities.")
                    if dd is not None and dd.adjusted_detected:
                        possible.append(
                            "Prediction drift is associated with co-occurring feature drift, suggesting shifted inputs may be influencing model scores."
                        )
                    else:
                        possible.append(
                            "Prediction distribution changed without broad BH-FDR input feature drift; avoid assuming marginal input distributions shifted — possible explanations include feature-interaction changes or scores clustering near the decision boundary."
                        )
                else:
                    observed.append(
                        f"Model prediction distribution remained stable (n={pd_sig.sample_size})."
                    )
                if pd_sig.metadata.get("supports_probabilities") is False:
                    limitations.append(
                        "Model adapter did not expose prediction probabilities; prediction drift relied on discrete class counts only."
                    )
            else:
                limitations.append(
                    f"Prediction drift evaluation limited ({pd_sig.reliability.value}): {pd_sig.explanation}"
                )
        else:
            limitations.append("Prediction drift signal was not supplied for this window.")

        # 5. Label availability & performance diagnostics (Scenarios A, B, C)
        cov_ratio = bundle.label_coverage_ratio
        cov_str = f"{cov_ratio * 100:.1f}%" if cov_ratio is not None else "unknown"
        if la is not None and la.present:
            observed.append(
                f"Label availability: {bundle.labeled_sample_count} matched label(s), "
                f"{bundle.pending_label_count} pending (coverage={cov_str})."
            )
        else:
            limitations.append(
                "Label availability report missing or coverage ratio unknown; pending records remain unaccounted for."
            )

        if perf is not None and perf.present:
            if bundle.label_evidence_sufficient and perf.reliability == SignalReliabilityStatus.RELIABLE:
                class_info = self._format_class_support(bundle, perf)
                if perf.adjusted_detected:
                    dropped = [item["metric"] for item in perf.supporting_checks]
                    for item in perf.supporting_checks:
                        ci = item.get("bootstrap_ci")
                        ci_str = f", 95% CI=[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else ""
                        observed.append(
                            f"Model {item['metric']} declined from {item['baseline_value']:.3f} "
                            f"to {item['current_value']:.3f} (drop={item['drop']:.3f}{ci_str})."
                        )
                    confirmed.append(
                        f"Confirmed statistically reliable performance degradation in {', '.join(dropped)} "
                        f"across n={perf.sample_size} matched labeled records ({class_info})."
                    )
                    if dq is not None and dq.adjusted_detected:
                        possible.append(
                            "Input data quality violations are associated with the observed performance drop and represent a possible contributing factor."
                        )
                    elif dd is not None and dd.adjusted_detected:
                        possible.append(
                            "Observed covariate shift is associated with degraded labeled performance; evidence suggests either model extrapolation or potential concept drift (causation not proven)."
                        )
                    else:
                        possible.append(
                            "Performance degraded without strong marginal feature drift; evidence suggests potential concept drift (change in P(Y|X)) or unmonitored context shifts."
                        )
                    limitations.append(
                        "Observational monitoring identifies statistical associations and co-occurring shifts rather than definitive causal proof."
                    )
                else:
                    observed.append(
                        f"Labeled performance remained reliable within bootstrap CI bounds "
                        f"(n={perf.sample_size}, {class_info}, filtered_fluctuations={len(perf.suppressed_checks)})."
                    )
                    confirmed.append(
                        "Confirmed no statistically reliable performance degradation on currently labeled records."
                    )
                    if perf.suppressed_checks:
                        sup_metrics = [str(item.get("metric")) for item in perf.suppressed_checks]
                        limitations.append(
                            f"Metric fluctuation(s) {sup_metrics} stayed within bootstrap/corroboration bounds and were not escalated."
                        )
                    if dd is not None and dd.adjusted_detected:
                        possible.append(
                            "Model currently appears resilient to observed covariate drift on labeled samples, though delayed arrivals should continue to be monitored."
                        )
            else:
                observed.append(
                    f"Model performance evaluation deferred ({perf.reliability.value}): {perf.explanation}"
                )
                limitations.append(
                    f"Model performance remains unconfirmed (coverage={cov_str}, labeled={bundle.labeled_sample_count}, pending={bundle.pending_label_count}); pending records are excluded and never treated as correct predictions."
                )
                if dd is not None and dd.adjusted_detected:
                    possible.append(
                        "Input feature drift is present, while true labeled performance impact cannot yet be confirmed due to insufficient label evidence."
                    )
        else:
            limitations.append(
                "Model performance signal unavailable; model accuracy cannot be confirmed."
            )

        if status == AlertStatus.NORMAL and not confirmed:
            confirmed.append(
                "All active monitoring signals and labeled performance checks passed with sufficient evidence."
            )
        elif status == AlertStatus.INSUFFICIENT_EVIDENCE and not confirmed:
            confirmed.append(
                "Insufficient evidence to confirm either healthy model performance or an operational drift/degradation incident."
            )

        # 6. Rank signals into primary vs secondary contributors & assess evidence quality
        contributions, primary_sig, secondary_sigs = self._rank_contributing_signals(
            bundle=bundle,
            status=status,
            triggering_signals=triggering_signals or [],
        )
        evidence_quality, quality_reason = self._assess_evidence_quality(
            bundle=bundle,
            status=status,
            affected_features=affected_features,
            triggering_signals=triggering_signals or [],
        )
        primary_diagnosis = self._synthesize_primary_diagnosis(
            status=status,
            bundle=bundle,
            primary_sig=primary_sig,
            secondary_sigs=secondary_sigs,
            affected_features=affected_features,
            quality_columns=quality_columns,
        )

        root_cause = RootCauseDiagnostic(
            observed_evidence=observed,
            possible_explanations=possible,
            confirmed_facts=confirmed,
        )

        label_info = {
            "label_coverage_ratio": bundle.label_coverage_ratio,
            "labeled_sample_count": bundle.labeled_sample_count,
            "pending_label_count": bundle.pending_label_count,
            "positive_label_count": bundle.positive_label_count,
            "negative_label_count": bundle.negative_label_count,
            "class_counts": perf_summary.get("class_counts"),
            "label_evidence_sufficient": bundle.label_evidence_sufficient,
        }

        return DiagnosticReport(
            alert_id=alert_id,
            batch_id=bundle.batch_id,
            pipeline_id=bundle.pipeline_id,
            model_id=bundle.model_id,
            status=status.value,
            severity=severity.value,
            primary_diagnosis=primary_diagnosis,
            evidence_quality=evidence_quality.value,
            evidence_quality_reason=quality_reason,
            primary_contributing_signal=primary_sig,
            secondary_contributing_signals=secondary_sigs,
            contributing_signals=contributions,
            affected_features=affected_features,
            affected_quality_columns=quality_columns,
            performance_summary=perf_summary,
            supporting_evidence=dict(supporting_evidence or {}),
            label_availability=label_info,
            diagnostic_limitations=limitations,
            root_cause=root_cause,
            recommendations=list(recommendations or []),
            requires_retraining_review=requires_retraining_review,
        )

    @staticmethod
    def _rank_affected_features(
        dd: Optional[NormalizedSignal],
    ) -> list[AffectedFeatureDiagnostic]:
        """Rank BH-FDR confirmed drifted features by practical effect size + BH q-value."""
        if dd is None or not dd.present or not dd.adjusted_detected:
            return []

        ranked: list[AffectedFeatureDiagnostic] = []
        for chk in dd.supporting_checks:
            feat = str(chk["feature"])
            method = str(chk.get("method", ""))
            stat = chk.get("test_statistic")
            pval = chk.get("p_value")
            qval = chk.get("fdr_q_value")
            eff = float(chk.get("effect_size") or 0.0)
            inc_n = int(chk.get("sample_size") or dd.sample_size)
            ref_n = chk.get("reference_sample_size")
            meta = chk.get("metadata", {})

            effective_q = float(qval) if qval is not None else (float(pval) if pval is not None else 1.0)
            stat_strength = min(1.0, max(0.0, -log10(max(effective_q, 1e-12)) / 6.0))
            rank_score = round(0.65 * min(1.0, eff) + 0.35 * stat_strength, 6)

            is_numeric = "kolmogorov_smirnov" in method
            feat_type = "numerical" if is_numeric else "categorical"
            if is_numeric:
                ref_m = meta.get("reference_mean")
                inc_m = meta.get("incoming_mean")
                shift_note = (
                    f", mean {ref_m:.2f} -> {inc_m:.2f}"
                    if ref_m is not None and inc_m is not None
                    else ""
                )
                stat_note = f"KS D={float(stat if stat is not None else eff):.3f}"
                summary = (
                    f"Numerical feature '{feat}' shifted ({stat_note}, "
                    f"p={pval:.3g}, BH q={effective_q:.3g}, n_ref={ref_n}, n_inc={inc_n}{shift_note})."
                )
            else:
                chi_note = f"chi2={float(stat):.2f}, " if stat is not None else ""
                unseen = meta.get("unseen_categories") or []
                pooled = meta.get("pooled_categories") or []
                extra = []
                if unseen:
                    extra.append(f"unseen={unseen}")
                if pooled:
                    extra.append(f"pooled_rare={pooled}")
                extra_str = (", " + "; ".join(extra)) if extra else ""
                summary = (
                    f"Categorical feature '{feat}' shifted ({chi_note}method={method}, "
                    f"Cramer's V={eff:.3f}, p={pval:.3g}, BH q={effective_q:.3g}{extra_str})."
                )

            ranked.append(
                AffectedFeatureDiagnostic(
                    feature_name=feat,
                    feature_type=feat_type,
                    statistical_method=method,
                    test_statistic=float(stat) if stat is not None else None,
                    p_value=float(pval) if pval is not None else None,
                    fdr_q_value=effective_q,
                    effect_size=eff,
                    rank_score=rank_score,
                    reference_sample_size=int(ref_n) if ref_n is not None else None,
                    incoming_sample_size=inc_n,
                    summary=summary,
                    details=dict(meta),
                )
            )

        ranked.sort(key=lambda item: (item.rank_score, item.effect_size), reverse=True)
        return ranked

    @staticmethod
    def _extract_quality_columns(dq: Optional[NormalizedSignal]) -> dict[str, Any]:
        if dq is None or not dq.present or not dq.adjusted_detected:
            return {}
        affected_cols: set[str] = set()
        check_types: list[str] = []
        details: dict[str, Any] = {}
        for chk in dq.supporting_checks:
            cname = str(chk.get("check", ""))
            check_types.append(cname)
            meta = chk.get("metadata", {})
            if "nonzero_missing_counts" in meta:
                cols = list(meta["nonzero_missing_counts"].keys())
                affected_cols.update(cols)
                details["missing_counts"] = meta["nonzero_missing_counts"]
            if "unexpected_values_by_column" in meta:
                cols = list(meta["unexpected_values_by_column"].keys())
                affected_cols.update(cols)
                details["unexpected_categories"] = meta["unexpected_values_by_column"]
            if "range_violations_by_column" in meta:
                cols = list(meta["range_violations_by_column"].keys())
                affected_cols.update(cols)
                details["range_violations"] = meta["range_violations_by_column"]
            for err_key in ("structural_errors", "dtype_errors"):
                if err_key in meta and meta[err_key]:
                    details[err_key] = meta[err_key]
                    for err in meta[err_key]:
                        if err.get("column"):
                            affected_cols.add(str(err["column"]))
        return {
            "check_types": check_types,
            "affected_columns": sorted(affected_cols),
            "details": details,
        }

    @staticmethod
    def _extract_performance_summary(
        perf: Optional[NormalizedSignal],
        bundle: AggregatedSignalsBundle,
    ) -> dict[str, Any]:
        if perf is None or not perf.present:
            return {"available": False}
        return {
            "available": True,
            "reliability": perf.reliability.value,
            "degraded_detected": perf.adjusted_detected,
            "sample_size": perf.sample_size,
            "positive_label_count": bundle.positive_label_count,
            "negative_label_count": bundle.negative_label_count,
            "class_counts": perf.metadata.get("class_counts"),
            "degraded_metrics": list(perf.supporting_checks),
            "filtered_metrics": list(perf.suppressed_checks),
            "bootstrap_cis": perf.metadata.get("bootstrap_cis", {}),
        }

    @staticmethod
    def _rank_contributing_signals(
        bundle: AggregatedSignalsBundle,
        status: AlertStatus,
        triggering_signals: list[str],
    ) -> tuple[list[SignalContribution], Optional[str], list[str]]:
        order_names = (
            "model_performance",
            "data_quality",
            "prediction_drift",
            "data_drift",
            "label_availability",
        )
        scored: list[tuple[float, SignalContribution]] = []
        active_set = set(triggering_signals)

        for name in order_names:
            sig = bundle.get(name)
            if sig is None:
                continue
            is_trigger = name in active_set or (
                sig.adjusted_detected and (name != "label_availability" or status == AlertStatus.INSUFFICIENT_EVIDENCE)
            )
            score = (
                _PRIORITY_BASE.get(name, 1.0) + min(1.0, sig.effect_score) * max(0.25, sig.confidence_weight)
                if is_trigger
                else 0.0
            )
            scored.append(
                (
                    score,
                    SignalContribution(
                        signal_name=name,
                        role="none",
                        detected=sig.adjusted_detected,
                        reliability=sig.reliability.value,
                        severity=sig.severity.value,
                        effect_score=sig.effect_score,
                        confidence_weight=sig.confidence_weight,
                        sample_size=sig.sample_size,
                        summary=sig.explanation,
                    ),
                )
            )

        active_items = [pair for pair in scored if pair[0] > 0.0]
        active_items.sort(key=lambda p: p[0], reverse=True)

        primary: Optional[str] = None
        secondaries: list[str] = []
        if status != AlertStatus.NORMAL and active_items:
            primary = active_items[0][1].signal_name
            active_items[0][1].role = "primary"
            for _, item in active_items[1:]:
                item.role = "secondary"
                secondaries.append(item.signal_name)

        contributions = [item for _, item in scored]
        return contributions, primary, secondaries

    @staticmethod
    def _assess_evidence_quality(
        bundle: AggregatedSignalsBundle,
        status: AlertStatus,
        affected_features: list[AffectedFeatureDiagnostic],
        triggering_signals: list[str],
    ) -> tuple[EvidenceQualityLevel, str]:
        if status == AlertStatus.INSUFFICIENT_EVIDENCE or not bundle.unlabeled_evidence_sufficient:
            return (
                EvidenceQualityLevel.INSUFFICIENT,
                "Required sample size, label coverage, class support, or detector inputs are insufficient.",
            )

        dd = bundle.get("data_drift")
        pd_sig = bundle.get("prediction_drift")
        dq = bundle.get("data_quality")
        perf = bundle.get("model_performance")

        has_suppressed = bool(
            (dd and dd.suppressed_checks)
            or (pd_sig and pd_sig.suppressed_checks)
            or (perf and perf.suppressed_checks)
        )

        if status == AlertStatus.NORMAL:
            if has_suppressed:
                return (
                    EvidenceQualityLevel.WEAK_OR_BORDERLINE,
                    "Nominal NORMAL state backed by sufficient label coverage, with minor borderline fluctuations filtered by BH-FDR or bootstrap CI.",
                )
            return (
                EvidenceQualityLevel.STRONG,
                "Sufficient unlabeled sample sizes, sufficient label coverage/class support, and clean CI-verified performance checks support NORMAL status.",
            )

        # WARNING / CRITICAL cases
        if perf and perf.adjusted_detected and bundle.label_evidence_sufficient:
            return (
                EvidenceQualityLevel.STRONG,
                "Confirmed performance degradation backed by sufficient label coverage, class support, and bootstrap CIs.",
            )
        if dq and dq.adjusted_detected:
            return (
                EvidenceQualityLevel.STRONG,
                "Schema/domain validation checks directly observed concrete input quality violations.",
            )
        max_effect = max(
            [f.effect_size for f in affected_features]
            + ([pd_sig.effect_score] if pd_sig and pd_sig.adjusted_detected else []),
            default=0.0,
        )
        if not bundle.label_evidence_sufficient:
            if len(triggering_signals) >= 2 and max_effect >= 0.20:
                return (
                    EvidenceQualityLevel.STRONG,
                    "Strong multi-signal unlabeled evidence detected, though labeled performance impact remains unconfirmed.",
                )
            return (
                EvidenceQualityLevel.WEAK_OR_BORDERLINE,
                "Unlabeled drift detected without sufficient ground-truth labels to confirm performance impact.",
            )
        if max_effect >= 0.20 or len(triggering_signals) >= 2 or len(affected_features) >= 3:
            return (
                EvidenceQualityLevel.STRONG,
                "Strong BH-FDR adjusted effect sizes across sufficient sample and label evidence.",
            )
        return (
            EvidenceQualityLevel.WEAK_OR_BORDERLINE,
            "Triggered drift signal sits near practical effect thresholds; continue monitoring for persistence.",
        )

    @staticmethod
    def _synthesize_primary_diagnosis(
        status: AlertStatus,
        bundle: AggregatedSignalsBundle,
        primary_sig: Optional[str],
        secondary_sigs: list[str],
        affected_features: list[AffectedFeatureDiagnostic],
        quality_columns: dict[str, Any],
    ) -> str:
        if status == AlertStatus.NORMAL:
            return (
                "No operational drift, quality failure, or statistically reliable performance "
                f"degradation observed (labeled n={bundle.labeled_sample_count})."
            )
        if status == AlertStatus.INSUFFICIENT_EVIDENCE:
            return (
                "Insufficient evidence to determine model health reliably: "
                + "; ".join(bundle.missing_or_insufficient_evidence[:3])
                + "."
            )

        parts: list[str] = []
        if primary_sig == "model_performance":
            parts.append(
                f"Alert ({status.value}) driven primarily by confirmed model performance degradation on {bundle.labeled_sample_count} labeled records"
            )
        elif primary_sig == "data_quality":
            cols = quality_columns.get("affected_columns", [])
            col_desc = f" affecting column(s) {', '.join(cols[:4])}" if cols else ""
            parts.append(f"Alert ({status.value}) driven primarily by input data quality violations{col_desc}")
        elif primary_sig == "data_drift":
            feat_desc = ", ".join(f.feature_name for f in affected_features[:3]) or "monitored features"
            parts.append(
                f"Alert ({status.value}) driven primarily by BH-FDR feature drift on {feat_desc}"
            )
        elif primary_sig == "prediction_drift":
            parts.append(f"Alert ({status.value}) driven primarily by shifts in model predictions/probabilities")
        else:
            parts.append(f"Alert ({status.value}) triggered by monitoring checks")

        if secondary_sigs:
            parts.append(f"associated with secondary signal(s): {', '.join(secondary_sigs)}")
        if not bundle.label_evidence_sufficient:
            parts.append("model performance impact cannot yet be confirmed due to insufficient label evidence")

        return "; ".join(parts) + "."

    @staticmethod
    def _format_class_support(bundle: AggregatedSignalsBundle, perf: NormalizedSignal) -> str:
        class_counts = perf.metadata.get("class_counts")
        if bundle.positive_label_count is not None and bundle.negative_label_count is not None:
            return f"pos={bundle.positive_label_count}, neg={bundle.negative_label_count}"
        if class_counts:
            return f"class_counts={class_counts}"
        return f"n={perf.sample_size}"
