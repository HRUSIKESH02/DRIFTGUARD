"""Evidence-based, non-destructive operator recommendation generator for DriftGuard."""

from __future__ import annotations

from typing import Any, Optional

from .alert_schema import (
    AffectedFeatureDiagnostic,
    AggregatedSignalsBundle,
    AlertStatus,
    RecommendationItem,
)


class RecommendationEngine:
    """Produces structured next-step investigations without automatic retraining or edits."""

    def __init__(self, enable_retraining_recommendations: bool = True) -> None:
        self.enable_retraining_recommendations = bool(enable_retraining_recommendations)

    def generate(
        self,
        bundle: AggregatedSignalsBundle,
        status: AlertStatus,
        signal_streaks: dict[str, int],
        persistence_threshold: int = 2,
        affected_features: Optional[list[AffectedFeatureDiagnostic]] = None,
        quality_columns: Optional[dict[str, Any]] = None,
    ) -> tuple[list[str], bool]:
        """Return backward-compatible (recommended_action_strings, requires_retraining_review)."""
        items, requires_review = self.generate_structured(
            bundle=bundle,
            status=status,
            signal_streaks=signal_streaks,
            persistence_threshold=persistence_threshold,
            affected_features=affected_features,
            quality_columns=quality_columns,
        )
        return [item.recommendation for item in items], requires_review

    def generate_structured(
        self,
        bundle: AggregatedSignalsBundle,
        status: AlertStatus,
        signal_streaks: dict[str, int],
        persistence_threshold: int = 2,
        affected_features: Optional[list[AffectedFeatureDiagnostic]] = None,
        quality_columns: Optional[dict[str, Any]] = None,
    ) -> tuple[list[RecommendationItem], bool]:
        """Return structured RecommendationItem entries tied directly to observed evidence."""
        items: list[RecommendationItem] = []
        requires_retraining_review = False

        dd = bundle.get("data_drift")
        pd_sig = bundle.get("prediction_drift")
        dq = bundle.get("data_quality")
        perf = bundle.get("model_performance")
        features = affected_features or []
        qcols = quality_columns or {}

        # Normal state: never emit high-priority or contradictory incident recommendations
        if status == AlertStatus.NORMAL:
            items.append(
                RecommendationItem(
                    recommendation="No corrective action required; continue standard streaming monitoring.",
                    reason=(
                        f"All available checks passed within thresholds across n={bundle.labeled_sample_count} "
                        "labeled records."
                    ),
                    supporting_signal="monitoring_system",
                    priority="low",
                    next_investigation_step=(
                        "Inspect filtered borderline fluctuations in diagnostic limitations if minor variations repeat."
                        if (dd and dd.suppressed_checks) or (perf and perf.suppressed_checks)
                        else "Maintain current monitoring cadence and label ingestion schedule."
                    ),
                    supporting_evidence={
                        "label_coverage_ratio": bundle.label_coverage_ratio,
                        "labeled_sample_count": bundle.labeled_sample_count,
                    },
                )
            )
            return items, False

        # 1. Data quality recommendations (strictly non-destructive)
        if dq is not None and dq.adjusted_detected:
            affected_cols = qcols.get("affected_columns", [])
            check_types = qcols.get("check_types", [])
            col_desc = ", ".join(affected_cols[:4]) if affected_cols else "incoming columns"
            items.append(
                RecommendationItem(
                    recommendation=(
                        f"Validate schema, data types, missing values, and invalid inputs on {col_desc}."
                    ),
                    reason=(
                        f"Data quality monitor detected violation(s) ({', '.join(check_types) or 'schema/quality'}) "
                        f"across n={dq.sample_size} record(s)."
                    ),
                    supporting_signal="data_quality",
                    priority="high" if status == AlertStatus.CRITICAL else "medium",
                    next_investigation_step=(
                        f"Audit recent upstream ingestion/ETL batches for {col_desc} before interpreting downstream model metrics."
                    ),
                    supporting_evidence={
                        "affected_columns": affected_cols,
                        "check_types": check_types,
                    },
                )
            )

        # 2. Feature-level data drift recommendations (numerical vs categorical)
        if dd is not None and dd.adjusted_detected:
            num_feats = [f.feature_name for f in features if f.feature_type == "numerical"]
            cat_feats = [f.feature_name for f in features if f.feature_type == "categorical"]
            if not num_feats and not cat_feats:
                fallback = [str(c.get("feature")) for c in dd.supporting_checks[:4]]
                num_feats = fallback

            if num_feats:
                top_num = num_feats[:4]
                items.append(
                    RecommendationItem(
                        recommendation=(
                            f"Inspect numerical feature distribution(s) and upstream scaling/units for {', '.join(top_num)}."
                        ),
                        reason=(
                            "BH-FDR confirmed significant KS shift with practical effect size on "
                            f"numerical feature(s): {', '.join(top_num)}."
                        ),
                        supporting_signal="data_drift",
                        priority="medium",
                        next_investigation_step=(
                            f"Compare reference vs. incoming quantiles and summary statistics for {', '.join(top_num)}."
                        ),
                        supporting_evidence={"numerical_features": top_num},
                    )
                )
            if cat_feats:
                top_cat = cat_feats[:4]
                items.append(
                    RecommendationItem(
                        recommendation=(
                            f"Inspect new, missing, or shifted category proportions for {', '.join(top_cat)}."
                        ),
                        reason=(
                            "BH-FDR confirmed significant categorical distribution change (Cramer's V) on "
                            f"{', '.join(top_cat)}."
                        ),
                        supporting_signal="data_drift",
                        priority="medium",
                        next_investigation_step=(
                            f"Review category frequency tables and unseen category tokens for {', '.join(top_cat)}."
                        ),
                        supporting_evidence={"categorical_features": top_cat},
                    )
                )

        # 3. Prediction drift recommendations
        if pd_sig is not None and pd_sig.adjusted_detected:
            has_dd = bool(dd is not None and dd.adjusted_detected)
            items.append(
                RecommendationItem(
                    recommendation=(
                        "Inspect changes in predicted class/probability distributions and active input segments."
                    ),
                    reason=(
                        "Prediction drift detected alongside covariate drift."
                        if has_dd
                        else "Prediction drift detected without broad BH-FDR marginal input drift."
                    ),
                    supporting_signal="prediction_drift",
                    priority="medium" if bundle.label_evidence_sufficient else "high",
                    next_investigation_step=(
                        "Check predicted probability calibration and high-volume segments without assuming input distributions shifted."
                        if not has_dd
                        else "Cross-reference shifted prediction scores against top drifted input features."
                    ),
                    supporting_evidence={
                        "effect_score": pd_sig.effect_score,
                        "with_data_drift": has_dd,
                    },
                )
            )

        # 4. Label availability recommendations
        if not bundle.label_evidence_sufficient:
            cov_pct = (
                f"{bundle.label_coverage_ratio * 100:.1f}%"
                if bundle.label_coverage_ratio is not None
                else "unknown"
            )
            items.append(
                RecommendationItem(
                    recommendation=(
                        "Collect additional ground-truth labels before drawing conclusions about model performance."
                    ),
                    reason=(
                        f"Label evidence is insufficient (coverage={cov_pct}, "
                        f"labeled={bundle.labeled_sample_count}, pending={bundle.pending_label_count})."
                    ),
                    supporting_signal="label_availability",
                    priority="high" if pd_sig and pd_sig.adjusted_detected else "medium",
                    next_investigation_step=(
                        "Monitor delayed-label ingestion queue and wait until coverage, sample size, and class counts meet minimums."
                    ),
                    supporting_evidence={
                        "label_coverage_ratio": bundle.label_coverage_ratio,
                        "labeled_sample_count": bundle.labeled_sample_count,
                        "pending_label_count": bundle.pending_label_count,
                    },
                )
            )

        # 5. Performance degradation recommendations (strictly non-destructive)
        if bundle.label_evidence_sufficient and perf is not None and perf.adjusted_detected:
            perf_streak = signal_streaks.get("model_performance", 1)
            dropped_names = [str(item["metric"]) for item in perf.supporting_checks]
            items.append(
                RecommendationItem(
                    recommendation=(
                        f"Investigate degraded model {', '.join(dropped_names)} across high-error data segments."
                    ),
                    reason=(
                        f"Statistically reliable performance drop observed outside bootstrap CIs on "
                        f"n={perf.sample_size} matched labeled records."
                    ),
                    supporting_signal="model_performance",
                    priority="high",
                    next_investigation_step=(
                        "Inspect confusion matrix slices and misclassified labeled records by key segments."
                    ),
                    supporting_evidence={
                        "degraded_metrics": dropped_names,
                        "sample_size": perf.sample_size,
                    },
                )
            )
            if self.enable_retraining_recommendations and (
                status == AlertStatus.CRITICAL or perf_streak >= persistence_threshold
            ):
                requires_retraining_review = True
                items.append(
                    RecommendationItem(
                        recommendation=(
                            "Schedule an offline model retraining feasibility review using recent labeled windows (manual review only; no automatic deployment)."
                        ),
                        reason=(
                            f"Confirmed {status.value} performance degradation supported by sufficient labeled evidence "
                            f"(streak={perf_streak})."
                        ),
                        supporting_signal="model_performance",
                        priority="high",
                        next_investigation_step=(
                            "Assemble a leak-free recent labeled validation dataset and compare candidate models offline."
                        ),
                        supporting_evidence={
                            "status": status.value,
                            "performance_streak": perf_streak,
                        },
                    )
                )
        elif (
            self.enable_retraining_recommendations
            and status == AlertStatus.CRITICAL
            and (dd is not None and dd.adjusted_detected)
            and (pd_sig is not None and pd_sig.adjusted_detected)
            and (dq is None or not dq.adjusted_detected)
        ):
            requires_retraining_review = True
            items.append(
                RecommendationItem(
                    recommendation=(
                        "Prepare a recent evaluation dataset for potential offline retraining review while awaiting ground-truth labels."
                    ),
                    reason=(
                        "Persistent multi-signal covariate and prediction drift triggered CRITICAL escalation while labels remain pending."
                    ),
                    supporting_signal="data_drift",
                    priority="high",
                    next_investigation_step=(
                        "Prioritize labeling recent drifted predictions before deciding whether offline retraining is warranted."
                    ),
                    supporting_evidence={
                        "status": status.value,
                        "unlabeled_multi_signal": True,
                    },
                )
            )

        if (
            status == AlertStatus.WARNING
            and dd is not None
            and dd.adjusted_detected
            and bundle.label_evidence_sufficient
            and (perf is not None and not perf.adjusted_detected)
        ):
            items.append(
                RecommendationItem(
                    recommendation=(
                        "Keep current model deployed and continue monitoring subsequent labeled windows for delayed performance impact."
                    ),
                    reason=(
                        "Feature drift was detected, while labeled model performance remains within bootstrap uncertainty bounds."
                    ),
                    supporting_signal="model_performance",
                    priority="low",
                    next_investigation_step=(
                        "Track drifted features across upcoming windows to detect any emerging concept shift."
                    ),
                    supporting_evidence={"labeled_sample_count": bundle.labeled_sample_count},
                )
            )

        if status == AlertStatus.INSUFFICIENT_EVIDENCE and not items:
            items.append(
                RecommendationItem(
                    recommendation=(
                        "Continue monitoring and accumulate sufficient incoming and labeled records before making model decisions."
                    ),
                    reason="Evidence is currently insufficient across monitoring signals.",
                    supporting_signal="monitoring_system",
                    priority="low",
                    next_investigation_step=(
                        "Wait for window size and label coverage thresholds to be met."
                    ),
                )
            )

        # Deduplicate preserving order
        seen: set[str] = set()
        unique_items: list[RecommendationItem] = []
        for entry in items:
            if entry.recommendation not in seen:
                seen.add(entry.recommendation)
                unique_items.append(entry)
        return unique_items, requires_retraining_review
