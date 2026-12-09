"""Shared statistical hypothesis tests and effect-size helpers for monitoring detectors."""

from __future__ import annotations

from collections import Counter
from math import sqrt
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ..core.results import SeverityLevel
from .base import SignalCheckResult


def classify_statistical_vs_practical(
    p_value: float,
    effect_size: float,
    alpha: float,
    practical_threshold: float,
    require_practical_significance: bool = True,
) -> tuple[bool, bool, bool, str, SeverityLevel]:
    """Separate statistical significance (p < alpha) from practical importance.

    Returns (statistically_significant, practically_significant, detected, status, severity).
    """
    stat_sig = bool(p_value < alpha)
    prac_sig = bool(effect_size >= practical_threshold)

    if stat_sig and prac_sig:
        if effect_size >= max(0.35, 2.5 * practical_threshold):
            severity = SeverityLevel.HIGH
        else:
            severity = SeverityLevel.MEDIUM
        return True, True, True, "detected", severity

    if stat_sig and not prac_sig:
        # Statistically detectable difference in a large sample, but small practical magnitude.
        detected = not require_practical_significance
        severity = SeverityLevel.LOW if detected else SeverityLevel.INFO
        return True, False, detected, "minor_statistical_difference", severity

    return False, prac_sig, False, "ok", SeverityLevel.NONE


def _normalize_category_token(value: Any) -> Any:
    """Normalize numpy/scalar categorical tokens cleanly for dictionary counting."""
    if isinstance(value, np.generic):
        return value.item()
    return value


def compute_psi(
    reference_values: pd.Series | np.ndarray,
    incoming_values: pd.Series | np.ndarray,
    bins: int = 10,
) -> float:
    """Compute Population Stability Index (PSI) between reference and incoming numeric arrays."""
    ref_arr = pd.to_numeric(pd.Series(reference_values), errors="coerce").dropna().to_numpy(dtype=float)
    inc_arr = pd.to_numeric(pd.Series(incoming_values), errors="coerce").dropna().to_numpy(dtype=float)
    if ref_arr.size == 0 or inc_arr.size == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, max(2, int(bins)) + 1)
    edges = np.unique(np.quantile(ref_arr, quantiles))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref_arr, bins=edges)
    inc_counts, _ = np.histogram(inc_arr, bins=edges)

    eps = 1e-6
    ref_pct = np.clip(ref_counts.astype(float) / float(ref_arr.size), eps, 1.0)
    inc_pct = np.clip(inc_counts.astype(float) / float(inc_arr.size), eps, 1.0)
    psi_val = float(np.sum((inc_pct - ref_pct) * np.log(inc_pct / ref_pct)))
    return max(0.0, psi_val)


def run_ks_drift_check(
    detector_name: str,
    signal_name: str,
    reference_values: pd.Series | np.ndarray,
    incoming_values: pd.Series | np.ndarray,
    p_value_threshold: float,
    practical_threshold: float,
    min_sample_size: int,
    require_practical_significance: bool = True,
    psi_threshold: float = 0.25,
) -> SignalCheckResult:
    """Run a two-sample Kolmogorov-Smirnov test for a numerical signal."""
    ref_num = pd.to_numeric(pd.Series(reference_values), errors="coerce")
    inc_num = pd.to_numeric(pd.Series(incoming_values), errors="coerce")

    ref_clean = ref_num[np.isfinite(ref_num.to_numpy(dtype=float, na_value=np.nan))].to_numpy(
        dtype=float
    )
    inc_clean = inc_num[np.isfinite(inc_num.to_numpy(dtype=float, na_value=np.nan))].to_numpy(
        dtype=float
    )

    ref_n = int(len(ref_clean))
    inc_n = int(len(inc_clean))

    if ref_n < min_sample_size or inc_n < min_sample_size:
        return SignalCheckResult(
            detector_name=detector_name,
            signal_name=signal_name,
            statistical_method="kolmogorov_smirnov_2samp",
            configured_threshold=p_value_threshold,
            practical_threshold=practical_threshold,
            sample_size=inc_n,
            reference_sample_size=ref_n,
            detected=False,
            status="insufficient_samples",
            severity=SeverityLevel.NONE,
            explanation=(
                f"Insufficient valid numeric samples for '{signal_name}' "
                f"(incoming={inc_n}, reference={ref_n}, required>={min_sample_size})."
            ),
            metadata={
                "incoming_missing_or_non_numeric": int(len(inc_num) - inc_n),
                "reference_missing_or_non_numeric": int(len(ref_num) - ref_n),
            },
        )

    ks_result = stats.ks_2samp(ref_clean, inc_clean, method="auto")
    ks_stat = float(ks_result.statistic)
    p_value = float(ks_result.pvalue)
    psi_value = compute_psi(ref_clean, inc_clean, bins=10)
    psi_drifted = bool(psi_value >= psi_threshold)
    effect_size = ks_stat

    ref_mean = float(np.mean(ref_clean))
    inc_mean = float(np.mean(inc_clean))
    ref_std = float(np.std(ref_clean, ddof=1)) if ref_n > 1 else 0.0
    inc_std = float(np.std(inc_clean, ddof=1)) if inc_n > 1 else 0.0
    ref_median = float(np.median(ref_clean))
    inc_median = float(np.median(inc_clean))

    stat_sig, prac_sig, detected, status, severity = classify_statistical_vs_practical(
        p_value=p_value,
        effect_size=effect_size,
        alpha=p_value_threshold,
        practical_threshold=practical_threshold,
        require_practical_significance=require_practical_significance,
    )
    if psi_drifted and stat_sig and not detected:
        detected = True
        prac_sig = True
        status = "detected"
        severity = SeverityLevel.HIGH if psi_value >= max(0.5, 2.0 * psi_threshold) else SeverityLevel.MEDIUM

    if status == "detected":
        explanation = (
            f"Numerical drift detected on '{signal_name}': KS D={ks_stat:.4f} "
            f"(>= {practical_threshold:.2f}), PSI={psi_value:.4f} (threshold={psi_threshold:.2f}), "
            f"p={p_value:.4g} (< {p_value_threshold:.2f}); "
            f"mean shifted from {ref_mean:.2f} to {inc_mean:.2f}."
        )
    elif status == "minor_statistical_difference":
        explanation = (
            f"Statistically significant difference on '{signal_name}' (p={p_value:.4g} < "
            f"{p_value_threshold:.2f}, PSI={psi_value:.4f}), but KS effect size D={ks_stat:.4f} is below practical "
            f"threshold {practical_threshold:.2f}; treated as minor variation."
        )
    else:
        explanation = (
            f"No significant numerical drift on '{signal_name}' "
            f"(KS D={ks_stat:.4f}, PSI={psi_value:.4f}, p={p_value:.4g})."
        )

    return SignalCheckResult(
        detector_name=detector_name,
        signal_name=signal_name,
        statistical_method="kolmogorov_smirnov_2samp",
        test_statistic=ks_stat,
        p_value=p_value,
        effect_size=effect_size,
        configured_threshold=p_value_threshold,
        practical_threshold=practical_threshold,
        sample_size=inc_n,
        reference_sample_size=ref_n,
        statistically_significant=stat_sig,
        practically_significant=prac_sig,
        detected=detected,
        status=status,
        severity=severity,
        explanation=explanation,
        metadata={
            "psi": psi_value,
            "psi_threshold": float(psi_threshold),
            "psi_drifted": psi_drifted,
            "reference_mean": ref_mean,
            "reference_std": ref_std,
            "reference_median": ref_median,
            "incoming_mean": inc_mean,
            "incoming_std": inc_std,
            "incoming_median": inc_median,
            "mean_shift": inc_mean - ref_mean,
            "incoming_missing_or_non_numeric": int(len(inc_num) - inc_n),
        },
    )


def run_chi2_drift_check(
    detector_name: str,
    signal_name: str,
    reference_values: pd.Series | np.ndarray,
    incoming_values: pd.Series | np.ndarray,
    p_value_threshold: float,
    practical_threshold: float,
    min_sample_size: int,
    require_practical_significance: bool = True,
) -> SignalCheckResult:
    """Run a two-sample Chi-square test of homogeneity with Cramer's V and TVD."""
    ref_series = pd.Series(reference_values).dropna()
    inc_series = pd.Series(incoming_values).dropna()

    ref_tokens = [_normalize_category_token(val) for val in ref_series.tolist()]
    inc_tokens = [_normalize_category_token(val) for val in inc_series.tolist()]

    ref_n = len(ref_tokens)
    inc_n = len(inc_tokens)

    if ref_n < min_sample_size or inc_n < min_sample_size:
        return SignalCheckResult(
            detector_name=detector_name,
            signal_name=signal_name,
            statistical_method="chi_square_homogeneity",
            configured_threshold=p_value_threshold,
            practical_threshold=practical_threshold,
            sample_size=inc_n,
            reference_sample_size=ref_n,
            detected=False,
            status="insufficient_samples",
            severity=SeverityLevel.NONE,
            explanation=(
                f"Insufficient valid categorical samples for '{signal_name}' "
                f"(incoming={inc_n}, reference={ref_n}, required>={min_sample_size})."
            ),
            metadata={
                "incoming_missing": int(pd.Series(incoming_values).isna().sum()),
                "reference_missing": int(pd.Series(reference_values).isna().sum()),
            },
        )

    ref_counter = Counter(ref_tokens)
    inc_counter = Counter(inc_tokens)
    categories = sorted(set(ref_counter.keys()) | set(inc_counter.keys()), key=str)

    if len(categories) < 2:
        return SignalCheckResult(
            detector_name=detector_name,
            signal_name=signal_name,
            statistical_method="chi_square_homogeneity",
            test_statistic=0.0,
            p_value=1.0,
            effect_size=0.0,
            configured_threshold=p_value_threshold,
            practical_threshold=practical_threshold,
            sample_size=inc_n,
            reference_sample_size=ref_n,
            statistically_significant=False,
            practically_significant=False,
            detected=False,
            status="ok",
            severity=SeverityLevel.NONE,
            explanation=(
                f"Signal '{signal_name}' has only one observed category across reference "
                "and incoming windows; no distributional change."
            ),
            metadata={"categories": [str(cat) for cat in categories]},
        )

    ref_counts = np.array([ref_counter.get(cat, 0) for cat in categories], dtype=float)
    inc_counts = np.array([inc_counter.get(cat, 0) for cat in categories], dtype=float)
    contingency = np.vstack([ref_counts, inc_counts])

    raw_chi2, raw_p_value, raw_dof, expected = stats.chi2_contingency(contingency, correction=False)
    total_n = float(ref_n + inc_n)
    cramers_v = float(sqrt(raw_chi2 / total_n)) if total_n > 0.0 else 0.0

    ref_probs = ref_counts / float(ref_n)
    inc_probs = inc_counts / float(inc_n)
    tvd = float(0.5 * np.sum(np.abs(ref_probs - inc_probs)))

    unseen_categories = [str(cat) for cat in categories if ref_counter.get(cat, 0) == 0]
    low_expected_ratio = float(np.mean(expected < 5.0))
    is_sparse = bool(np.any(expected < 1.0) or low_expected_ratio > 0.20)

    stat_method = "chi_square_homogeneity"
    chi2_stat = float(raw_chi2)
    p_value = float(raw_p_value)
    dof = int(raw_dof)
    pooled_categories: list[str] = []

    if is_sparse:
        # Step 1: Attempt pooling sparse categories into a shared rare bucket when K > 2
        sparse_mask = np.min(expected, axis=0) < 5.0
        if len(categories) > 2 and int(np.sum(sparse_mask)) >= 2:
            kept_idx = [i for i, flag in enumerate(sparse_mask) if not flag]
            pooled_categories = [str(categories[i]) for i, flag in enumerate(sparse_mask) if flag]
            if kept_idx:
                pooled_ref = np.append(ref_counts[kept_idx], float(np.sum(ref_counts[sparse_mask])))
                pooled_inc = np.append(inc_counts[kept_idx], float(np.sum(inc_counts[sparse_mask])))
                pooled_table = np.vstack([pooled_ref, pooled_inc])
                p_chi2, p_pval, p_dof, p_exp = stats.chi2_contingency(pooled_table, correction=False)
                p_low_ratio = float(np.mean(p_exp < 5.0))
                if not np.any(p_exp < 1.0) and p_low_ratio <= 0.20:
                    stat_method = "chi_square_homogeneity_pooled"
                    chi2_stat = float(p_chi2)
                    p_value = float(p_pval)
                    dof = int(p_dof)
                    is_sparse = False

        # Step 2: Fallback to exact deterministic permutation p-value if cells remain sparse
        if is_sparse:
            stat_method = "chi_square_permutation"
            p_value = _permutation_chi2_p_value(
                ref_counts=ref_counts.astype(int),
                inc_counts=inc_counts.astype(int),
                observed_chi2=float(raw_chi2),
                n_permutations=2000,
                seed=42,
            )

    stat_sig, prac_sig, detected, status, severity = classify_statistical_vs_practical(
        p_value=float(p_value),
        effect_size=cramers_v,
        alpha=p_value_threshold,
        practical_threshold=practical_threshold,
        require_practical_significance=require_practical_significance,
    )

    if status == "detected":
        explanation = (
            f"Categorical drift detected on '{signal_name}' ({stat_method}): chi2={chi2_stat:.4f} (dof={dof}), "
            f"p={p_value:.4g} (< {p_value_threshold:.2f}), Cramer's V={cramers_v:.4f} "
            f"(>= {practical_threshold:.2f}), TVD={tvd:.4f}."
        )
    elif status == "minor_statistical_difference":
        explanation = (
            f"Statistically significant categorical difference on '{signal_name}' ({stat_method}, "
            f"p={p_value:.4g} < {p_value_threshold:.2f}), but Cramer's V={cramers_v:.4f} "
            f"is below practical threshold {practical_threshold:.2f} (TVD={tvd:.4f}); "
            "treated as minor variation."
        )
    else:
        explanation = (
            f"No significant categorical drift on '{signal_name}' ({stat_method}: "
            f"chi2={chi2_stat:.4f}, p={p_value:.4g}, Cramer's V={cramers_v:.4f})."
        )

    return SignalCheckResult(
        detector_name=detector_name,
        signal_name=signal_name,
        statistical_method=stat_method,
        test_statistic=float(chi2_stat),
        p_value=float(p_value),
        effect_size=cramers_v,
        configured_threshold=p_value_threshold,
        practical_threshold=practical_threshold,
        sample_size=inc_n,
        reference_sample_size=ref_n,
        statistically_significant=stat_sig,
        practically_significant=prac_sig,
        detected=detected,
        status=status,
        severity=severity,
        explanation=explanation,
        metadata={
            "degrees_of_freedom": int(dof),
            "cramers_v": cramers_v,
            "total_variation_distance": tvd,
            "unseen_categories": unseen_categories,
            "low_expected_cell_ratio": low_expected_ratio,
            "sparse_expected_cells": bool(np.any(expected < 1.0) or low_expected_ratio > 0.20),
            "pooled_categories": pooled_categories,
            "reference_distribution": {
                str(cat): float(prob) for cat, prob in zip(categories, ref_probs)
            },
            "incoming_distribution": {
                str(cat): float(prob) for cat, prob in zip(categories, inc_probs)
            },
        },
    )


def _permutation_chi2_p_value(
    ref_counts: np.ndarray,
    inc_counts: np.ndarray,
    observed_chi2: float,
    n_permutations: int = 2000,
    seed: int = 42,
) -> float:
    """Compute a deterministic Monte Carlo permutation p-value for sparse contingency tables."""
    col_totals = (ref_counts + inc_counts).astype(int)
    ref_n = int(ref_counts.sum())
    inc_n = int(inc_counts.sum())
    total_n = ref_n + inc_n
    if total_n <= 0 or ref_n <= 0 or inc_n <= 0:
        return 1.0

    # Multivariate hypergeometric draws preserve fixed row marginals (ref_n, inc_n) and col_totals.
    rng = np.random.default_rng(seed)
    ref_draws = rng.multivariate_hypergeometric(col_totals, ref_n, size=n_permutations).astype(float)
    inc_draws = col_totals[None, :].astype(float) - ref_draws

    expected_ref = (col_totals[None, :].astype(float) * float(ref_n)) / float(total_n)
    expected_inc = (col_totals[None, :].astype(float) * float(inc_n)) / float(total_n)

    chi2_ref = np.divide(
        (ref_draws - expected_ref) ** 2,
        expected_ref,
        out=np.zeros_like(ref_draws),
        where=expected_ref > 0,
    ).sum(axis=1)
    chi2_inc = np.divide(
        (inc_draws - expected_inc) ** 2,
        expected_inc,
        out=np.zeros_like(inc_draws),
        where=expected_inc > 0,
    ).sum(axis=1)
    chi2_perms = chi2_ref + chi2_inc

    ge_count = int(np.sum(chi2_perms >= (observed_chi2 - 1e-12)))
    return float((1 + ge_count) / (n_permutations + 1))
