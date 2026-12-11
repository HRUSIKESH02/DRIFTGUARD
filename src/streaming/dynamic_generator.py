"""Dynamic random customer batch generator for realistic live DriftGuard streams."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import uuid

import numpy as np
import pandas as pd


@dataclass(frozen=True, slots=True)
class LiveStreamRegime:
    """Describes the current customer traffic and concept-drift regime for a batch."""

    name: str
    charge_multiplier_low: float
    charge_multiplier_high: float
    tenure_jitter: int
    label_noise_rate: float
    correct_bias_weight: float
    short_tenure_bias: float


_REGIME_CYCLE: tuple[LiveStreamRegime, ...] = (
    LiveStreamRegime(
        name="healthy_high_precision",
        charge_multiplier_low=0.94,
        charge_multiplier_high=1.06,
        tenure_jitter=2,
        label_noise_rate=0.02,
        correct_bias_weight=0.45,
        short_tenure_bias=0.0,
    ),
    LiveStreamRegime(
        name="baseline_mixed_variation",
        charge_multiplier_low=0.88,
        charge_multiplier_high=1.12,
        tenure_jitter=4,
        label_noise_rate=0.05,
        correct_bias_weight=0.0,
        short_tenure_bias=0.0,
    ),
    LiveStreamRegime(
        name="mild_concept_shift",
        charge_multiplier_low=1.12,
        charge_multiplier_high=1.32,
        tenure_jitter=6,
        label_noise_rate=0.16,
        correct_bias_weight=-0.25,
        short_tenure_bias=0.25,
    ),
    LiveStreamRegime(
        name="severe_drift_degradation",
        charge_multiplier_low=1.28,
        charge_multiplier_high=1.58,
        tenure_jitter=8,
        label_noise_rate=0.26,
        correct_bias_weight=-0.45,
        short_tenure_bias=0.45,
    ),
    LiveStreamRegime(
        name="post_drift_recovery",
        charge_multiplier_low=0.92,
        charge_multiplier_high=1.09,
        tenure_jitter=3,
        label_noise_rate=0.04,
        correct_bias_weight=0.25,
        short_tenure_bias=0.0,
    ),
    LiveStreamRegime(
        name="strong_loyal_recovery",
        charge_multiplier_low=0.95,
        charge_multiplier_high=1.05,
        tenure_jitter=2,
        label_noise_rate=0.015,
        correct_bias_weight=0.55,
        short_tenure_bias=0.0,
    ),
)

_ADDON_COLUMNS = (
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
)


class DynamicLiveBatchGenerator:
    """Generates fresh, randomized Telco-schema batches with fluctuating drift & accuracy."""

    def __init__(
        self,
        source_pool: pd.DataFrame,
        target_column: str = "Churn",
        id_column: Optional[str] = "customerID",
        baseline_correct_mask: Optional[np.ndarray] = None,
        seed: Optional[int] = None,
    ) -> None:
        if source_pool.empty:
            raise ValueError("DynamicLiveBatchGenerator requires a non-empty source_pool.")
        self._pool = source_pool.reset_index(drop=True).copy()
        self._target_column = target_column
        self._id_column = id_column
        self._correct_mask = (
            np.asarray(baseline_correct_mask, dtype=bool)
            if baseline_correct_mask is not None and len(baseline_correct_mask) == len(self._pool)
            else None
        )
        # Non-deterministic OS entropy when seed=None so every live batch differs genuinely
        self._rng = np.random.default_rng(seed)

    def generate_batch(
        self,
        batch_size: int = 200,
        window_index: int = 0,
    ) -> tuple[pd.DataFrame, LiveStreamRegime]:
        """Sample and synthesize a fresh customer DataFrame for the given window index."""
        n = max(1, int(batch_size))
        regime = _REGIME_CYCLE[int(window_index) % len(_REGIME_CYCLE)]

        weights = np.ones(len(self._pool), dtype=float)
        if self._correct_mask is not None and abs(regime.correct_bias_weight) > 1e-9:
            if regime.correct_bias_weight > 0:
                weights = np.where(
                    self._correct_mask,
                    1.0 + 3.0 * regime.correct_bias_weight,
                    max(0.2, 1.0 - 0.65 * regime.correct_bias_weight),
                )
            else:
                severity = abs(regime.correct_bias_weight)
                weights = np.where(
                    ~self._correct_mask,
                    1.0 + 3.5 * severity,
                    max(0.25, 1.0 - 0.55 * severity),
                )

        if regime.short_tenure_bias > 0.0 and "tenure" in self._pool.columns:
            tenure_vals = pd.to_numeric(self._pool["tenure"], errors="coerce").fillna(24.0).to_numpy()
            weights = np.where(tenure_vals <= 18, weights * (1.0 + 2.0 * regime.short_tenure_bias), weights)

        # Keep class ratio healthy (~24-34% positive) so F1 remains well-defined & sensitive
        if self._target_column in self._pool.columns:
            y_str = self._pool[self._target_column].astype(str).str.strip().str.lower()
            is_pos = y_str.isin({"1", "yes", "true"})
            pos_boost = float(self._rng.uniform(0.90, 1.20))
            weights = np.where(is_pos, weights * pos_boost, weights)

        probs = weights / weights.sum()
        chosen_idx = self._rng.choice(len(self._pool), size=n, replace=True, p=probs)
        batch_df = self._pool.iloc[chosen_idx].reset_index(drop=True).copy()

        # Assign unique synthetic customer IDs per generated batch
        if self._id_column and self._id_column in batch_df.columns:
            tag = uuid.uuid4().hex[:6].upper()
            batch_df[self._id_column] = [
                f"DYN-{int(window_index) + 1:03d}-{tag}-{i + 1:04d}"
                for i in range(n)
            ]

        # Perturb numerical features realistically while keeping schema invariants intact
        if "tenure" in batch_df.columns:
            base_tenure = pd.to_numeric(batch_df["tenure"], errors="coerce").fillna(12).to_numpy()
            delta_t = self._rng.integers(-regime.tenure_jitter, regime.tenure_jitter + 1, size=n)
            new_tenure = np.clip(base_tenure + delta_t, 1, 72).astype(int)
            if regime.short_tenure_bias > 0.0:
                shrink_mask = self._rng.random(n) < regime.short_tenure_bias
                new_tenure = np.where(shrink_mask, np.maximum(1, (new_tenure * 0.55).astype(int)), new_tenure)
            batch_df["tenure"] = new_tenure

        if "MonthlyCharges" in batch_df.columns:
            base_mc = pd.to_numeric(batch_df["MonthlyCharges"], errors="coerce").fillna(65.0).to_numpy()
            mult = self._rng.uniform(regime.charge_multiplier_low, regime.charge_multiplier_high, size=n)
            new_mc = np.round(np.clip(base_mc * mult, 18.25, 165.0), 2)
            batch_df["MonthlyCharges"] = new_mc

            if "TotalCharges" in batch_df.columns and "tenure" in batch_df.columns:
                tc_jitter = self._rng.uniform(0.95, 1.05, size=n)
                new_tc = np.round(
                    np.maximum(new_mc, batch_df["tenure"].to_numpy(dtype=float) * new_mc * tc_jitter),
                    2,
                )
                batch_df["TotalCharges"] = new_tc

        # Mild category perturbation on stress windows + random add-on variability
        if regime.short_tenure_bias > 0.0:
            if "Contract" in batch_df.columns:
                flip_contract = self._rng.random(n) < (0.45 * regime.short_tenure_bias)
                batch_df.loc[flip_contract, "Contract"] = "Month-to-month"
            if "InternetService" in batch_df.columns:
                flip_fiber = self._rng.random(n) < (0.35 * regime.short_tenure_bias)
                batch_df.loc[flip_fiber, "InternetService"] = "Fiber optic"

        for col in _ADDON_COLUMNS:
            if col in batch_df.columns and "InternetService" in batch_df.columns:
                has_net = batch_df["InternetService"].astype(str) != "No"
                flip_addon = has_net.to_numpy() & (self._rng.random(n) < 0.08)
                if np.any(flip_addon):
                    cur_vals = batch_df.loc[flip_addon, col].astype(str)
                    batch_df.loc[flip_addon, col] = np.where(cur_vals == "Yes", "No", "Yes")

        # Stochastic concept drift / realistic ground-truth variation
        if self._target_column in batch_df.columns and regime.label_noise_rate > 0.0:
            effective_noise = float(
                np.clip(
                    regime.label_noise_rate + self._rng.uniform(-0.015, 0.025),
                    0.0,
                    0.40,
                )
            )
            flip_target = self._rng.random(n) < effective_noise
            if np.any(flip_target):
                cur_t = batch_df.loc[flip_target, self._target_column].astype(str).str.strip()
                batch_df.loc[flip_target, self._target_column] = np.where(
                    cur_t.str.lower().isin({"1", "yes", "true"}),
                    "No",
                    "Yes",
                )

        return batch_df, regime
