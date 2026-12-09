"""Independent prediction drift detector compatible with any classification adapter."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Optional, Sequence, Union

import numpy as np
import pandas as pd

from ..adapters import BaseModelAdapter, FeatureInput
from ..core.exceptions import DriftGuardError
from ..core.logger import get_logger
from ..core.results import SeverityLevel, SignalType
from .base import BaseMonitorDetector, DetectorReport, SignalCheckResult, make_batch_id
from .stats import run_chi2_drift_check, run_ks_drift_check

logger = get_logger("monitoring.prediction_drift")

_SEVERITY_ORDER = {
    SeverityLevel.NONE: 0,
    SeverityLevel.INFO: 1,
    SeverityLevel.LOW: 2,
    SeverityLevel.MEDIUM: 3,
    SeverityLevel.HIGH: 4,
    SeverityLevel.CRITICAL: 5,
}

ArrayLike1D = Union[Sequence[Any], np.ndarray, pd.Series]


class PredictionDriftDetector(BaseMonitorDetector):
    """Model-independent prediction distribution drift detector.

    Compares reference predictions (and prediction probabilities when available)
    against incoming predictions using:
    - Chi-square test of homogeneity (with Cramer's V and TVD) on predicted classes.
    - Two-sample Kolmogorov-Smirnov test on positive/confidence probabilities when supported.

    Works seamlessly with models that do not expose predict_proba() and also accepts
    pre-scored prediction arrays (e.g. from persisted Phase 3 streaming logs).
    """

    detector_name: str = "prediction_drift_detector"
    signal_type: SignalType = SignalType.PREDICTION_DRIFT

    def __init__(
        self,
        reference_predictions: Optional[ArrayLike1D] = None,
        reference_probabilities: Optional[Union[Sequence[float], np.ndarray, pd.Series]] = None,
        positive_class_index: int = 1,
        p_value_threshold: float = 0.05,
        practical_threshold: float = 0.10,
        min_sample_size: int = 30,
        require_practical_significance: bool = True,
    ) -> None:
        self.positive_class_index = int(positive_class_index)
        self.p_value_threshold = float(p_value_threshold)
        self.practical_threshold = float(practical_threshold)
        self.min_sample_size = int(min_sample_size)
        self.require_practical_significance = bool(require_practical_significance)

        if not (0.0 < self.p_value_threshold <= 1.0):
            raise ValueError("p_value_threshold must be within (0.0, 1.0].")
        if not (0.0 <= self.practical_threshold <= 1.0):
            raise ValueError("practical_threshold must be within [0.0, 1.0].")
        if self.min_sample_size < 1:
            raise ValueError("min_sample_size must be at least 1.")

        self._ref_predictions: Optional[np.ndarray] = None
        self._ref_probabilities: Optional[np.ndarray] = None

        if reference_predictions is not None:
            self.fit_predictions(reference_predictions, reference_probabilities)

    def fit_predictions(
        self,
        predictions: ArrayLike1D,
        probabilities: Optional[Union[Sequence[float], np.ndarray, pd.Series]] = None,
    ) -> "PredictionDriftDetector":
        """Store baseline predicted classes and optional prediction probabilities."""
        pred_arr = np.asarray(predictions)
        if pred_arr.size == 0:
            raise DriftGuardError("Reference predictions cannot be empty.")
        self._ref_predictions = pred_arr.reshape(-1)
        self._ref_probabilities = (
            self._extract_1d_probability_signal(probabilities)
            if probabilities is not None
            else None
        )
        logger.info(
            "Fitted PredictionDriftDetector on %d reference predictions (has_probabilities=%s).",
            len(self._ref_predictions),
            self._ref_probabilities is not None,
        )
        return self

    def fit_from_adapter(
        self,
        adapter: BaseModelAdapter,
        reference_features: FeatureInput,
        feature_preparer: Optional[Callable[[pd.DataFrame], pd.DataFrame]] = None,
    ) -> "PredictionDriftDetector":
        """Generate and store baseline predictions using any compatible model adapter."""
        prepared = (
            feature_preparer(reference_features)
            if feature_preparer is not None and isinstance(reference_features, pd.DataFrame)
            else reference_features
        )
        output = adapter.predict_with_proba(prepared)
        pos_idx = self._resolve_positive_class_index(adapter)
        self.positive_class_index = pos_idx
        return self.fit_predictions(output.predictions, output.probabilities)

    def detect(
        self,
        incoming_predictions: Optional[ArrayLike1D] = None,
        incoming_probabilities: Optional[Union[Sequence[float], np.ndarray, pd.Series]] = None,
        adapter: Optional[BaseModelAdapter] = None,
        incoming_features: Optional[FeatureInput] = None,
        feature_preparer: Optional[Callable[[pd.DataFrame], pd.DataFrame]] = None,
        batch_id: Optional[str] = None,
    ) -> DetectorReport:
        """Compare incoming model predictions (and probabilities if available) against baseline."""
        if self._ref_predictions is None:
            raise DriftGuardError(
                "PredictionDriftDetector must be fitted with reference predictions before detect()."
            )

        resolved_batch_id = batch_id or make_batch_id("pred-drift")
        model_metadata: dict[str, Any] = {}

        if incoming_predictions is None:
            if adapter is None or incoming_features is None:
                raise DriftGuardError(
                    "Provide either incoming_predictions or both adapter and incoming_features."
                )
            prepared = (
                feature_preparer(incoming_features)
                if feature_preparer is not None and isinstance(incoming_features, pd.DataFrame)
                else incoming_features
            )
            output = adapter.predict_with_proba(prepared)
            pred_arr = np.asarray(output.predictions).reshape(-1)
            prob_signal = (
                self._extract_1d_probability_signal(output.probabilities)
                if output.probabilities is not None
                else None
            )
            model_metadata = {
                "model_name": output.model_name,
                "adapter_type": output.adapter_type,
                "supports_probabilities": adapter.supports_probabilities,
            }
        else:
            pred_arr = np.asarray(incoming_predictions).reshape(-1)
            prob_signal = (
                self._extract_1d_probability_signal(incoming_probabilities)
                if incoming_probabilities is not None
                else None
            )
            model_metadata = {
                "supports_probabilities": prob_signal is not None,
            }

        inc_n = int(len(pred_arr))
        ref_n = int(len(self._ref_predictions))

        if inc_n == 0:
            return DetectorReport(
                detector_name=self.detector_name,
                signal_type=self.signal_type,
                batch_id=resolved_batch_id,
                detected=False,
                status="insufficient_samples",
                sample_size=0,
                reference_sample_size=ref_n,
                configured_threshold=self.p_value_threshold,
                practical_threshold=self.practical_threshold,
                summary_score=0.0,
                severity=SeverityLevel.NONE,
                explanation="Incoming prediction batch is empty (0 rows); check skipped.",
                metadata=model_metadata,
            )

        class_check = run_chi2_drift_check(
            detector_name=self.detector_name,
            signal_name="predicted_class_distribution",
            reference_values=self._ref_predictions,
            incoming_values=pred_arr,
            p_value_threshold=self.p_value_threshold,
            practical_threshold=self.practical_threshold,
            min_sample_size=self.min_sample_size,
            require_practical_significance=self.require_practical_significance,
        )

        if self._ref_probabilities is not None and prob_signal is not None:
            prob_check = run_ks_drift_check(
                detector_name=self.detector_name,
                signal_name="prediction_probability_distribution",
                reference_values=self._ref_probabilities,
                incoming_values=prob_signal,
                p_value_threshold=self.p_value_threshold,
                practical_threshold=self.practical_threshold,
                min_sample_size=self.min_sample_size,
                require_practical_significance=self.require_practical_significance,
            )
        else:
            reason = (
                "reference probabilities not configured"
                if self._ref_probabilities is None
                else "model/payload does not provide prediction probabilities"
            )
            prob_check = SignalCheckResult(
                detector_name=self.detector_name,
                signal_name="prediction_probability_distribution",
                statistical_method="kolmogorov_smirnov_2samp",
                configured_threshold=self.p_value_threshold,
                practical_threshold=self.practical_threshold,
                sample_size=inc_n,
                reference_sample_size=ref_n,
                detected=False,
                status="skipped",
                severity=SeverityLevel.NONE,
                explanation=f"Probability drift check skipped ({reason}).",
            )

        checks = [class_check, prob_check]
        active_checks = [
            chk for chk in checks if chk.status not in {"insufficient_samples", "skipped"}
        ]
        detected = any(chk.detected for chk in checks)

        max_severity = SeverityLevel.NONE
        for chk in checks:
            if _SEVERITY_ORDER[chk.severity] > _SEVERITY_ORDER[max_severity]:
                max_severity = chk.severity

        effect_values = [
            chk.effect_size for chk in active_checks if chk.effect_size is not None
        ]
        summary_score = max(effect_values) if effect_values else 0.0

        if not active_checks and any(c.status == "insufficient_samples" for c in checks):
            overall_status = "insufficient_samples"
            explanation = (
                f"Insufficient samples for prediction drift check (incoming={inc_n}, "
                f"required>={self.min_sample_size})."
            )
        elif detected:
            triggered = [c.signal_name for c in checks if c.detected]
            overall_status = "detected"
            explanation = (
                f"Prediction drift detected on {', '.join(triggered)} "
                f"(summary effect size={summary_score:.4f})."
            )
        elif any(c.status == "minor_statistical_difference" for c in checks):
            overall_status = "minor_statistical_difference"
            explanation = (
                "Minor statistically significant prediction difference below practical "
                f"threshold {self.practical_threshold:.2f} (effect={summary_score:.4f})."
            )
        else:
            overall_status = "ok"
            explanation = (
                f"No practical prediction drift detected across {len(active_checks)} active check(s) "
                f"(incoming={inc_n})."
            )

        ref_cls_series = pd.Series(self._ref_predictions).value_counts(normalize=True)
        inc_cls_series = pd.Series(pred_arr).value_counts(normalize=True)
        model_metadata["reference_class_rates"] = {str(k): float(v) for k, v in ref_cls_series.items()}
        model_metadata["incoming_class_rates"] = {str(k): float(v) for k, v in inc_cls_series.items()}
        if self._ref_probabilities is not None and prob_signal is not None:
            ref_conf = np.maximum(self._ref_probabilities, 1.0 - self._ref_probabilities)
            inc_conf = np.maximum(prob_signal, 1.0 - prob_signal)
            ref_mean_conf = float(np.mean(ref_conf))
            inc_mean_conf = float(np.mean(inc_conf))
            model_metadata["reference_mean_confidence"] = ref_mean_conf
            model_metadata["incoming_mean_confidence"] = inc_mean_conf
            model_metadata["confidence_delta"] = inc_mean_conf - ref_mean_conf
            model_metadata["reference_mean_pos_prob"] = float(np.mean(self._ref_probabilities))
            model_metadata["incoming_mean_pos_prob"] = float(np.mean(prob_signal))

        return DetectorReport(
            detector_name=self.detector_name,
            signal_type=self.signal_type,
            batch_id=resolved_batch_id,
            detected=detected,
            status=overall_status,
            sample_size=inc_n,
            reference_sample_size=ref_n,
            configured_threshold=self.p_value_threshold,
            practical_threshold=self.practical_threshold,
            summary_score=float(summary_score),
            severity=max_severity,
            explanation=explanation,
            checks=checks,
            metadata=model_metadata,
        )

    def _extract_1d_probability_signal(
        self,
        probabilities: Union[Sequence[float], np.ndarray, pd.Series],
    ) -> np.ndarray:
        """Normalize 1D positive probabilities or 2D predict_proba output to a 1D vector."""
        arr = np.asarray(probabilities, dtype=float)
        if arr.ndim == 1:
            return arr
        if arr.ndim == 2:
            if arr.shape[1] == 1:
                return arr[:, 0]
            if arr.shape[1] == 2:
                idx = self.positive_class_index if self.positive_class_index < 2 else 1
                return arr[:, idx]
            return np.max(arr, axis=1)
        raise DriftGuardError(
            f"Unsupported probabilities array shape {arr.shape}; expected 1D or 2D."
        )

    @staticmethod
    def _resolve_positive_class_index(adapter: BaseModelAdapter) -> int:
        classes = adapter.get_metadata().get("classes")
        if isinstance(classes, list) and len(classes) >= 2:
            if 1 in classes:
                return classes.index(1)
            if "Yes" in classes:
                return classes.index("Yes")
        return 1
