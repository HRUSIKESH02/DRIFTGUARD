"""Delayed-label classification evaluator kept independent from label storage."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Optional, Union

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from ..evaluation.metrics import evaluate_binary_classification
from .label_schema import MatchedLabeledRecord, PerformanceMetricsResult


class DelayedLabelPerformanceEvaluator:
    """Computes classification metrics strictly on matched, valid labeled predictions.

    Supports both binary and multiclass targets, handles missing probability
    estimates and single-class evaluation windows safely without division-by-zero,
    and explicitly flags insufficient sample sizes. Pending records are excluded.
    """

    def __init__(
        self,
        min_sample_size: int = 30,
        positive_label: Any = 1,
        multiclass_average: str = "weighted",
    ) -> None:
        if min_sample_size < 1:
            raise ValueError("min_sample_size must be at least 1.")
        if multiclass_average not in {"macro", "micro", "weighted"}:
            raise ValueError(
                f"Invalid multiclass_average '{multiclass_average}'. "
                "Expected one of {'macro', 'micro', 'weighted'}."
            )
        self.min_sample_size = int(min_sample_size)
        self.positive_label = positive_label
        self.multiclass_average = multiclass_average

    def evaluate_records(
        self,
        matched_records: Sequence[MatchedLabeledRecord],
        pending_count: int = 0,
    ) -> PerformanceMetricsResult:
        """Evaluate metrics across MatchedLabeledRecord items only (pending excluded)."""
        if not matched_records:
            return self.evaluate_arrays(
                y_true=[],
                y_pred=[],
                y_proba=None,
                pending_count=pending_count,
            )

        y_true = [rec.encoded_label for rec in matched_records]
        y_pred = [rec.prediction for rec in matched_records]

        y_proba: Optional[np.ndarray] = None
        if all(
            rec.class_probabilities is not None and len(rec.class_probabilities) >= 2
            for rec in matched_records
        ):
            lengths = {len(rec.class_probabilities) for rec in matched_records if rec.class_probabilities}
            if len(lengths) == 1:
                y_proba = np.asarray(
                    [rec.class_probabilities for rec in matched_records],
                    dtype=float,
                )
        elif all(
            rec.prediction_probability is not None
            and np.isfinite(float(rec.prediction_probability))
            for rec in matched_records
        ):
            y_proba = np.asarray(
                [float(rec.prediction_probability) for rec in matched_records],  # type: ignore[arg-type]
                dtype=float,
            )

        return self.evaluate_arrays(
            y_true=y_true,
            y_pred=y_pred,
            y_proba=y_proba,
            pending_count=pending_count,
        )

    def evaluate_arrays(
        self,
        y_true: Union[Sequence[Any], np.ndarray],
        y_pred: Union[Sequence[Any], np.ndarray],
        y_proba: Optional[Union[Sequence[float], np.ndarray]] = None,
        pending_count: int = 0,
    ) -> PerformanceMetricsResult:
        """Compute classification metrics on matched ground-truth and prediction arrays."""
        y_true_list = list(np.asarray(y_true, dtype=object).tolist()) if len(y_true) > 0 else []
        y_pred_list = list(np.asarray(y_pred, dtype=object).tolist()) if len(y_pred) > 0 else []

        if len(y_true_list) != len(y_pred_list):
            raise ValueError(
                f"Length mismatch between y_true ({len(y_true_list)}) and y_pred ({len(y_pred_list)})."
            )

        n_samples = len(y_true_list)
        sufficient_samples = n_samples >= self.min_sample_size

        if n_samples == 0:
            return PerformanceMetricsResult(
                sample_count=0,
                pending_excluded_count=int(pending_count),
                accuracy=None,
                precision=None,
                recall=None,
                f1_score=None,
                roc_auc=None,
                confusion_matrix=[],
                class_labels=[],
                is_binary=False,
                single_class_window=False,
                sufficient_samples=False,
                min_sample_size=self.min_sample_size,
                roc_auc_reason="no_labeled_samples",
                positive_rate=None,
                metadata={"evaluation_status": "no_labeled_samples"},
            )

        all_labels = sorted(set(y_true_list) | set(y_pred_list), key=str)
        unique_true = set(y_true_list)
        single_class_window = len(unique_true) < 2
        is_binary = len(all_labels) <= 2

        # Reuse Phase 2 binary evaluator directly for standard {0, 1} integer tasks.
        if is_binary and set(all_labels) <= {0, 1}:
            bin_metrics = evaluate_binary_classification(
                y_true=[int(v) for v in y_true_list],
                y_pred=[int(v) for v in y_pred_list],
                y_proba=y_proba,
            )
            if y_proba is None:
                roc_reason: Optional[str] = "probabilities_unavailable"
            elif single_class_window:
                roc_reason = "single_class_window"
            else:
                roc_reason = None

            return PerformanceMetricsResult(
                sample_count=bin_metrics.sample_count,
                pending_excluded_count=int(pending_count),
                accuracy=bin_metrics.accuracy,
                precision=bin_metrics.precision,
                recall=bin_metrics.recall,
                f1_score=bin_metrics.f1_score,
                roc_auc=bin_metrics.roc_auc,
                confusion_matrix=bin_metrics.confusion_matrix,
                class_labels=[0, 1],
                is_binary=True,
                single_class_window=single_class_window,
                sufficient_samples=sufficient_samples,
                min_sample_size=self.min_sample_size,
                roc_auc_reason=roc_reason,
                positive_rate=bin_metrics.positive_rate,
                metadata={
                    "averaging": "binary",
                    "evaluation_status": "ok" if sufficient_samples else "insufficient_samples",
                },
            )

        y_true_arr = np.asarray(y_true_list, dtype=object)
        y_pred_arr = np.asarray(y_pred_list, dtype=object)
        cm = confusion_matrix(y_true_arr, y_pred_arr, labels=all_labels)

        if is_binary:
            pos_label = (
                self.positive_label
                if self.positive_label in all_labels
                else all_labels[-1]
            )
            prec = float(
                precision_score(
                    y_true_arr,
                    y_pred_arr,
                    pos_label=pos_label,
                    average="binary",
                    zero_division=0,
                )
            )
            rec = float(
                recall_score(
                    y_true_arr,
                    y_pred_arr,
                    pos_label=pos_label,
                    average="binary",
                    zero_division=0,
                )
            )
            f1 = float(
                f1_score(
                    y_true_arr,
                    y_pred_arr,
                    pos_label=pos_label,
                    average="binary",
                    zero_division=0,
                )
            )
            pos_rate: Optional[float] = float(np.mean(y_true_arr == pos_label))
            roc_auc, roc_reason = self._safe_roc_auc(
                y_true_arr=y_true_arr,
                y_proba=y_proba,
                all_labels=all_labels,
                is_binary=True,
                pos_label=pos_label,
                single_class_window=single_class_window,
            )
            averaging = "binary"
        else:
            prec = float(
                precision_score(
                    y_true_arr,
                    y_pred_arr,
                    average=self.multiclass_average,
                    zero_division=0,
                )
            )
            rec = float(
                recall_score(
                    y_true_arr,
                    y_pred_arr,
                    average=self.multiclass_average,
                    zero_division=0,
                )
            )
            f1 = float(
                f1_score(
                    y_true_arr,
                    y_pred_arr,
                    average=self.multiclass_average,
                    zero_division=0,
                )
            )
            pos_rate = None
            roc_auc, roc_reason = self._safe_roc_auc(
                y_true_arr=y_true_arr,
                y_proba=y_proba,
                all_labels=all_labels,
                is_binary=False,
                pos_label=None,
                single_class_window=single_class_window,
            )
            averaging = self.multiclass_average

        return PerformanceMetricsResult(
            sample_count=n_samples,
            pending_excluded_count=int(pending_count),
            accuracy=float(accuracy_score(y_true_arr, y_pred_arr)),
            precision=prec,
            recall=rec,
            f1_score=f1,
            roc_auc=roc_auc,
            confusion_matrix=[[int(cell) for cell in row] for row in cm.tolist()],
            class_labels=all_labels,
            is_binary=is_binary,
            single_class_window=single_class_window,
            sufficient_samples=sufficient_samples,
            min_sample_size=self.min_sample_size,
            roc_auc_reason=roc_reason,
            positive_rate=pos_rate,
            metadata={
                "averaging": averaging,
                "evaluation_status": "ok" if sufficient_samples else "insufficient_samples",
            },
        )

    def _safe_roc_auc(
        self,
        y_true_arr: np.ndarray,
        y_proba: Optional[Union[Sequence[float], np.ndarray]],
        all_labels: list[Any],
        is_binary: bool,
        pos_label: Any,
        single_class_window: bool,
    ) -> tuple[Optional[float], Optional[str]]:
        if y_proba is None:
            return None, "probabilities_unavailable"
        if single_class_window:
            return None, "single_class_window"

        proba_arr = np.asarray(y_proba, dtype=float)
        if not np.all(np.isfinite(proba_arr)):
            return None, "non_finite_probabilities"

        try:
            if is_binary:
                if proba_arr.ndim == 2:
                    pos_idx = 1 if proba_arr.shape[1] >= 2 else 0
                    scores = proba_arr[:, pos_idx]
                elif proba_arr.ndim == 1:
                    scores = proba_arr
                else:
                    return None, f"invalid_probability_ndim_{proba_arr.ndim}"
                y_bin = (y_true_arr == pos_label).astype(int)
                return float(roc_auc_score(y_bin, scores)), None

            if proba_arr.ndim != 2 or proba_arr.shape[1] != len(all_labels):
                return None, "multiclass_probability_shape_mismatch"
            if len(set(y_true_arr.tolist())) != len(all_labels):
                return None, "missing_classes_in_window"
            return (
                float(
                    roc_auc_score(
                        y_true_arr,
                        proba_arr,
                        multi_class="ovr",
                        average=self.multiclass_average,
                        labels=all_labels,
                    )
                ),
                None,
            )
        except ValueError as exc:
            return None, f"roc_auc_undefined:{exc}"
