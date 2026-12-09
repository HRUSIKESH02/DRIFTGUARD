"""Classification evaluation metrics and structured result persistence."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass(slots=True)
class ClassificationMetrics:
    """Standardized binary classification evaluation metrics."""

    accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: Optional[float]
    confusion_matrix: list[list[int]]
    sample_count: int
    positive_rate: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize metrics to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(slots=True)
class ModelEfficiencyMetrics:
    """Measured runtime, latency, artifact footprint, and memory usage for one model."""

    tuning_time_seconds: float
    training_time_seconds: float
    inference_latency_ms_total: float
    inference_latency_ms_per_record: float
    model_size_bytes: int
    model_size_mb: float
    peak_training_memory_mb: float
    peak_inference_memory_mb: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize efficiency metrics to a JSON-compatible dictionary."""
        return asdict(self)


def evaluate_binary_classification(
    y_true: Union[np.ndarray, pd.Series, list[int]],
    y_pred: Union[np.ndarray, pd.Series, list[int]],
    y_proba: Optional[Union[np.ndarray, pd.Series]] = None,
) -> ClassificationMetrics:
    """Compute binary classification metrics without inventing undefined scores."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)

    if y_true_arr.shape != y_pred_arr.shape:
        raise ValueError(
            f"Shape mismatch between y_true {y_true_arr.shape} and y_pred {y_pred_arr.shape}."
        )
    if y_true_arr.size == 0:
        raise ValueError("Cannot evaluate metrics on empty arrays.")

    roc_auc: Optional[float] = None
    if y_proba is not None and len(np.unique(y_true_arr)) == 2:
        proba_arr = np.asarray(y_proba, dtype=float)
        if proba_arr.ndim == 2:
            if proba_arr.shape[1] < 2:
                raise ValueError(
                    f"Expected at least 2 probability columns, got shape {proba_arr.shape}."
                )
            pos_proba = proba_arr[:, 1]
        elif proba_arr.ndim == 1:
            pos_proba = proba_arr
        else:
            raise ValueError(
                f"Expected 1D or 2D probability array, got {proba_arr.ndim}D."
            )
        roc_auc = float(roc_auc_score(y_true_arr, pos_proba))

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])

    return ClassificationMetrics(
        accuracy=float(accuracy_score(y_true_arr, y_pred_arr)),
        precision=float(precision_score(y_true_arr, y_pred_arr, zero_division=0)),
        recall=float(recall_score(y_true_arr, y_pred_arr, zero_division=0)),
        f1_score=float(f1_score(y_true_arr, y_pred_arr, zero_division=0)),
        roc_auc=roc_auc,
        confusion_matrix=[[int(cell) for cell in row] for row in cm.tolist()],
        sample_count=int(y_true_arr.size),
        positive_rate=float(np.mean(y_true_arr)),
    )


def save_evaluation_results(
    report: dict[str, Any],
    json_path: Union[str, Path],
    csv_path: Optional[Union[str, Path]] = None,
) -> tuple[Path, Optional[Path]]:
    """Save structured evaluation report to JSON and optionally a flat CSV summary."""
    json_out = Path(json_path)
    json_out.parent.mkdir(parents=True, exist_ok=True)
    with json_out.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    csv_out: Optional[Path] = None
    if csv_path is not None:
        csv_out = Path(csv_path)
        csv_out.parent.mkdir(parents=True, exist_ok=True)
        rows = _build_csv_rows(report)
        fieldnames = [
            "model_name",
            "split",
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "roc_auc",
            "tn",
            "fp",
            "fn",
            "tp",
            "sample_count",
            "is_selected",
        ]
        with csv_out.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    return json_out, csv_out


def _build_csv_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    selected_name = report.get("selected_model_name")

    for candidate in report.get("candidates", []):
        val_metrics = candidate.get("validation_metrics", {})
        cm = val_metrics.get("confusion_matrix", [[0, 0], [0, 0]])
        rows.append(
            {
                "model_name": candidate.get("model_name"),
                "split": "validation",
                "accuracy": val_metrics.get("accuracy"),
                "precision": val_metrics.get("precision"),
                "recall": val_metrics.get("recall"),
                "f1_score": val_metrics.get("f1_score"),
                "roc_auc": val_metrics.get("roc_auc"),
                "tn": cm[0][0],
                "fp": cm[0][1],
                "fn": cm[1][0],
                "tp": cm[1][1],
                "sample_count": val_metrics.get("sample_count"),
                "is_selected": candidate.get("model_name") == selected_name,
            }
        )

    test_eval = report.get("test_evaluation")
    if isinstance(test_eval, dict):
        test_metrics = test_eval.get("metrics", {})
        cm = test_metrics.get("confusion_matrix", [[0, 0], [0, 0]])
        rows.append(
            {
                "model_name": test_eval.get("model_name"),
                "split": "test",
                "accuracy": test_metrics.get("accuracy"),
                "precision": test_metrics.get("precision"),
                "recall": test_metrics.get("recall"),
                "f1_score": test_metrics.get("f1_score"),
                "roc_auc": test_metrics.get("roc_auc"),
                "tn": cm[0][0],
                "fp": cm[0][1],
                "fn": cm[1][0],
                "tp": cm[1][1],
                "sample_count": test_metrics.get("sample_count"),
                "is_selected": True,
            }
        )

    return rows
