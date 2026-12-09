"""Stratified train / validation / test dataset splitting utilities."""

from __future__ import annotations

from dataclasses import dataclass
from math import isclose
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass(slots=True)
class SplitResult:
    """Container holding stratified train, validation, and test splits."""

    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series
    split_metadata: dict[str, Any]


def stratified_train_val_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    train_size: float = 0.6,
    val_size: float = 0.2,
    test_size: float = 0.2,
    random_state: int = 42,
) -> SplitResult:
    """Split features and binary/multiclass target into stratified train/val/test sets."""
    if len(X) != len(y):
        raise ValueError(
            f"Feature matrix length ({len(X)}) does not match target length ({len(y)})."
        )
    if min(train_size, val_size, test_size) <= 0.0:
        raise ValueError("train_size, val_size, and test_size must all be positive.")
    if not isclose(train_size + val_size + test_size, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(
            f"Split ratios must sum to 1.0, got {train_size + val_size + test_size:.6f}."
        )

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    val_fraction_of_remaining = val_size / (train_size + val_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=val_fraction_of_remaining,
        stratify=y_train_val,
        random_state=random_state,
    )

    split_metadata = {
        "random_state": random_state,
        "requested_ratios": {
            "train": train_size,
            "val": val_size,
            "test": test_size,
        },
        "counts": {
            "total": int(len(X)),
            "train": int(len(X_train)),
            "val": int(len(X_val)),
            "test": int(len(X_test)),
        },
        "positive_rate": {
            "overall": float(y.mean()),
            "train": float(y_train.mean()),
            "val": float(y_val.mean()),
            "test": float(y_test.mean()),
        },
    }

    return SplitResult(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        split_metadata=split_metadata,
    )
