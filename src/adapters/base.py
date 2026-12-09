"""Abstract base interface for DriftGuard model adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import pandas as pd

from ..core.exceptions import ModelAdapterError, PredictionError
from ..core.results import PredictionOutput

FeatureInput = Union[pd.DataFrame, np.ndarray]


class BaseModelAdapter(ABC):
    """Model-independent adapter contract for deployed ML models.

    Monitoring algorithms interact exclusively with this interface so that
    different ML backends (e.g., Scikit-learn, XGBoost) can be swapped
    without modifying monitoring or alerting logic.
    """

    adapter_type: str = "base"

    def __init__(self, model_name: str = "unnamed_model") -> None:
        self._model_name = model_name
        self._model: Any = None
        self._model_path: Optional[Path] = None

    @property
    def model_name(self) -> str:
        """Human-readable identifier for the adapted model."""
        return self._model_name

    @property
    def model_path(self) -> Optional[Path]:
        """Filesystem path from which the model was loaded, if any."""
        return self._model_path

    @property
    def is_loaded(self) -> bool:
        """Return True if a trained model artifact is loaded and ready."""
        return self._model is not None

    @property
    @abstractmethod
    def supports_probabilities(self) -> bool:
        """Whether the loaded model can produce prediction probabilities."""

    @property
    def expected_features(self) -> Optional[list[str]]:
        """Expected input feature names if exposed by the underlying model."""
        return None

    @property
    def n_expected_features(self) -> Optional[int]:
        """Expected input feature count if exposed by the underlying model."""
        return None

    @abstractmethod
    def load_model(self, model_path: Union[str, Path]) -> None:
        """Load a trained model artifact from disk."""

    @abstractmethod
    def predict(self, features: FeatureInput) -> np.ndarray:
        """Generate point predictions for the supplied feature batch."""

    @abstractmethod
    def predict_proba(self, features: FeatureInput) -> np.ndarray:
        """Generate class probability predictions for the supplied feature batch."""

    def predict_with_proba(self, features: FeatureInput) -> PredictionOutput:
        """Generate predictions and attach probabilities when supported."""
        predictions = self.predict(features)
        probabilities = self.predict_proba(features) if self.supports_probabilities else None
        return PredictionOutput(
            predictions=predictions,
            probabilities=probabilities,
            model_name=self.model_name,
            adapter_type=self.adapter_type,
        )

    @abstractmethod
    def get_metadata(self) -> dict[str, Any]:
        """Return descriptive metadata about the loaded model and adapter."""

    def _ensure_loaded(self) -> None:
        if not self.is_loaded:
            raise ModelAdapterError(
                f"Model '{self.model_name}' is not loaded. Call load_model() first."
            )

    def _prepare_features(self, features: FeatureInput) -> FeatureInput:
        """Validate input shape and align DataFrame columns when feature names are known."""
        self._ensure_loaded()

        if isinstance(features, pd.DataFrame):
            if features.empty:
                raise PredictionError("Cannot generate predictions on an empty DataFrame.")
            expected_cols = self.expected_features
            if expected_cols is not None:
                missing_cols = [col for col in expected_cols if col not in features.columns]
                if missing_cols:
                    raise PredictionError(
                        f"Missing required feature columns for model '{self.model_name}': "
                        f"{missing_cols}"
                    )
                return features[expected_cols]

            expected_count = self.n_expected_features
            if expected_count is not None and features.shape[1] != expected_count:
                raise PredictionError(
                    f"Feature count mismatch for model '{self.model_name}': "
                    f"expected {expected_count}, got {features.shape[1]}."
                )
            return features

        if isinstance(features, np.ndarray):
            if features.size == 0:
                raise PredictionError("Cannot generate predictions on an empty array.")
            if features.ndim != 2:
                raise PredictionError(
                    f"Input NumPy array must be 2D, got {features.ndim}D with shape {features.shape}."
                )
            expected_count = self.n_expected_features
            if expected_count is not None and features.shape[1] != expected_count:
                raise PredictionError(
                    f"Feature count mismatch for model '{self.model_name}': "
                    f"expected {expected_count}, got {features.shape[1]}."
                )
            return features

        raise PredictionError(
            f"Unsupported feature input type '{type(features).__name__}'. "
            "Expected pandas.DataFrame or numpy.ndarray."
        )
