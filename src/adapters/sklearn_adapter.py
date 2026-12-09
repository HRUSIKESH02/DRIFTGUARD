"""Scikit-learn model adapter implementation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Union

import joblib
import numpy as np

from ..core.exceptions import (
    ModelLoadError,
    PredictionError,
    UnsupportedCapabilityError,
)
from ..core.logger import get_logger
from .base import BaseModelAdapter, FeatureInput

logger = get_logger("adapters.sklearn")


class SklearnModelAdapter(BaseModelAdapter):
    """Adapter for trained Scikit-learn estimators and Pipelines."""

    adapter_type: str = "sklearn"

    def __init__(self, model_name: str = "sklearn_model") -> None:
        super().__init__(model_name=model_name)

    @property
    def supports_probabilities(self) -> bool:
        """Return True if the loaded estimator provides a callable predict_proba method."""
        if not self.is_loaded:
            return False
        predict_proba_fn = getattr(self._model, "predict_proba", None)
        return callable(predict_proba_fn)

    @property
    def expected_features(self) -> Optional[list[str]]:
        """Return feature_names_in_ as a list when recorded by Scikit-learn."""
        if not self.is_loaded:
            return None
        feature_names = getattr(self._model, "feature_names_in_", None)
        if feature_names is None:
            return None
        return [str(name) for name in feature_names]

    @property
    def n_expected_features(self) -> Optional[int]:
        """Return n_features_in_ when recorded by Scikit-learn."""
        if not self.is_loaded:
            return None
        n_features = getattr(self._model, "n_features_in_", None)
        return int(n_features) if n_features is not None else None

    def load_model(self, model_path: Union[str, Path]) -> None:
        """Load a serialized Scikit-learn estimator or pipeline using joblib."""
        path = Path(model_path)
        if not path.exists() or not path.is_file():
            raise ModelLoadError(f"Scikit-learn model file not found: {path}")

        try:
            loaded = joblib.load(path)
        except Exception as exc:  # noqa: BLE001
            raise ModelLoadError(
                f"Failed to deserialize Scikit-learn model from '{path}': {exc}"
            ) from exc

        predict_fn = getattr(loaded, "predict", None)
        if not callable(predict_fn):
            raise ModelLoadError(
                f"Loaded object from '{path}' ({type(loaded).__name__}) "
                "does not implement a callable predict() method."
            )

        self._model = loaded
        self._model_path = path.resolve()
        logger.info(
            "Loaded Scikit-learn model '%s' (%s) from %s",
            self.model_name,
            type(loaded).__name__,
            self._model_path,
        )

    def predict(self, features: FeatureInput) -> np.ndarray:
        """Generate predictions using the loaded Scikit-learn estimator."""
        prepared = self._prepare_features(features)
        try:
            preds = self._model.predict(prepared)
        except Exception as exc:  # noqa: BLE001
            raise PredictionError(
                f"Scikit-learn prediction failed for model '{self.model_name}': {exc}"
            ) from exc
        return np.asarray(preds)

    def predict_proba(self, features: FeatureInput) -> np.ndarray:
        """Generate class probability predictions when supported by the estimator."""
        self._ensure_loaded()
        if not self.supports_probabilities:
            raise UnsupportedCapabilityError(
                f"Model '{self.model_name}' ({type(self._model).__name__}) "
                "does not support predict_proba()."
            )

        prepared = self._prepare_features(features)
        try:
            probas = self._model.predict_proba(prepared)
        except Exception as exc:  # noqa: BLE001
            raise PredictionError(
                f"Scikit-learn predict_proba failed for model '{self.model_name}': {exc}"
            ) from exc
        return np.asarray(probas, dtype=float)

    def get_metadata(self) -> dict[str, Any]:
        """Return metadata describing the loaded Scikit-learn model."""
        classes = getattr(self._model, "classes_", None) if self.is_loaded else None
        return {
            "adapter_type": self.adapter_type,
            "model_name": self.model_name,
            "is_loaded": self.is_loaded,
            "model_path": str(self._model_path) if self._model_path else None,
            "estimator_class": type(self._model).__name__ if self.is_loaded else None,
            "supports_probabilities": self.supports_probabilities,
            "n_expected_features": self.n_expected_features,
            "expected_features": self.expected_features,
            "classes": classes.tolist() if classes is not None else None,
        }
