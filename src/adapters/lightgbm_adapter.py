"""LightGBM model adapter implementation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Union

import joblib
import lightgbm as lgb
import numpy as np

from ..core.exceptions import (
    ModelLoadError,
    PredictionError,
    UnsupportedCapabilityError,
)
from ..core.logger import get_logger
from .base import BaseModelAdapter, FeatureInput

logger = get_logger("adapters.lightgbm")

_NATIVE_SUFFIXES = {".txt", ".lgb", ".model"}
_JOBLIB_SUFFIXES = {".joblib", ".pkl"}


class LightGBMModelAdapter(BaseModelAdapter):
    """Adapter for trained LightGBM models (Scikit-learn API, Pipeline, or native Booster)."""

    adapter_type: str = "lightgbm"

    def __init__(
        self,
        model_name: str = "lightgbm_model",
        task_type: str = "classification",
    ) -> None:
        super().__init__(model_name=model_name)
        normalized_task = task_type.lower()
        if normalized_task not in {"classification", "regression"}:
            raise ValueError("task_type must be 'classification' or 'regression'.")
        self._task_type = normalized_task
        self._is_native_booster = False

    @property
    def supports_probabilities(self) -> bool:
        """Return True when the loaded LightGBM model exposes class probabilities."""
        if not self.is_loaded:
            return False
        if self._is_native_booster:
            return self._task_type == "classification"
        return callable(getattr(self._model, "predict_proba", None))

    @property
    def expected_features(self) -> Optional[list[str]]:
        """Return expected feature names if recorded by LightGBM or sklearn Pipeline."""
        if not self.is_loaded:
            return None
        feature_names = getattr(self._model, "feature_names_in_", None)
        if feature_names is not None:
            return [str(name) for name in feature_names]
        feature_name_attr = getattr(self._model, "feature_name_", None)
        if feature_name_attr is not None:
            return [str(name) for name in feature_name_attr]
        if self._is_native_booster:
            return [str(name) for name in self._model.feature_name()]
        return None

    @property
    def n_expected_features(self) -> Optional[int]:
        """Return expected feature count if recorded by the LightGBM model."""
        if not self.is_loaded:
            return None
        n_features = getattr(self._model, "n_features_in_", None)
        if n_features is not None:
            return int(n_features)
        if self._is_native_booster:
            return int(self._model.num_feature())
        return None

    def load_model(self, model_path: Union[str, Path]) -> None:
        """Load a LightGBM model serialized via joblib or native Booster text format."""
        path = Path(model_path)
        if not path.exists() or not path.is_file():
            raise ModelLoadError(f"LightGBM model file not found: {path}")

        suffix = path.suffix.lower()
        try:
            if suffix in _JOBLIB_SUFFIXES:
                loaded = joblib.load(path)
                is_booster = isinstance(loaded, lgb.Booster)
                if not is_booster and not callable(getattr(loaded, "predict", None)):
                    raise ModelLoadError(
                        f"Joblib artifact '{path}' ({type(loaded).__name__}) "
                        "is neither a LightGBM Booster nor a Scikit-learn compatible estimator."
                    )
                self._model = loaded
                self._is_native_booster = is_booster
            elif suffix in _NATIVE_SUFFIXES:
                self._model = lgb.Booster(model_file=str(path))
                self._is_native_booster = True
            else:
                raise ModelLoadError(
                    f"Unsupported LightGBM model file extension '{suffix}' for '{path}'. "
                    f"Supported: {sorted(_JOBLIB_SUFFIXES | _NATIVE_SUFFIXES)}."
                )
        except ModelLoadError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ModelLoadError(
                f"Failed to load LightGBM model from '{path}': {exc}"
            ) from exc

        self._model_path = path.resolve()
        logger.info(
            "Loaded LightGBM model '%s' (%s) from %s",
            self.model_name,
            type(self._model).__name__,
            self._model_path,
        )

    def predict(self, features: FeatureInput) -> np.ndarray:
        """Generate predictions using the loaded LightGBM estimator or Booster."""
        prepared = self._prepare_features(features)
        try:
            if self._is_native_booster:
                raw_out = np.asarray(self._model.predict(prepared), dtype=float)
                if self._task_type == "regression":
                    return raw_out
                if raw_out.ndim == 2 and raw_out.shape[1] >= 2:
                    return np.argmax(raw_out, axis=1)
                return (raw_out >= 0.5).astype(int)
            return np.asarray(self._model.predict(prepared))
        except Exception as exc:  # noqa: BLE001
            raise PredictionError(
                f"LightGBM prediction failed for model '{self.model_name}': {exc}"
            ) from exc

    def predict_proba(self, features: FeatureInput) -> np.ndarray:
        """Generate class probability predictions for classification LightGBM models."""
        self._ensure_loaded()
        if not self.supports_probabilities:
            raise UnsupportedCapabilityError(
                f"LightGBM model '{self.model_name}' (task_type={self._task_type}) "
                "does not support predict_proba()."
            )

        prepared = self._prepare_features(features)
        try:
            if self._is_native_booster:
                raw_out = np.asarray(self._model.predict(prepared), dtype=float)
                if raw_out.ndim == 1:
                    pos = np.clip(raw_out, 0.0, 1.0)
                    return np.column_stack([1.0 - pos, pos])
                return raw_out
            return np.asarray(self._model.predict_proba(prepared), dtype=float)
        except Exception as exc:  # noqa: BLE001
            raise PredictionError(
                f"LightGBM predict_proba failed for model '{self.model_name}': {exc}"
            ) from exc

    def get_metadata(self) -> dict[str, Any]:
        """Return descriptive metadata describing the loaded LightGBM model."""
        classes = getattr(self._model, "classes_", None) if self.is_loaded else None
        return {
            "adapter_type": self.adapter_type,
            "model_name": self.model_name,
            "is_loaded": self.is_loaded,
            "model_path": str(self._model_path) if self._model_path else None,
            "estimator_class": type(self._model).__name__ if self.is_loaded else None,
            "is_native_booster": self._is_native_booster,
            "task_type": self._task_type,
            "supports_probabilities": self.supports_probabilities,
            "n_expected_features": self.n_expected_features,
            "expected_features": self.expected_features,
            "classes": classes.tolist() if classes is not None else None,
        }
