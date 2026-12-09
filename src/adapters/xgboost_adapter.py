"""XGBoost model adapter implementation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Union

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from ..core.exceptions import (
    ModelLoadError,
    PredictionError,
    UnsupportedCapabilityError,
)
from ..core.logger import get_logger
from .base import BaseModelAdapter, FeatureInput

logger = get_logger("adapters.xgboost")

_NATIVE_SUFFIXES = {".json", ".ubj", ".model", ".xgb"}
_JOBLIB_SUFFIXES = {".joblib", ".pkl"}


class XGBoostModelAdapter(BaseModelAdapter):
    """Adapter for trained XGBoost models (Scikit-learn API or native Booster)."""

    adapter_type: str = "xgboost"

    def __init__(
        self,
        model_name: str = "xgboost_model",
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
        """Return True when the loaded XGBoost model exposes class probabilities."""
        if not self.is_loaded:
            return False
        if self._is_native_booster:
            return self._task_type == "classification"
        return callable(getattr(self._model, "predict_proba", None))

    @property
    def expected_features(self) -> Optional[list[str]]:
        """Return expected feature names if stored in the XGBoost model."""
        if not self.is_loaded:
            return None
        feature_names = getattr(self._model, "feature_names_in_", None)
        if feature_names is not None:
            return [str(name) for name in feature_names]
        if self._is_native_booster and self._model.feature_names is not None:
            return [str(name) for name in self._model.feature_names]
        return None

    @property
    def n_expected_features(self) -> Optional[int]:
        """Return expected feature count if recorded by the XGBoost model."""
        if not self.is_loaded:
            return None
        n_features = getattr(self._model, "n_features_in_", None)
        if n_features is not None:
            return int(n_features)
        if self._is_native_booster:
            return int(self._model.num_features())
        return None

    def load_model(self, model_path: Union[str, Path]) -> None:
        """Load an XGBoost model serialized via joblib or native XGBoost format."""
        path = Path(model_path)
        if not path.exists() or not path.is_file():
            raise ModelLoadError(f"XGBoost model file not found: {path}")

        suffix = path.suffix.lower()
        try:
            if suffix in _JOBLIB_SUFFIXES:
                loaded = joblib.load(path)
                is_booster = isinstance(loaded, xgb.Booster)
                if not is_booster and not callable(getattr(loaded, "predict", None)):
                    raise ModelLoadError(
                        f"Joblib artifact '{path}' ({type(loaded).__name__}) "
                        "is neither an XGBoost Booster nor a Scikit-learn compatible estimator."
                    )
                self._model = loaded
                self._is_native_booster = is_booster
            elif suffix in _NATIVE_SUFFIXES:
                self._load_native_model(path)
            else:
                raise ModelLoadError(
                    f"Unsupported XGBoost model file extension '{suffix}' for '{path}'. "
                    f"Supported: {sorted(_JOBLIB_SUFFIXES | _NATIVE_SUFFIXES)}."
                )
        except ModelLoadError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ModelLoadError(
                f"Failed to load XGBoost model from '{path}': {exc}"
            ) from exc

        self._model_path = path.resolve()
        logger.info(
            "Loaded XGBoost model '%s' (%s) from %s",
            self.model_name,
            type(self._model).__name__,
            self._model_path,
        )

    def _load_native_model(self, path: Path) -> None:
        """Load a native .json/.ubj XGBoost model as an sklearn wrapper or Booster."""
        wrapper: Union[xgb.XGBClassifier, xgb.XGBRegressor]
        if self._task_type == "classification":
            wrapper = xgb.XGBClassifier()
        else:
            wrapper = xgb.XGBRegressor()

        try:
            wrapper.load_model(path)
            # Check if scikit-learn wrapper metadata is actually populated.
            if self._task_type == "classification" and hasattr(wrapper, "classes_"):
                self._model = wrapper
                self._is_native_booster = False
                return
            if self._task_type == "regression" and hasattr(wrapper, "n_features_in_"):
                self._model = wrapper
                self._is_native_booster = False
                return
        except Exception:  # noqa: BLE001
            pass

        booster = xgb.Booster()
        booster.load_model(path)
        self._model = booster
        self._is_native_booster = True

    def predict(self, features: FeatureInput) -> np.ndarray:
        """Generate point predictions from the loaded XGBoost model."""
        prepared = self._prepare_features(features)
        try:
            if self._is_native_booster:
                dmatrix = self._to_dmatrix(prepared)
                raw_preds = np.asarray(self._model.predict(dmatrix))
                if self._task_type == "classification":
                    if raw_preds.ndim == 1:
                        return (raw_preds >= 0.5).astype(int)
                    return np.argmax(raw_preds, axis=1)
                return raw_preds
            return np.asarray(self._model.predict(prepared))
        except Exception as exc:  # noqa: BLE001
            raise PredictionError(
                f"XGBoost prediction failed for model '{self.model_name}': {exc}"
            ) from exc

    def predict_proba(self, features: FeatureInput) -> np.ndarray:
        """Generate class probability predictions for classification XGBoost models."""
        self._ensure_loaded()
        if not self.supports_probabilities:
            raise UnsupportedCapabilityError(
                f"XGBoost model '{self.model_name}' (task_type='{self._task_type}', "
                f"class={type(self._model).__name__}) does not support predict_proba()."
            )

        prepared = self._prepare_features(features)
        try:
            if self._is_native_booster:
                dmatrix = self._to_dmatrix(prepared)
                raw_preds = np.asarray(self._model.predict(dmatrix), dtype=float)
                if raw_preds.ndim == 1:
                    pos = np.clip(raw_preds, 0.0, 1.0)
                    return np.column_stack([1.0 - pos, pos])
                return raw_preds
            return np.asarray(self._model.predict_proba(prepared), dtype=float)
        except Exception as exc:  # noqa: BLE001
            raise PredictionError(
                f"XGBoost predict_proba failed for model '{self.model_name}': {exc}"
            ) from exc

    def get_metadata(self) -> dict[str, Any]:
        """Return metadata describing the loaded XGBoost model."""
        classes = getattr(self._model, "classes_", None) if self.is_loaded else None
        return {
            "adapter_type": self.adapter_type,
            "model_name": self.model_name,
            "task_type": self._task_type,
            "is_loaded": self.is_loaded,
            "is_native_booster": self._is_native_booster,
            "model_path": str(self._model_path) if self._model_path else None,
            "estimator_class": type(self._model).__name__ if self.is_loaded else None,
            "supports_probabilities": self.supports_probabilities,
            "n_expected_features": self.n_expected_features,
            "expected_features": self.expected_features,
            "classes": classes.tolist() if classes is not None else None,
        }

    @staticmethod
    def _to_dmatrix(prepared: FeatureInput) -> xgb.DMatrix:
        if isinstance(prepared, pd.DataFrame):
            return xgb.DMatrix(prepared, enable_categorical=True)
        return xgb.DMatrix(prepared)
