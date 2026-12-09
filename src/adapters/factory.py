"""Factory and registry for DriftGuard model adapters."""

from __future__ import annotations

from typing import Any, Callable

from ..core.exceptions import ModelAdapterError
from .base import BaseModelAdapter
from .lightgbm_adapter import LightGBMModelAdapter
from .sklearn_adapter import SklearnModelAdapter
from .xgboost_adapter import XGBoostModelAdapter

AdapterBuilder = Callable[..., BaseModelAdapter]

_ADAPTER_REGISTRY: dict[str, type[BaseModelAdapter]] = {
    "sklearn": SklearnModelAdapter,
    "scikit-learn": SklearnModelAdapter,
    "xgboost": XGBoostModelAdapter,
    "xgb": XGBoostModelAdapter,
    "lightgbm": LightGBMModelAdapter,
    "lgbm": LightGBMModelAdapter,
}


def register_adapter(adapter_type: str, adapter_cls: type[BaseModelAdapter]) -> None:
    """Register a custom model adapter class under a normalized type key."""
    key = adapter_type.strip().lower()
    if not key:
        raise ModelAdapterError("Adapter type key cannot be empty.")
    if not issubclass(adapter_cls, BaseModelAdapter):
        raise ModelAdapterError(
            f"Adapter class '{adapter_cls.__name__}' must inherit from BaseModelAdapter."
        )
    _ADAPTER_REGISTRY[key] = adapter_cls


def list_registered_adapters() -> list[str]:
    """Return sorted adapter type identifiers available in the registry."""
    return sorted(_ADAPTER_REGISTRY.keys())


def create_adapter(
    adapter_type: str,
    model_name: str = "model",
    **kwargs: Any,
) -> BaseModelAdapter:
    """Instantiate an adapter by type name without coupling callers to concrete classes."""
    key = adapter_type.strip().lower()
    adapter_cls = _ADAPTER_REGISTRY.get(key)
    if adapter_cls is None:
        raise ModelAdapterError(
            f"Unknown model adapter type '{adapter_type}'. "
            f"Available adapters: {list_registered_adapters()}."
        )
    return adapter_cls(model_name=model_name, **kwargs)
