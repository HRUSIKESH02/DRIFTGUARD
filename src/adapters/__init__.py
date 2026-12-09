"""Model adapter abstractions and concrete implementations."""

from .base import BaseModelAdapter, FeatureInput
from .factory import create_adapter, list_registered_adapters, register_adapter
from .lightgbm_adapter import LightGBMModelAdapter
from .sklearn_adapter import SklearnModelAdapter
from .xgboost_adapter import XGBoostModelAdapter

__all__ = [
    "BaseModelAdapter",
    "FeatureInput",
    "LightGBMModelAdapter",
    "SklearnModelAdapter",
    "XGBoostModelAdapter",
    "create_adapter",
    "list_registered_adapters",
    "register_adapter",
]
