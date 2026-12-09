"""Custom exception hierarchy for DriftGuard."""


class DriftGuardError(Exception):
    """Base exception for all DriftGuard framework errors."""


class ConfigurationError(DriftGuardError):
    """Raised when configuration loading or validation fails."""


class DatasetLoadError(DriftGuardError):
    """Raised when a dataset cannot be located, read, or parsed."""


class SchemaValidationError(DriftGuardError):
    """Raised when dataset schema validation fails in strict mode."""


class ModelAdapterError(DriftGuardError):
    """Base exception for model adapter errors."""


class ModelLoadError(ModelAdapterError):
    """Raised when loading a serialized model artifact fails."""


class PredictionError(ModelAdapterError):
    """Raised when generating model predictions fails or inputs are invalid."""


class UnsupportedCapabilityError(ModelAdapterError):
    """Raised when an adapter/model does not support a requested operation."""


class StreamingError(DriftGuardError):
    """Raised when streaming ingestion or processing encounters an unrecoverable error."""
