"""Abstract data ingestion interface for DriftGuard."""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

from ..core.results import DatasetSchema, ValidationReport


class BaseDataIngestor(ABC):
    """Dataset-independent ingestion and schema validation contract."""

    @abstractmethod
    def get_schema(self) -> DatasetSchema:
        """Return the DatasetSchema enforced by this ingestor."""

    @abstractmethod
    def load(self) -> pd.DataFrame:
        """Load the dataset into a pandas DataFrame without fabricating data."""

    @abstractmethod
    def validate(self, df: pd.DataFrame) -> ValidationReport:
        """Validate a DataFrame against the dataset schema and quality rules."""

    def load_and_validate(self) -> tuple[pd.DataFrame, ValidationReport]:
        """Load the dataset and immediately run schema validation."""
        df = self.load()
        report = self.validate(df)
        return df, report
