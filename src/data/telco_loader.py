"""Loader and validator for the IBM Telco Customer Churn dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import pandas as pd

from ..core.exceptions import DatasetLoadError
from ..core.logger import get_logger
from ..core.results import (
    DatasetSchema,
    FeatureDataType,
    FeatureSpec,
    ValidationReport,
)
from .base import BaseDataIngestor
from .schema import SchemaValidator

logger = get_logger("data.telco_loader")

_YES_NO = ("Yes", "No")
_INTERNET_SUB_SERVICE = ("Yes", "No", "No internet service")


def build_telco_churn_schema(
    require_target: bool = True,
    allow_missing_total_charges: bool = True,
) -> DatasetSchema:
    """Construct the canonical schema for the IBM Telco Customer Churn dataset."""
    features = (
        FeatureSpec(
            name="customerID",
            dtype=FeatureDataType.STRING,
            required=True,
            nullable=False,
        ),
        FeatureSpec(
            name="gender",
            dtype=FeatureDataType.CATEGORICAL,
            required=True,
            nullable=False,
            allowed_values=("Female", "Male"),
        ),
        FeatureSpec(
            name="SeniorCitizen",
            dtype=FeatureDataType.INTEGER,
            required=True,
            nullable=False,
            allowed_values=(0, 1),
        ),
        FeatureSpec(
            name="Partner",
            dtype=FeatureDataType.CATEGORICAL,
            required=True,
            nullable=False,
            allowed_values=_YES_NO,
        ),
        FeatureSpec(
            name="Dependents",
            dtype=FeatureDataType.CATEGORICAL,
            required=True,
            nullable=False,
            allowed_values=_YES_NO,
        ),
        FeatureSpec(
            name="tenure",
            dtype=FeatureDataType.INTEGER,
            required=True,
            nullable=False,
            min_value=0,
        ),
        FeatureSpec(
            name="PhoneService",
            dtype=FeatureDataType.CATEGORICAL,
            required=True,
            nullable=False,
            allowed_values=_YES_NO,
        ),
        FeatureSpec(
            name="MultipleLines",
            dtype=FeatureDataType.CATEGORICAL,
            required=True,
            nullable=False,
            allowed_values=("Yes", "No", "No phone service"),
        ),
        FeatureSpec(
            name="InternetService",
            dtype=FeatureDataType.CATEGORICAL,
            required=True,
            nullable=False,
            allowed_values=("DSL", "Fiber optic", "No"),
        ),
        FeatureSpec(
            name="OnlineSecurity",
            dtype=FeatureDataType.CATEGORICAL,
            required=True,
            nullable=False,
            allowed_values=_INTERNET_SUB_SERVICE,
        ),
        FeatureSpec(
            name="OnlineBackup",
            dtype=FeatureDataType.CATEGORICAL,
            required=True,
            nullable=False,
            allowed_values=_INTERNET_SUB_SERVICE,
        ),
        FeatureSpec(
            name="DeviceProtection",
            dtype=FeatureDataType.CATEGORICAL,
            required=True,
            nullable=False,
            allowed_values=_INTERNET_SUB_SERVICE,
        ),
        FeatureSpec(
            name="TechSupport",
            dtype=FeatureDataType.CATEGORICAL,
            required=True,
            nullable=False,
            allowed_values=_INTERNET_SUB_SERVICE,
        ),
        FeatureSpec(
            name="StreamingTV",
            dtype=FeatureDataType.CATEGORICAL,
            required=True,
            nullable=False,
            allowed_values=_INTERNET_SUB_SERVICE,
        ),
        FeatureSpec(
            name="StreamingMovies",
            dtype=FeatureDataType.CATEGORICAL,
            required=True,
            nullable=False,
            allowed_values=_INTERNET_SUB_SERVICE,
        ),
        FeatureSpec(
            name="Contract",
            dtype=FeatureDataType.CATEGORICAL,
            required=True,
            nullable=False,
            allowed_values=("Month-to-month", "One year", "Two year"),
        ),
        FeatureSpec(
            name="PaperlessBilling",
            dtype=FeatureDataType.CATEGORICAL,
            required=True,
            nullable=False,
            allowed_values=_YES_NO,
        ),
        FeatureSpec(
            name="PaymentMethod",
            dtype=FeatureDataType.CATEGORICAL,
            required=True,
            nullable=False,
            allowed_values=(
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ),
        ),
        FeatureSpec(
            name="MonthlyCharges",
            dtype=FeatureDataType.NUMERIC,
            required=True,
            nullable=False,
            min_value=0.0,
        ),
        FeatureSpec(
            name="TotalCharges",
            dtype=FeatureDataType.NUMERIC,
            required=True,
            nullable=allow_missing_total_charges,
            min_value=0.0,
            coerce_numeric=True,
        ),
        FeatureSpec(
            name="Churn",
            dtype=FeatureDataType.CATEGORICAL,
            required=require_target,
            nullable=False,
            allowed_values=_YES_NO,
        ),
    )
    return DatasetSchema(
        name="ibm_telco_customer_churn",
        features=features,
        target_column="Churn" if require_target else None,
        id_column="customerID",
        allow_extra_columns=False,
    )


class TelcoChurnDataLoader(BaseDataIngestor):
    """Real dataset loader and schema validator for IBM Telco Customer Churn.

    This loader never fabricates or substitutes synthetic data when the dataset
    file is missing.
    """

    def __init__(
        self,
        file_path: Union[str, Path],
        strict_schema: bool = True,
        require_target: bool = True,
        allow_missing_total_charges: bool = True,
    ) -> None:
        self.file_path = Path(file_path)
        self.strict_schema = strict_schema
        self.require_target = require_target
        self.allow_missing_total_charges = allow_missing_total_charges
        self._schema = build_telco_churn_schema(
            require_target=require_target,
            allow_missing_total_charges=allow_missing_total_charges,
        )
        self._validator = SchemaValidator(schema=self._schema, strict=strict_schema)

    def get_schema(self) -> DatasetSchema:
        """Return the IBM Telco Customer Churn schema."""
        return self._schema

    def load(self) -> pd.DataFrame:
        """Load the IBM Telco Customer Churn CSV file from disk."""
        if not self.file_path.exists():
            raise DatasetLoadError(
                f"IBM Telco Customer Churn dataset not found at '{self.file_path}'. "
                "Please place the real 'WA_Fn-UseC_-Telco-Customer-Churn.csv' file "
                "in the configured directory before running ingestion."
            )
        if not self.file_path.is_file():
            raise DatasetLoadError(
                f"Configured dataset path is not a file: '{self.file_path}'."
            )

        try:
            df = pd.read_csv(self.file_path)
        except pd.errors.EmptyDataError as exc:
            raise DatasetLoadError(
                f"Dataset file '{self.file_path}' is empty."
            ) from exc
        except Exception as exc:  # noqa: BLE001
            raise DatasetLoadError(
                f"Failed to read CSV file '{self.file_path}': {exc}"
            ) from exc

        logger.info(
            "Loaded Telco dataset from %s (%d rows, %d columns)",
            self.file_path,
            len(df),
            len(df.columns),
        )
        return df

    def validate(self, df: pd.DataFrame) -> ValidationReport:
        """Validate the loaded Telco DataFrame against schema and quality checks."""
        report = self._validator.validate(df)
        logger.info(
            "Validated Telco dataset '%s': valid=%s, rows=%d, cols=%d, errors=%d, warnings=%d",
            report.dataset_name,
            report.is_valid,
            report.row_count,
            report.column_count,
            len(report.errors),
            len(report.warnings),
        )
        return report

    def normalize_total_charges(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a copy with TotalCharges parsed to numeric float (blanks become NaN)."""
        if "TotalCharges" not in df.columns:
            return df.copy()
        normalized = df.copy()
        normalized["TotalCharges"] = pd.to_numeric(
            normalized["TotalCharges"].replace(r"^\s*$", pd.NA, regex=True),
            errors="coerce",
        )
        return normalized

    def split_features_target(
        self,
        df: pd.DataFrame,
        drop_id: bool = True,
        encode_target: bool = False,
    ) -> tuple[pd.DataFrame, Optional[pd.Series]]:
        """Separate feature columns and optional target series without modifying input df."""
        feature_cols = [
            col for col in self._schema.feature_columns if col in df.columns
        ]
        if not drop_id and self._schema.id_column and self._schema.id_column in df.columns:
            feature_cols = [self._schema.id_column, *feature_cols]

        features = df[feature_cols].copy()
        target_col = self._schema.target_column
        if not target_col or target_col not in df.columns:
            return features, None

        target = df[target_col].copy()
        if encode_target:
            target = target.map({"No": 0, "Yes": 1})
        return features, target
