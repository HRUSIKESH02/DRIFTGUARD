"""Reusable preprocessing pipelines and Telco cleaning helpers."""

from __future__ import annotations

from typing import Optional

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ..core.exceptions import SchemaValidationError
from ..core.logger import get_logger
from ..core.results import DatasetSchema, FeatureDataType

logger = get_logger("training.preprocessing")

_TARGET_MAPPING = {"No": 0, "Yes": 1}


def clean_telco_dataframe(
    df: pd.DataFrame,
    total_charges_column: str = "TotalCharges",
) -> pd.DataFrame:
    """Return a copy of the Telco DataFrame with TotalCharges parsed as float64.

    Blank or whitespace-only strings in TotalCharges are converted to NaN so that
    training-fit imputers handle missing values without data leakage.
    """
    cleaned = df.copy()
    if total_charges_column in cleaned.columns:
        raw_series = cleaned[total_charges_column].replace(r"^\s*$", pd.NA, regex=True)
        coerced = pd.to_numeric(raw_series, errors="coerce")
        non_blank_failed = raw_series.notna() & coerced.isna()
        if bool(non_blank_failed.any()):
            bad_count = int(non_blank_failed.sum())
            raise SchemaValidationError(
                f"Column '{total_charges_column}' contains {bad_count} non-blank "
                "values that cannot be parsed as numeric."
            )
        missing_count = int(coerced.isna().sum())
        if missing_count > 0:
            logger.info(
                "Converted %d blank/missing entries in '%s' to NaN for train-fit imputation.",
                missing_count,
                total_charges_column,
            )
        cleaned[total_charges_column] = coerced.astype(float)
    return cleaned


def prepare_telco_features_and_target(
    df: pd.DataFrame,
    target_column: str = "Churn",
    id_column: Optional[str] = "customerID",
) -> tuple[pd.DataFrame, pd.Series]:
    """Clean Telco data, remove customerID, and return model features and binary target."""
    if target_column not in df.columns:
        raise SchemaValidationError(f"Target column '{target_column}' is missing.")

    cleaned = clean_telco_dataframe(df)
    raw_target = cleaned[target_column]
    encoded_target = raw_target.map(_TARGET_MAPPING)
    if bool(encoded_target.isna().any()):
        invalid_vals = sorted(
            raw_target[encoded_target.isna()].dropna().unique().tolist(),
            key=str,
        )
        raise SchemaValidationError(
            f"Target column '{target_column}' contains unmapped or missing values: "
            f"{invalid_vals}. Expected 'Yes' or 'No'."
        )

    drop_cols = [col for col in (target_column, id_column) if col and col in cleaned.columns]
    features = cleaned.drop(columns=drop_cols)
    target = encoded_target.astype(int)
    target.name = target_column
    return features, target


def infer_feature_groups(
    features: pd.DataFrame,
    schema: Optional[DatasetSchema] = None,
) -> tuple[list[str], list[str]]:
    """Separate numeric and categorical feature names from schema or DataFrame dtypes."""
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []

    if schema is not None:
        spec_by_name = {spec.name: spec for spec in schema.features}
        for col in features.columns:
            spec = spec_by_name.get(col)
            if spec is not None:
                if spec.dtype in {
                    FeatureDataType.NUMERIC,
                    FeatureDataType.INTEGER,
                    FeatureDataType.FLOAT,
                }:
                    numeric_cols.append(col)
                else:
                    categorical_cols.append(col)
                continue
            if pd.api.types.is_numeric_dtype(features[col]) and not pd.api.types.is_bool_dtype(
                features[col]
            ):
                numeric_cols.append(col)
            else:
                categorical_cols.append(col)
        return numeric_cols, categorical_cols

    for col in features.columns:
        series = features[col]
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            numeric_cols.append(str(col))
        else:
            categorical_cols.append(str(col))
    return numeric_cols, categorical_cols


def build_feature_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Build an unfitted ColumnTransformer with numerical and categorical pipelines.

    Numerical pipeline: median imputation (+ optional standard scaling for linear models).
    Categorical pipeline: most-frequent imputation + safe one-hot encoding (avoids
    introducing artificial ordinal relationships in nominal categorical features).
    """
    if not numeric_features and not categorical_features:
        raise ValueError("At least one numeric or categorical feature is required.")

    transformers: list[tuple[str, Pipeline, list[str]]] = []

    if numeric_features:
        num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
        if scale_numeric:
            num_steps.append(("scaler", StandardScaler()))
        numeric_pipeline = Pipeline(steps=num_steps)
        transformers.append(("num", numeric_pipeline, list(numeric_features)))

    if categorical_features:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
            ]
        )
        transformers.append(("cat", categorical_pipeline, list(categorical_features)))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True,
    )


def build_model_preprocessor(
    model_name: str,
    numeric_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:
    """Select appropriate leak-free preprocessing tailored to each model family.

    - Linear models (`logistic_regression`): scaled numeric features + one-hot categoricals.
    - Tree & gradient-boosted models (`decision_tree`, `random_forest`, `xgboost`,
      `lightgbm`): unscaled numeric features (preserving natural feature thresholds) +
      one-hot nominal categoricals (no artificial ordinal ordering).
    """
    normalized = model_name.strip().lower()
    linear_models = {"logistic_regression", "logistic", "linear", "ridge"}
    scale_numeric = normalized in linear_models
    return build_feature_preprocessor(
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        scale_numeric=scale_numeric,
    )
