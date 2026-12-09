"""Generic schema and data quality validator for ingested datasets."""

from __future__ import annotations

from typing import Optional

import pandas as pd

from ..core.exceptions import SchemaValidationError
from ..core.results import (
    DatasetSchema,
    FeatureDataType,
    FeatureSpec,
    ValidationIssue,
    ValidationReport,
)


class SchemaValidator:
    """Validates a pandas DataFrame against a declarative DatasetSchema."""

    def __init__(self, schema: DatasetSchema, strict: bool = True) -> None:
        self.schema = schema
        self.strict = strict

    def validate(self, df: pd.DataFrame) -> ValidationReport:
        """Validate columns, target variable, missing values, dtypes, and constraints."""
        if not isinstance(df, pd.DataFrame):
            raise SchemaValidationError(
                f"Expected pandas.DataFrame for validation, got {type(df).__name__}."
            )

        issues: list[ValidationIssue] = []
        missing_counts: dict[str, int] = {}
        missing_ratios: dict[str, float] = {}
        inferred_dtypes = {str(col): str(dtype) for col, dtype in df.dtypes.items()}
        row_count = int(len(df))
        column_count = int(len(df.columns))

        if df.empty:
            issues.append(
                ValidationIssue(
                    code="EMPTY_DATASET",
                    severity="error",
                    message="Dataset contains 0 rows.",
                )
            )

        spec_by_name = {spec.name: spec for spec in self.schema.features}

        # 1. Required columns check
        for spec in self.schema.features:
            if spec.required and spec.name not in df.columns:
                issues.append(
                    ValidationIssue(
                        code="MISSING_REQUIRED_COLUMN",
                        severity="error",
                        column=spec.name,
                        message=f"Required column '{spec.name}' is missing.",
                    )
                )

        # 2. Unexpected columns check
        unexpected = [str(col) for col in df.columns if col not in spec_by_name]
        if unexpected:
            severity = "warning" if self.schema.allow_extra_columns else "error"
            issues.append(
                ValidationIssue(
                    code="UNEXPECTED_COLUMNS",
                    severity=severity,
                    message=f"Unexpected columns present in dataset: {unexpected}.",
                    details={"columns": unexpected},
                )
            )

        # 3. Target variable presence check
        target_col = self.schema.target_column
        if target_col and target_col not in df.columns:
            target_spec = spec_by_name.get(target_col)
            if target_spec is None or target_spec.required:
                issues.append(
                    ValidationIssue(
                        code="MISSING_TARGET_COLUMN",
                        severity="error",
                        column=target_col,
                        message=f"Target column '{target_col}' is missing.",
                    )
                )

        # 4. ID column uniqueness check (when present)
        id_col = self.schema.id_column
        if id_col and id_col in df.columns and row_count > 0:
            duplicate_count = int(df[id_col].duplicated().sum())
            if duplicate_count > 0:
                issues.append(
                    ValidationIssue(
                        code="DUPLICATE_IDENTIFIERS",
                        severity="warning",
                        column=id_col,
                        message=(
                            f"Identifier column '{id_col}' has {duplicate_count} duplicate values."
                        ),
                        details={"duplicate_count": duplicate_count},
                    )
                )

        # 5. Per-column dtype, missingness, and domain checks
        for spec in self.schema.features:
            if spec.name not in df.columns:
                continue

            series = df[spec.name]
            effective_series, dtype_ok, dtype_issue = self._check_dtype_and_coerce(
                series=series, spec=spec
            )
            if dtype_issue is not None:
                issues.append(dtype_issue)

            null_count = int(effective_series.isna().sum())
            missing_counts[spec.name] = null_count
            missing_ratios[spec.name] = (
                float(null_count / row_count) if row_count > 0 else 0.0
            )

            if null_count > 0:
                if not spec.nullable:
                    issues.append(
                        ValidationIssue(
                            code="MISSING_VALUES_NOT_ALLOWED",
                            severity="error",
                            column=spec.name,
                            message=(
                                f"Column '{spec.name}' contains {null_count} missing values "
                                "but is marked non-nullable."
                            ),
                            details={"missing_count": null_count},
                        )
                    )
                else:
                    issues.append(
                        ValidationIssue(
                            code="MISSING_VALUES_DETECTED",
                            severity="warning",
                            column=spec.name,
                            message=(
                                f"Column '{spec.name}' contains {null_count} missing values "
                                f"({missing_ratios[spec.name]:.2%})."
                            ),
                            details={
                                "missing_count": null_count,
                                "missing_ratio": missing_ratios[spec.name],
                            },
                        )
                    )

            if dtype_ok:
                self._check_domain_constraints(
                    series=effective_series,
                    spec=spec,
                    is_target=(spec.name == target_col),
                    issues=issues,
                )

        is_valid = not any(issue.severity == "error" for issue in issues)
        report = ValidationReport(
            dataset_name=self.schema.name,
            is_valid=is_valid,
            row_count=row_count,
            column_count=column_count,
            missing_counts=missing_counts,
            missing_ratios=missing_ratios,
            inferred_dtypes=inferred_dtypes,
            issues=issues,
        )

        if self.strict and not report.is_valid:
            error_summary = "; ".join(issue.message for issue in report.errors)
            raise SchemaValidationError(
                f"Schema validation failed for '{self.schema.name}': {error_summary}"
            )

        return report

    def _check_dtype_and_coerce(
        self,
        series: pd.Series,
        spec: FeatureSpec,
    ) -> tuple[pd.Series, bool, Optional[ValidationIssue]]:
        """Verify column dtype compatibility and handle explicit numeric coercion."""
        if spec.dtype in {FeatureDataType.NUMERIC, FeatureDataType.FLOAT, FeatureDataType.INTEGER}:
            if pd.api.types.is_bool_dtype(series):
                return (
                    series,
                    False,
                    ValidationIssue(
                        code="INVALID_DTYPE",
                        severity="error",
                        column=spec.name,
                        message=(
                            f"Column '{spec.name}' has boolean dtype '{series.dtype}', "
                            f"expected {spec.dtype.value}."
                        ),
                    ),
                )

            if pd.api.types.is_numeric_dtype(series):
                if spec.dtype == FeatureDataType.INTEGER:
                    non_null = series.dropna()
                    if not non_null.empty and not bool((non_null % 1 == 0).all()):
                        return (
                            series,
                            False,
                            ValidationIssue(
                                code="INVALID_INTEGER_VALUES",
                                severity="error",
                                column=spec.name,
                                message=(
                                    f"Column '{spec.name}' contains non-integer values."
                                ),
                            ),
                        )
                return series, True, None

            if spec.coerce_numeric:
                cleaned = series.replace(r"^\s*$", pd.NA, regex=True)
                non_blank_mask = cleaned.notna()
                coerced = pd.to_numeric(cleaned, errors="coerce")
                failed_coercion = non_blank_mask & coerced.isna()
                if bool(failed_coercion.any()):
                    bad_count = int(failed_coercion.sum())
                    return (
                        coerced,
                        False,
                        ValidationIssue(
                            code="NUMERIC_COERCION_FAILED",
                            severity="error",
                            column=spec.name,
                            message=(
                                f"Column '{spec.name}' has {bad_count} non-blank values "
                                "that cannot be parsed as numeric."
                            ),
                            details={"invalid_count": bad_count},
                        ),
                    )
                return coerced, True, None

            return (
                series,
                False,
                ValidationIssue(
                    code="INVALID_DTYPE",
                    severity="error",
                    column=spec.name,
                    message=(
                        f"Column '{spec.name}' has dtype '{series.dtype}', "
                        f"expected {spec.dtype.value}."
                    ),
                ),
            )

        if spec.dtype in {FeatureDataType.CATEGORICAL, FeatureDataType.STRING}:
            is_string_or_cat = (
                pd.api.types.is_object_dtype(series)
                or pd.api.types.is_string_dtype(series)
                or isinstance(series.dtype, pd.CategoricalDtype)
            )
            if not is_string_or_cat:
                return (
                    series,
                    False,
                    ValidationIssue(
                        code="INVALID_DTYPE",
                        severity="error",
                        column=spec.name,
                        message=(
                            f"Column '{spec.name}' has dtype '{series.dtype}', "
                            f"expected {spec.dtype.value}."
                        ),
                    ),
                )
            return series, True, None

        if spec.dtype == FeatureDataType.BOOLEAN:
            if pd.api.types.is_bool_dtype(series):
                return series, True, None
            return (
                series,
                False,
                ValidationIssue(
                    code="INVALID_DTYPE",
                    severity="error",
                    column=spec.name,
                    message=(
                        f"Column '{spec.name}' has dtype '{series.dtype}', expected boolean."
                    ),
                ),
            )

        return series, True, None

    @staticmethod
    def _check_domain_constraints(
        series: pd.Series,
        spec: FeatureSpec,
        is_target: bool,
        issues: list[ValidationIssue],
    ) -> None:
        non_null = series.dropna()
        if non_null.empty:
            return

        if spec.allowed_values is not None:
            allowed_set = set(spec.allowed_values)
            observed = set(non_null.unique().tolist())
            unexpected_vals = sorted(
                [val for val in observed if val not in allowed_set],
                key=str,
            )
            if unexpected_vals:
                code = "INVALID_TARGET_VALUES" if is_target else "INVALID_CATEGORY_VALUES"
                issues.append(
                    ValidationIssue(
                        code=code,
                        severity="error",
                        column=spec.name,
                        message=(
                            f"Column '{spec.name}' contains unexpected values: "
                            f"{unexpected_vals}. Allowed: {list(spec.allowed_values)}."
                        ),
                        details={"unexpected_values": unexpected_vals},
                    )
                )

        if spec.min_value is not None and pd.api.types.is_numeric_dtype(non_null):
            below_min = int((non_null < spec.min_value).sum())
            if below_min > 0:
                issues.append(
                    ValidationIssue(
                        code="VALUE_BELOW_MINIMUM",
                        severity="error",
                        column=spec.name,
                        message=(
                            f"Column '{spec.name}' has {below_min} values below "
                            f"minimum {spec.min_value}."
                        ),
                        details={"violation_count": below_min, "min_value": spec.min_value},
                    )
                )

        if spec.max_value is not None and pd.api.types.is_numeric_dtype(non_null):
            above_max = int((non_null > spec.max_value).sum())
            if above_max > 0:
                issues.append(
                    ValidationIssue(
                        code="VALUE_ABOVE_MAXIMUM",
                        severity="error",
                        column=spec.name,
                        message=(
                            f"Column '{spec.name}' has {above_max} values above "
                            f"maximum {spec.max_value}."
                        ),
                        details={"violation_count": above_max, "max_value": spec.max_value},
                    )
                )
