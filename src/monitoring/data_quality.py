"""Independent schema-driven data quality monitor for DriftGuard."""

from __future__ import annotations

from typing import Any, Optional

import pandas as pd

from ..core.exceptions import DriftGuardError
from ..core.logger import get_logger
from ..core.results import DatasetSchema, FeatureDataType, SeverityLevel, SignalType
from ..data.schema import SchemaValidator
from .base import BaseMonitorDetector, DetectorReport, SignalCheckResult, make_batch_id

logger = get_logger("monitoring.data_quality")

_SEVERITY_ORDER = {
    SeverityLevel.NONE: 0,
    SeverityLevel.INFO: 1,
    SeverityLevel.LOW: 2,
    SeverityLevel.MEDIUM: 3,
    SeverityLevel.HIGH: 4,
    SeverityLevel.CRITICAL: 5,
}


class DataQualityMonitor(BaseMonitorDetector):
    """Schema-driven monitor for missingness, invalid values, categories, and ranges.

    Reuses SchemaValidator in non-strict mode to capture all structural/domain issues
    while additionally counting per-cell invalid rates and numeric range violations even
    when mixed invalid values force a column into object dtype.
    """

    detector_name: str = "data_quality_monitor"
    signal_type: SignalType = SignalType.DATA_QUALITY

    def __init__(
        self,
        schema: DatasetSchema,
        missing_rate_threshold: float = 0.05,
        invalid_rate_threshold: float = 0.05,
        min_sample_size: int = 30,
    ) -> None:
        if not isinstance(schema, DatasetSchema):
            raise TypeError(
                f"DataQualityMonitor requires a DatasetSchema, got {type(schema).__name__}."
            )
        self.schema = schema
        self.missing_rate_threshold = float(missing_rate_threshold)
        self.invalid_rate_threshold = float(invalid_rate_threshold)
        self.min_sample_size = int(min_sample_size)

        if not (0.0 < self.missing_rate_threshold <= 1.0):
            raise ValueError("missing_rate_threshold must be within (0.0, 1.0].")
        if not (0.0 < self.invalid_rate_threshold <= 1.0):
            raise ValueError("invalid_rate_threshold must be within (0.0, 1.0].")
        if self.min_sample_size < 1:
            raise ValueError("min_sample_size must be at least 1.")

        self._validator = SchemaValidator(schema=self.schema, strict=False)

    def detect(
        self,
        incoming_data: pd.DataFrame,
        batch_id: Optional[str] = None,
    ) -> DetectorReport:
        """Inspect incoming DataFrame for schema violations, missingness, and invalid values."""
        if not isinstance(incoming_data, pd.DataFrame):
            raise DriftGuardError(
                f"DataQualityMonitor expected pandas.DataFrame, got {type(incoming_data).__name__}."
            )

        resolved_batch_id = batch_id or make_batch_id("data-quality")
        row_count = int(len(incoming_data))

        if row_count == 0:
            return DetectorReport(
                detector_name=self.detector_name,
                signal_type=self.signal_type,
                batch_id=resolved_batch_id,
                detected=False,
                status="insufficient_samples",
                sample_size=0,
                configured_threshold=self.missing_rate_threshold,
                summary_score=0.0,
                severity=SeverityLevel.NONE,
                explanation="Incoming batch contains 0 rows; data quality evaluation skipped.",
            )

        validation_report = self._validator.validate(incoming_data)
        small_sample = row_count < self.min_sample_size

        schema_errors = [
            issue
            for issue in validation_report.errors
            if issue.code
            in {
                "EMPTY_DATASET",
                "MISSING_REQUIRED_COLUMN",
                "UNEXPECTED_COLUMNS",
                "MISSING_TARGET_COLUMN",
            }
        ]
        dtype_or_coercion_errors = [
            issue
            for issue in validation_report.errors
            if issue.code in {"INVALID_DTYPE", "INVALID_INTEGER_VALUES", "NUMERIC_COERCION_FAILED"}
        ]
        non_nullable_missing_errors = [
            issue
            for issue in validation_report.errors
            if issue.code == "MISSING_VALUES_NOT_ALLOWED"
        ]

        # Compute detailed per-column unexpected categories and range violations even if dtype=object
        unexpected_category_details, unexpected_category_total = (
            self._audit_categorical_domains(incoming_data)
        )
        range_violation_details, range_violation_total, coercion_failure_total = (
            self._audit_numeric_values_and_ranges(incoming_data)
        )

        # Missing value metrics across columns present in incoming_data
        max_missing_col: Optional[str] = None
        max_missing_ratio = 0.0
        for col, ratio in validation_report.missing_ratios.items():
            if ratio > max_missing_ratio:
                max_missing_ratio = float(ratio)
                max_missing_col = col

        total_evaluated_cells = max(1, row_count * max(1, len(validation_report.missing_counts)))
        overall_missing_rate = float(
            sum(validation_report.missing_counts.values()) / total_evaluated_cells
        )

        total_invalid_values = (
            sum(int(issue.details.get("missing_count", 0)) for issue in non_nullable_missing_errors)
            + unexpected_category_total
            + range_violation_total
            + coercion_failure_total
        )
        invalid_value_rate = float(total_invalid_values / total_evaluated_cells)

        # Build structured checks
        schema_check = self._build_schema_check(
            row_count=row_count,
            schema_errors=schema_errors,
            dtype_errors=dtype_or_coercion_errors,
        )
        missing_check = self._build_missing_check(
            row_count=row_count,
            overall_missing_rate=overall_missing_rate,
            max_missing_ratio=max_missing_ratio,
            max_missing_col=max_missing_col,
            non_nullable_errors=non_nullable_missing_errors,
            missing_counts=validation_report.missing_counts,
            small_sample=small_sample,
        )
        category_check = self._build_category_check(
            row_count=row_count,
            unexpected_total=unexpected_category_total,
            unexpected_details=unexpected_category_details,
        )
        range_check = self._build_range_check(
            row_count=row_count,
            range_total=range_violation_total,
            range_details=range_violation_details,
        )
        invalid_check = self._build_invalid_rate_check(
            row_count=row_count,
            total_invalid_values=total_invalid_values,
            invalid_value_rate=invalid_value_rate,
            coercion_failure_total=coercion_failure_total,
            small_sample=small_sample,
        )

        checks = [schema_check, missing_check, category_check, range_check, invalid_check]
        detected = any(chk.detected for chk in checks)

        max_severity = SeverityLevel.NONE
        for chk in checks:
            if _SEVERITY_ORDER[chk.severity] > _SEVERITY_ORDER[max_severity]:
                max_severity = chk.severity

        summary_score = float(max(max_missing_ratio, invalid_value_rate))
        if schema_errors and summary_score == 0.0:
            summary_score = 1.0

        if detected:
            failed_checks = [c.signal_name for c in checks if c.detected]
            overall_status = "detected"
            explanation = (
                f"Data quality issues detected on {', '.join(failed_checks)} "
                f"(rows={row_count}, max_missing_rate={max_missing_ratio:.2%}, "
                f"invalid_cell_rate={invalid_value_rate:.2%})."
            )
        elif small_sample:
            overall_status = "insufficient_samples"
            explanation = (
                f"No hard schema violations in small batch (rows={row_count} < "
                f"min_sample_size={self.min_sample_size}); rate-based quality inference deferred."
            )
        else:
            overall_status = "ok"
            explanation = (
                f"Data quality passed across {row_count} rows "
                f"(missing_rate={overall_missing_rate:.2%}, invalid_rate={invalid_value_rate:.2%})."
            )

        return DetectorReport(
            detector_name=self.detector_name,
            signal_type=self.signal_type,
            batch_id=resolved_batch_id,
            detected=detected,
            status=overall_status,
            sample_size=row_count,
            configured_threshold=self.missing_rate_threshold,
            practical_threshold=self.invalid_rate_threshold,
            summary_score=summary_score,
            severity=max_severity,
            explanation=explanation,
            checks=checks,
            metadata={
                "small_sample_warning": small_sample,
                "schema_is_valid": validation_report.is_valid,
                "error_issue_count": len(validation_report.errors),
                "warning_issue_count": len(validation_report.warnings),
                "overall_missing_rate": overall_missing_rate,
                "max_missing_column": max_missing_col,
                "max_missing_ratio": max_missing_ratio,
                "total_invalid_values": total_invalid_values,
                "invalid_value_rate": invalid_value_rate,
            },
        )

    def _audit_categorical_domains(
        self,
        df: pd.DataFrame,
    ) -> tuple[dict[str, list[Any]], int]:
        """Count unexpected category values across columns defining allowed_values."""
        details: dict[str, list[Any]] = {}
        total_violations = 0
        for spec in self.schema.features:
            if spec.allowed_values is None or spec.name not in df.columns:
                continue
            allowed = set(spec.allowed_values)
            non_null = df[spec.name].dropna()
            bad_mask = ~non_null.isin(allowed)
            bad_count = int(bad_mask.sum())
            if bad_count > 0:
                total_violations += bad_count
                bad_vals = sorted(non_null[bad_mask].unique().tolist(), key=str)
                details[spec.name] = [str(v) for v in bad_vals]
        return details, total_violations

    def _audit_numeric_values_and_ranges(
        self,
        df: pd.DataFrame,
    ) -> tuple[dict[str, dict[str, Any]], int, int]:
        """Audit non-numeric entries and min/max range violations on numerical columns."""
        range_details: dict[str, dict[str, Any]] = {}
        total_range_violations = 0
        total_coercion_failures = 0

        for spec in self.schema.features:
            if spec.name not in df.columns:
                continue
            if spec.dtype not in {
                FeatureDataType.NUMERIC,
                FeatureDataType.INTEGER,
                FeatureDataType.FLOAT,
            }:
                continue

            series = df[spec.name]
            cleaned = (
                series.replace(r"^\s*$", pd.NA, regex=True)
                if spec.coerce_numeric or pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)
                else series
            )
            non_null_mask = cleaned.notna()
            coerced = pd.to_numeric(cleaned, errors="coerce")
            failed_numeric = non_null_mask & coerced.isna()
            bad_parse_count = int(failed_numeric.sum())
            if bad_parse_count > 0:
                total_coercion_failures += bad_parse_count
            elif spec.dtype == FeatureDataType.INTEGER:
                valid_nums = coerced.dropna()
                if not valid_nums.empty:
                    non_int = int((valid_nums % 1 != 0).sum())
                    total_coercion_failures += non_int

            valid_nums = coerced.dropna()
            if valid_nums.empty:
                continue

            below_min = int((valid_nums < spec.min_value).sum()) if spec.min_value is not None else 0
            above_max = int((valid_nums > spec.max_value).sum()) if spec.max_value is not None else 0
            col_violations = below_min + above_max
            if col_violations > 0:
                total_range_violations += col_violations
                range_details[spec.name] = {
                    "below_min_count": below_min,
                    "above_max_count": above_max,
                    "min_allowed": spec.min_value,
                    "max_allowed": spec.max_value,
                    "observed_min": float(valid_nums.min()),
                    "observed_max": float(valid_nums.max()),
                }

        return range_details, total_range_violations, total_coercion_failures

    def _build_schema_check(
        self,
        row_count: int,
        schema_errors: list[Any],
        dtype_errors: list[Any],
    ) -> SignalCheckResult:
        violation_count = len(schema_errors) + len(dtype_errors)
        detected = violation_count > 0
        severity = SeverityLevel.HIGH if schema_errors else (
            SeverityLevel.MEDIUM if dtype_errors else SeverityLevel.NONE
        )
        explanation = (
            f"Schema compliance failed with {violation_count} structural/dtype issue(s): "
            + "; ".join(issue.message for issue in (schema_errors + dtype_errors)[:3])
            if detected
            else "All required schema columns and dtypes conform to contract."
        )
        return SignalCheckResult(
            detector_name=self.detector_name,
            signal_name="schema_compliance",
            statistical_method="schema_validator",
            test_statistic=float(violation_count),
            effect_size=float(violation_count),
            configured_threshold=0.0,
            sample_size=row_count,
            practically_significant=detected,
            detected=detected,
            status="detected" if detected else "ok",
            severity=severity,
            explanation=explanation,
            metadata={
                "structural_errors": [issue.to_dict() for issue in schema_errors],
                "dtype_errors": [issue.to_dict() for issue in dtype_errors],
            },
        )

    def _build_missing_check(
        self,
        row_count: int,
        overall_missing_rate: float,
        max_missing_ratio: float,
        max_missing_col: Optional[str],
        non_nullable_errors: list[Any],
        missing_counts: dict[str, int],
        small_sample: bool,
    ) -> SignalCheckResult:
        has_non_nullable_missing = len(non_nullable_errors) > 0
        rate_breach = (not small_sample) and (max_missing_ratio > self.missing_rate_threshold)
        detected = has_non_nullable_missing or rate_breach

        if has_non_nullable_missing:
            severity = SeverityLevel.HIGH
            status = "detected"
            explanation = (
                f"Non-nullable column(s) contain missing values: "
                + "; ".join(issue.message for issue in non_nullable_errors[:3])
            )
        elif rate_breach:
            severity = SeverityLevel.MEDIUM
            status = "detected"
            explanation = (
                f"Missing rate on '{max_missing_col}' reached {max_missing_ratio:.2%}, "
                f"exceeding threshold {self.missing_rate_threshold:.2%}."
            )
        elif small_sample:
            severity = SeverityLevel.NONE
            status = "insufficient_samples"
            explanation = (
                f"Small batch size ({row_count} < {self.min_sample_size}); "
                "no non-nullable missingness, rate threshold deferred."
            )
        else:
            severity = SeverityLevel.NONE
            status = "ok"
            explanation = (
                f"Missing value rate within limits (overall={overall_missing_rate:.2%}, "
                f"max_column={max_missing_ratio:.2%})."
            )

        return SignalCheckResult(
            detector_name=self.detector_name,
            signal_name="missing_values",
            statistical_method="missing_rate_audit",
            test_statistic=max_missing_ratio,
            effect_size=max_missing_ratio,
            configured_threshold=self.missing_rate_threshold,
            sample_size=row_count,
            practically_significant=detected,
            detected=detected,
            status=status,
            severity=severity,
            explanation=explanation,
            metadata={
                "overall_missing_rate": overall_missing_rate,
                "max_missing_column": max_missing_col,
                "nonzero_missing_counts": {
                    col: cnt for col, cnt in missing_counts.items() if cnt > 0
                },
            },
        )

    def _build_category_check(
        self,
        row_count: int,
        unexpected_total: int,
        unexpected_details: dict[str, list[Any]],
    ) -> SignalCheckResult:
        detected = unexpected_total > 0
        rate = float(unexpected_total / max(1, row_count))
        severity = SeverityLevel.HIGH if rate >= self.invalid_rate_threshold else (
            SeverityLevel.MEDIUM if detected else SeverityLevel.NONE
        )
        explanation = (
            f"Detected {unexpected_total} unexpected category value(s) across columns "
            f"{list(unexpected_details.keys())}."
            if detected
            else "All categorical values belong to configured allowed sets."
        )
        return SignalCheckResult(
            detector_name=self.detector_name,
            signal_name="unexpected_categories",
            statistical_method="categorical_domain_check",
            test_statistic=float(unexpected_total),
            effect_size=rate,
            configured_threshold=0.0,
            sample_size=row_count,
            practically_significant=detected,
            detected=detected,
            status="detected" if detected else "ok",
            severity=severity,
            explanation=explanation,
            metadata={"unexpected_values_by_column": unexpected_details},
        )

    def _build_range_check(
        self,
        row_count: int,
        range_total: int,
        range_details: dict[str, dict[str, Any]],
    ) -> SignalCheckResult:
        detected = range_total > 0
        rate = float(range_total / max(1, row_count))
        severity = SeverityLevel.HIGH if rate >= self.invalid_rate_threshold else (
            SeverityLevel.MEDIUM if detected else SeverityLevel.NONE
        )
        explanation = (
            f"Detected {range_total} numeric value(s) outside configured bounds across "
            f"{list(range_details.keys())}."
            if detected
            else "All numerical values fall within configured bounds."
        )
        return SignalCheckResult(
            detector_name=self.detector_name,
            signal_name="numeric_range_violations",
            statistical_method="numeric_range_check",
            test_statistic=float(range_total),
            effect_size=rate,
            configured_threshold=0.0,
            sample_size=row_count,
            practically_significant=detected,
            detected=detected,
            status="detected" if detected else "ok",
            severity=severity,
            explanation=explanation,
            metadata={"range_violations_by_column": range_details},
        )

    def _build_invalid_rate_check(
        self,
        row_count: int,
        total_invalid_values: int,
        invalid_value_rate: float,
        coercion_failure_total: int,
        small_sample: bool,
    ) -> SignalCheckResult:
        detected = total_invalid_values > 0 and (
            not small_sample or coercion_failure_total > 0 or invalid_value_rate > 0.0
        )
        # Keep operational severity calibrated against invalid_rate_threshold.
        if invalid_value_rate >= self.invalid_rate_threshold:
            severity = SeverityLevel.HIGH
            status = "detected"
        elif detected:
            severity = SeverityLevel.MEDIUM
            status = "detected"
        elif small_sample:
            severity = SeverityLevel.NONE
            status = "insufficient_samples"
        else:
            severity = SeverityLevel.NONE
            status = "ok"

        explanation = (
            f"Detected {total_invalid_values} invalid value(s) across batch "
            f"(cell error rate={invalid_value_rate:.2%}, coercion_failures={coercion_failure_total})."
            if detected
            else (
                f"Small batch size ({row_count} < {self.min_sample_size}); 0 invalid values detected."
                if small_sample
                else "No invalid cell values detected."
            )
        )
        return SignalCheckResult(
            detector_name=self.detector_name,
            signal_name="invalid_values",
            statistical_method="aggregate_invalid_cell_audit",
            test_statistic=float(total_invalid_values),
            effect_size=invalid_value_rate,
            configured_threshold=self.invalid_rate_threshold,
            sample_size=row_count,
            practically_significant=detected,
            detected=detected,
            status=status,
            severity=severity,
            explanation=explanation,
            metadata={"coercion_failure_count": coercion_failure_total},
        )
