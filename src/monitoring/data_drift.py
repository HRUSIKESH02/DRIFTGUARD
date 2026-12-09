"""Independent feature data drift detector for DriftGuard."""

from __future__ import annotations

from typing import Optional, Sequence

import pandas as pd

from ..core.exceptions import DriftGuardError
from ..core.logger import get_logger
from ..core.results import DatasetSchema, FeatureDataType, SeverityLevel, SignalType
from .base import BaseMonitorDetector, DetectorReport, SignalCheckResult, make_batch_id
from .stats import run_chi2_drift_check, run_ks_drift_check

logger = get_logger("monitoring.data_drift")

_SEVERITY_ORDER = {
    SeverityLevel.NONE: 0,
    SeverityLevel.INFO: 1,
    SeverityLevel.LOW: 2,
    SeverityLevel.MEDIUM: 3,
    SeverityLevel.HIGH: 4,
    SeverityLevel.CRITICAL: 5,
}


class DataDriftDetector(BaseMonitorDetector):
    """Dataset-agnostic feature distribution drift detector.

    Compares a reference DataFrame against an incoming batch using:
    - Two-sample Kolmogorov-Smirnov test for numerical features.
    - Chi-square test of homogeneity (with Cramer's V and TVD) for categorical features.

    Feature lists can be driven dynamically by DatasetSchema, explicit feature lists,
    or automatic dtype inference from the reference DataFrame.
    """

    detector_name: str = "data_drift_detector"
    signal_type: SignalType = SignalType.DATA_DRIFT

    def __init__(
        self,
        reference_data: Optional[pd.DataFrame] = None,
        schema: Optional[DatasetSchema] = None,
        numeric_features: Optional[Sequence[str]] = None,
        categorical_features: Optional[Sequence[str]] = None,
        ignore_columns: Optional[Sequence[str]] = None,
        p_value_threshold: float = 0.05,
        practical_threshold: float = 0.10,
        min_sample_size: int = 30,
        min_drifted_features: int = 1,
        require_practical_significance: bool = True,
        psi_threshold: float = 0.25,
    ) -> None:
        self.schema = schema
        self.p_value_threshold = float(p_value_threshold)
        self.practical_threshold = float(practical_threshold)
        self.psi_threshold = float(psi_threshold)
        self.min_sample_size = int(min_sample_size)
        self.min_drifted_features = int(min_drifted_features)
        self.require_practical_significance = bool(require_practical_significance)

        if not (0.0 < self.p_value_threshold <= 1.0):
            raise ValueError("p_value_threshold must be within (0.0, 1.0].")
        if not (0.0 <= self.practical_threshold <= 1.0):
            raise ValueError("practical_threshold must be within [0.0, 1.0].")
        if self.min_sample_size < 1:
            raise ValueError("min_sample_size must be at least 1.")
        if self.min_drifted_features < 1:
            raise ValueError("min_drifted_features must be at least 1.")

        ignored = set(ignore_columns or ())
        if schema is not None:
            if schema.id_column:
                ignored.add(schema.id_column)
            if schema.target_column:
                ignored.add(schema.target_column)
        self.ignore_columns = ignored

        self._explicit_numeric = list(numeric_features) if numeric_features is not None else None
        self._explicit_categorical = (
            list(categorical_features) if categorical_features is not None else None
        )
        self.numeric_features: list[str] = []
        self.categorical_features: list[str] = []
        self._reference_df: Optional[pd.DataFrame] = None

        if reference_data is not None:
            self.fit(reference_data)

    def fit(self, reference_data: pd.DataFrame) -> "DataDriftDetector":
        """Register baseline reference distributions without modifying caller data."""
        if not isinstance(reference_data, pd.DataFrame) or reference_data.empty:
            raise DriftGuardError("DataDriftDetector requires a non-empty reference DataFrame.")

        self._reference_df = reference_data.copy()
        self.numeric_features, self.categorical_features = self._resolve_feature_types(
            self._reference_df
        )
        logger.info(
            "Fitted DataDriftDetector on %d reference rows (%d numeric, %d categorical features).",
            len(self._reference_df),
            len(self.numeric_features),
            len(self.categorical_features),
        )
        return self

    def detect(
        self,
        incoming_data: pd.DataFrame,
        batch_id: Optional[str] = None,
    ) -> DetectorReport:
        """Compare incoming feature distributions against fitted reference baseline."""
        if self._reference_df is None:
            raise DriftGuardError("DataDriftDetector must be fitted with reference_data first.")
        if not isinstance(incoming_data, pd.DataFrame):
            raise DriftGuardError(
                f"DataDriftDetector expected pandas.DataFrame, got {type(incoming_data).__name__}."
            )

        resolved_batch_id = batch_id or make_batch_id("data-drift")
        inc_n = int(len(incoming_data))
        ref_n = int(len(self._reference_df))

        if inc_n == 0:
            return DetectorReport(
                detector_name=self.detector_name,
                signal_type=self.signal_type,
                batch_id=resolved_batch_id,
                detected=False,
                status="insufficient_samples",
                sample_size=0,
                reference_sample_size=ref_n,
                configured_threshold=self.p_value_threshold,
                practical_threshold=self.practical_threshold,
                summary_score=0.0,
                severity=SeverityLevel.NONE,
                explanation="Incoming batch contains 0 rows; data drift check skipped.",
            )

        checks: list[SignalCheckResult] = []

        for col in self.numeric_features:
            if col not in incoming_data.columns:
                checks.append(
                    SignalCheckResult(
                        detector_name=self.detector_name,
                        signal_name=col,
                        statistical_method="kolmogorov_smirnov_2samp",
                        configured_threshold=self.p_value_threshold,
                        practical_threshold=self.practical_threshold,
                        sample_size=0,
                        reference_sample_size=int(self._reference_df[col].notna().sum()),
                        detected=False,
                        status="skipped",
                        severity=SeverityLevel.NONE,
                        explanation=f"Feature '{col}' is missing from incoming batch; KS test skipped.",
                    )
                )
                continue

            checks.append(
                run_ks_drift_check(
                    detector_name=self.detector_name,
                    signal_name=col,
                    reference_values=self._reference_df[col],
                    incoming_values=incoming_data[col],
                    p_value_threshold=self.p_value_threshold,
                    practical_threshold=self.practical_threshold,
                    min_sample_size=self.min_sample_size,
                    require_practical_significance=self.require_practical_significance,
                    psi_threshold=self.psi_threshold,
                )
            )

        for col in self.categorical_features:
            if col not in incoming_data.columns:
                checks.append(
                    SignalCheckResult(
                        detector_name=self.detector_name,
                        signal_name=col,
                        statistical_method="chi_square_homogeneity",
                        configured_threshold=self.p_value_threshold,
                        practical_threshold=self.practical_threshold,
                        sample_size=0,
                        reference_sample_size=int(self._reference_df[col].notna().sum()),
                        detected=False,
                        status="skipped",
                        severity=SeverityLevel.NONE,
                        explanation=f"Feature '{col}' is missing from incoming batch; Chi-square test skipped.",
                    )
                )
                continue

            checks.append(
                run_chi2_drift_check(
                    detector_name=self.detector_name,
                    signal_name=col,
                    reference_values=self._reference_df[col],
                    incoming_values=incoming_data[col],
                    p_value_threshold=self.p_value_threshold,
                    practical_threshold=self.practical_threshold,
                    min_sample_size=self.min_sample_size,
                    require_practical_significance=self.require_practical_significance,
                )
            )

        evaluated_checks = [
            c for c in checks if c.status not in {"insufficient_samples", "skipped"}
        ]
        insufficient_checks = [c for c in checks if c.status == "insufficient_samples"]
        drifted_checks = [c for c in checks if c.detected]
        minor_checks = [c for c in checks if c.status == "minor_statistical_difference"]

        evaluated_count = len(evaluated_checks)
        drifted_count = len(drifted_checks)
        drifted_ratio = float(drifted_count / evaluated_count) if evaluated_count > 0 else 0.0
        detected = drifted_count >= self.min_drifted_features

        max_severity = SeverityLevel.NONE
        for chk in checks:
            if _SEVERITY_ORDER[chk.severity] > _SEVERITY_ORDER[max_severity]:
                max_severity = chk.severity
        if not detected and max_severity in {SeverityLevel.HIGH, SeverityLevel.CRITICAL}:
            max_severity = SeverityLevel.INFO

        if evaluated_count == 0 and insufficient_checks:
            overall_status = "insufficient_samples"
            explanation = (
                f"Insufficient samples across monitored features (incoming rows={inc_n}, "
                f"required>={self.min_sample_size})."
            )
        elif detected:
            drifted_names = [c.signal_name for c in drifted_checks]
            overall_status = "detected"
            explanation = (
                f"Data drift detected on {drifted_count}/{evaluated_count} evaluated features "
                f"({', '.join(drifted_names[:5])}{'...' if len(drifted_names) > 5 else ''})."
            )
        elif minor_checks:
            overall_status = "minor_statistical_difference"
            minor_names = [c.signal_name for c in minor_checks]
            explanation = (
                f"Minor statistically significant variation observed on {len(minor_checks)} "
                f"feature(s) ({', '.join(minor_names[:5])}), all below practical threshold "
                f"{self.practical_threshold:.2f}."
            )
        else:
            overall_status = "ok"
            explanation = (
                f"No practical feature drift detected across {evaluated_count} evaluated "
                f"feature(s) (incoming rows={inc_n})."
            )

        effect_values = [c.effect_size for c in evaluated_checks if c.effect_size is not None]
        p_values = [c.p_value for c in evaluated_checks if c.p_value is not None]
        psi_values = [
            float(c.metadata["psi"])
            for c in evaluated_checks
            if isinstance(c.metadata, dict) and c.metadata.get("psi") is not None
        ]

        return DetectorReport(
            detector_name=self.detector_name,
            signal_type=self.signal_type,
            batch_id=resolved_batch_id,
            detected=detected,
            status=overall_status,
            sample_size=inc_n,
            reference_sample_size=ref_n,
            configured_threshold=self.p_value_threshold,
            practical_threshold=self.practical_threshold,
            summary_score=drifted_ratio,
            severity=max_severity,
            explanation=explanation,
            checks=checks,
            metadata={
                "total_features_configured": len(checks),
                "evaluated_features": evaluated_count,
                "drifted_features": [c.signal_name for c in drifted_checks],
                "minor_statistical_features": [c.signal_name for c in minor_checks],
                "insufficient_sample_features": [c.signal_name for c in insufficient_checks],
                "max_effect_size": max(effect_values) if effect_values else None,
                "min_p_value": min(p_values) if p_values else None,
                "max_psi": max(psi_values) if psi_values else None,
                "psi_threshold": self.psi_threshold,
            },
        )

    def _resolve_feature_types(self, df: pd.DataFrame) -> tuple[list[str], list[str]]:
        """Determine numerical and categorical feature columns dynamically."""
        if self._explicit_numeric is not None or self._explicit_categorical is not None:
            num = [
                col
                for col in (self._explicit_numeric or [])
                if col in df.columns and col not in self.ignore_columns
            ]
            cat = [
                col
                for col in (self._explicit_categorical or [])
                if col in df.columns and col not in self.ignore_columns and col not in num
            ]
            return num, cat

        num_cols: list[str] = []
        cat_cols: list[str] = []
        spec_by_name = (
            {spec.name: spec for spec in self.schema.features}
            if self.schema is not None
            else {}
        )

        for col in df.columns:
            col_name = str(col)
            if col_name in self.ignore_columns:
                continue

            spec = spec_by_name.get(col_name)
            if spec is not None:
                if spec.dtype in {
                    FeatureDataType.NUMERIC,
                    FeatureDataType.INTEGER,
                    FeatureDataType.FLOAT,
                }:
                    num_cols.append(col_name)
                else:
                    cat_cols.append(col_name)
                continue

            series = df[col]
            if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
                num_cols.append(col_name)
            else:
                cat_cols.append(col_name)

        return num_cols, cat_cols
