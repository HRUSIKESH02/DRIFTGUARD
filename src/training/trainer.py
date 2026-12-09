"""Baseline model training, validation-based selection, and artifact persistence."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, Union

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from ..adapters import create_adapter
from ..core.logger import get_logger
from ..core.results import DatasetSchema
from ..evaluation.metrics import (
    ClassificationMetrics,
    evaluate_binary_classification,
    save_evaluation_results,
)
from .preprocessing import build_feature_preprocessor, infer_feature_groups
from .splitter import SplitResult, stratified_train_val_test_split

logger = get_logger("training.trainer")

_VALID_SELECTION_METRICS = {"roc_auc", "f1_score", "accuracy", "precision", "recall"}


@dataclass(slots=True)
class CandidateModelSpec:
    """Specification for a baseline classification candidate."""

    name: str
    estimator_class: str
    estimator_factory: Callable[[], Any]
    hyperparameters: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class CandidateEvaluationRecord:
    """Validation metrics and artifact metadata for a trained candidate pipeline."""

    model_name: str
    estimator_class: str
    hyperparameters: dict[str, Any]
    validation_metrics: ClassificationMetrics
    artifact_path: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize candidate record to a JSON-compatible dictionary."""
        return {
            "model_name": self.model_name,
            "estimator_class": self.estimator_class,
            "hyperparameters": dict(self.hyperparameters),
            "validation_metrics": self.validation_metrics.to_dict(),
            "artifact_path": self.artifact_path,
        }


@dataclass(slots=True)
class TrainingExperimentReport:
    """Complete reproducible record of a Phase 2 baseline training experiment."""

    created_at: str
    random_state: int
    selection_metric: str
    numeric_features: list[str]
    categorical_features: list[str]
    split_metadata: dict[str, Any]
    candidates: list[CandidateEvaluationRecord]
    selected_model_name: str
    best_model_path: str
    test_evaluation: dict[str, Any]
    adapter_verification: dict[str, Any]
    json_report_path: Optional[str] = None
    csv_report_path: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize full experiment report to a JSON-compatible dictionary."""
        return {
            "created_at": self.created_at,
            "random_state": self.random_state,
            "selection_metric": self.selection_metric,
            "numeric_features": list(self.numeric_features),
            "categorical_features": list(self.categorical_features),
            "split_metadata": dict(self.split_metadata),
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "selected_model_name": self.selected_model_name,
            "best_model_path": self.best_model_path,
            "test_evaluation": dict(self.test_evaluation),
            "adapter_verification": dict(self.adapter_verification),
            "json_report_path": self.json_report_path,
            "csv_report_path": self.csv_report_path,
        }


def build_default_baseline_candidates(
    random_state: int = 42,
) -> list[CandidateModelSpec]:
    """Build Logistic Regression, Random Forest, and XGBoost baseline specs."""
    lr_params: dict[str, Any] = {
        "max_iter": 1000,
        "random_state": random_state,
    }
    rf_params: dict[str, Any] = {
        "n_estimators": 200,
        "max_depth": 10,
        "min_samples_leaf": 4,
        "random_state": random_state,
        "n_jobs": 1,
    }
    xgb_params: dict[str, Any] = {
        "n_estimators": 200,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "eval_metric": "logloss",
        "random_state": random_state,
        "n_jobs": 1,
    }

    return [
        CandidateModelSpec(
            name="logistic_regression",
            estimator_class="LogisticRegression",
            estimator_factory=lambda p=lr_params: LogisticRegression(**p),
            hyperparameters=lr_params,
        ),
        CandidateModelSpec(
            name="random_forest",
            estimator_class="RandomForestClassifier",
            estimator_factory=lambda p=rf_params: RandomForestClassifier(**p),
            hyperparameters=rf_params,
        ),
        CandidateModelSpec(
            name="xgboost",
            estimator_class="XGBClassifier",
            estimator_factory=lambda p=xgb_params: XGBClassifier(**p),
            hyperparameters=xgb_params,
        ),
    ]


class BaselineTrainingPipeline:
    """Trains, compares, selects, and persists DriftGuard baseline ML pipelines."""

    def __init__(
        self,
        models_dir: Union[str, Path] = Path("models"),
        experiments_dir: Union[str, Path] = Path("experiments"),
        best_model_path: Optional[Union[str, Path]] = None,
        random_state: int = 42,
        selection_metric: str = "roc_auc",
        save_all_models: bool = True,
    ) -> None:
        normalized_metric = selection_metric.lower()
        if normalized_metric not in _VALID_SELECTION_METRICS:
            raise ValueError(
                f"Unsupported selection_metric '{selection_metric}'. "
                f"Expected one of: {sorted(_VALID_SELECTION_METRICS)}."
            )

        self.models_dir = Path(models_dir)
        self.experiments_dir = Path(experiments_dir)
        self.best_model_path = (
            Path(best_model_path)
            if best_model_path is not None
            else self.models_dir / "baseline_model.joblib"
        )
        self.random_state = random_state
        self.selection_metric = normalized_metric
        self.save_all_models = save_all_models

    def run(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        schema: Optional[DatasetSchema] = None,
        candidates: Optional[list[CandidateModelSpec]] = None,
        train_size: float = 0.6,
        val_size: float = 0.2,
        test_size: float = 0.2,
    ) -> TrainingExperimentReport:
        """Execute stratified splitting, training, validation selection, and test evaluation."""
        split: SplitResult = stratified_train_val_test_split(
            X=X,
            y=y,
            train_size=train_size,
            val_size=val_size,
            test_size=test_size,
            random_state=self.random_state,
        )

        numeric_features, categorical_features = infer_feature_groups(
            split.X_train,
            schema=schema,
        )
        candidate_specs = candidates or build_default_baseline_candidates(
            random_state=self.random_state
        )
        if not candidate_specs:
            raise ValueError("At least one candidate model specification is required.")

        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.experiments_dir.mkdir(parents=True, exist_ok=True)
        self.best_model_path.parent.mkdir(parents=True, exist_ok=True)

        fitted_pipelines: dict[str, Pipeline] = {}
        candidate_records: list[CandidateEvaluationRecord] = []

        for spec in candidate_specs:
            logger.info("Training candidate model '%s' (%s)...", spec.name, spec.estimator_class)
            preprocessor = build_feature_preprocessor(
                numeric_features=numeric_features,
                categorical_features=categorical_features,
            )
            pipeline = Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("classifier", spec.estimator_factory()),
                ]
            )
            # Fit strictly on training data to avoid data leakage.
            pipeline.fit(split.X_train, split.y_train)

            val_preds = pipeline.predict(split.X_val)
            val_proba = (
                pipeline.predict_proba(split.X_val)
                if hasattr(pipeline, "predict_proba")
                else None
            )
            val_metrics = evaluate_binary_classification(
                y_true=split.y_val,
                y_pred=val_preds,
                y_proba=val_proba,
            )

            artifact_path_str: Optional[str] = None
            if self.save_all_models:
                candidate_path = self.models_dir / f"{spec.name}_pipeline.joblib"
                joblib.dump(pipeline, candidate_path)
                artifact_path_str = str(candidate_path.resolve())

            fitted_pipelines[spec.name] = pipeline
            candidate_records.append(
                CandidateEvaluationRecord(
                    model_name=spec.name,
                    estimator_class=spec.estimator_class,
                    hyperparameters=dict(spec.hyperparameters),
                    validation_metrics=val_metrics,
                    artifact_path=artifact_path_str,
                )
            )
            logger.info(
                "Validation results for '%s': accuracy=%.4f, f1=%.4f, roc_auc=%s",
                spec.name,
                val_metrics.accuracy,
                val_metrics.f1_score,
                f"{val_metrics.roc_auc:.4f}" if val_metrics.roc_auc is not None else "N/A",
            )

        selected_record = self._select_best_candidate(candidate_records)
        best_pipeline = fitted_pipelines[selected_record.model_name]
        joblib.dump(best_pipeline, self.best_model_path)
        logger.info(
            "Selected best model '%s' based on validation '%s'; saved pipeline to %s",
            selected_record.model_name,
            self.selection_metric,
            self.best_model_path,
        )

        # Evaluate untouched test set ONLY after model selection is finalized.
        test_preds = best_pipeline.predict(split.X_test)
        test_proba = (
            best_pipeline.predict_proba(split.X_test)
            if hasattr(best_pipeline, "predict_proba")
            else None
        )
        test_metrics = evaluate_binary_classification(
            y_true=split.y_test,
            y_pred=test_preds,
            y_proba=test_proba,
        )

        adapter_verification = self._verify_saved_model_with_adapter(
            model_path=self.best_model_path,
            model_name=selected_record.model_name,
            sample_features=split.X_test.iloc[: min(5, len(split.X_test))],
        )

        report = TrainingExperimentReport(
            created_at=datetime.now(timezone.utc).isoformat(),
            random_state=self.random_state,
            selection_metric=self.selection_metric,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
            split_metadata=split.split_metadata,
            candidates=candidate_records,
            selected_model_name=selected_record.model_name,
            best_model_path=str(self.best_model_path.resolve()),
            test_evaluation={
                "model_name": selected_record.model_name,
                "metrics": test_metrics.to_dict(),
            },
            adapter_verification=adapter_verification,
        )

        json_path, csv_path = save_evaluation_results(
            report=report.to_dict(),
            json_path=self.experiments_dir / "baseline_evaluation.json",
            csv_path=self.experiments_dir / "baseline_evaluation.csv",
        )
        report.json_report_path = str(json_path.resolve())
        report.csv_report_path = str(csv_path.resolve()) if csv_path else None
        # Update JSON with its own saved report paths for completeness.
        save_evaluation_results(
            report=report.to_dict(),
            json_path=json_path,
            csv_path=None,
        )

        return report

    def _select_best_candidate(
        self,
        records: list[CandidateEvaluationRecord],
    ) -> CandidateEvaluationRecord:
        """Select the winning candidate strictly using validation split metrics."""

        def score_key(record: CandidateEvaluationRecord) -> tuple[float, float, float]:
            metrics = record.validation_metrics
            primary = getattr(metrics, self.selection_metric)
            primary_val = float(primary) if primary is not None else -1.0
            return (primary_val, float(metrics.f1_score), float(metrics.accuracy))

        return max(records, key=score_key)

    @staticmethod
    def _verify_saved_model_with_adapter(
        model_path: Path,
        model_name: str,
        sample_features: pd.DataFrame,
    ) -> dict[str, Any]:
        """Verify that the saved Joblib pipeline loads and predicts via SklearnModelAdapter."""
        adapter = create_adapter("sklearn", model_name=model_name)
        adapter.load_model(model_path)
        output = adapter.predict_with_proba(sample_features)
        return {
            "adapter_type": adapter.adapter_type,
            "loaded": adapter.is_loaded,
            "supports_probabilities": adapter.supports_probabilities,
            "sample_count": int(len(sample_features)),
            "predictions_shape": list(output.predictions.shape),
            "probabilities_shape": (
                list(output.probabilities.shape)
                if output.probabilities is not None
                else None
            ),
        }
