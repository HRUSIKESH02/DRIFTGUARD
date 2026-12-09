"""Five-model hyperparameter-tuned training, efficiency benchmarking, and versioned registry."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import tracemalloc
from typing import Any, Callable, Optional, Union

import joblib
from lightgbm import LGBMClassifier
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from ..adapters import create_adapter
from ..core.logger import get_logger
from ..core.results import DatasetSchema
from ..evaluation.metrics import (
    ClassificationMetrics,
    ModelEfficiencyMetrics,
    evaluate_binary_classification,
)
from .preprocessing import build_model_preprocessor, infer_feature_groups
from .splitter import SplitResult, stratified_train_val_test_split

logger = get_logger("training.multi_model")

_VALID_SELECTION_METRICS = {"roc_auc", "f1_score", "accuracy", "precision", "recall"}
_SKLEARN_SCORING_MAP = {
    "roc_auc": "roc_auc",
    "f1_score": "f1",
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
}


@dataclass(slots=True)
class MultiModelSpec:
    """Configuration for one model family in the 5-model DriftGuard benchmark."""

    name: str
    display_name: str
    estimator_class: str
    adapter_type: str
    estimator_factory: Callable[[], Any]
    param_space: dict[str, list[Any]]
    search_strategy: str = "random"  # "grid" or "random"
    n_iter: int = 12


@dataclass(slots=True)
class MultiModelEvaluationRecord:
    """Complete validation, test, tuning, efficiency, and versioned artifact record."""

    model_name: str
    display_name: str
    version: str
    adapter_type: str
    estimator_class: str
    preprocessing_strategy: str
    tuning_method: str
    best_cv_score: float
    best_hyperparameters: dict[str, Any]
    validation_metrics: ClassificationMetrics
    test_metrics: ClassificationMetrics
    efficiency: ModelEfficiencyMetrics
    artifact_path: str
    metadata_path: str
    is_best_validation_model: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "display_name": self.display_name,
            "version": self.version,
            "adapter_type": self.adapter_type,
            "estimator_class": self.estimator_class,
            "preprocessing_strategy": self.preprocessing_strategy,
            "tuning_method": self.tuning_method,
            "best_cv_score": self.best_cv_score,
            "best_hyperparameters": dict(self.best_hyperparameters),
            "validation_metrics": self.validation_metrics.to_dict(),
            "test_metrics": self.test_metrics.to_dict(),
            "efficiency": self.efficiency.to_dict(),
            "artifact_path": self.artifact_path,
            "metadata_path": self.metadata_path,
            "is_best_validation_model": self.is_best_validation_model,
        }


@dataclass(slots=True)
class MultiModelExperimentReport:
    """Complete reproducible report across all five tuned Telco churn models."""

    created_at: str
    random_state: int
    cv_folds: int
    selection_metric: str
    numeric_features: list[str]
    categorical_features: list[str]
    split_metadata: dict[str, Any]
    best_validation_model_name: str
    registry_path: str
    json_report_path: Optional[str]
    csv_report_path: Optional[str]
    models: list[MultiModelEvaluationRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "created_at": self.created_at,
            "random_state": self.random_state,
            "cv_folds": self.cv_folds,
            "selection_metric": self.selection_metric,
            "numeric_features": list(self.numeric_features),
            "categorical_features": list(self.categorical_features),
            "split_metadata": dict(self.split_metadata),
            "best_validation_model_name": self.best_validation_model_name,
            "registry_path": self.registry_path,
            "json_report_path": self.json_report_path,
            "csv_report_path": self.csv_report_path,
            "models": [m.to_dict() for m in self.models],
        }


def build_five_model_specs(
    random_state: int = 42,
    n_iter: int = 12,
) -> list[MultiModelSpec]:
    """Build tuned candidate specs for all five required classification models."""
    return [
        MultiModelSpec(
            name="logistic_regression",
            display_name="Logistic Regression",
            estimator_class="LogisticRegression",
            adapter_type="sklearn",
            estimator_factory=lambda: LogisticRegression(
                max_iter=1500, solver="lbfgs", random_state=random_state
            ),
            param_space={
                "classifier__C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
                "classifier__class_weight": [None, "balanced"],
            },
            search_strategy="grid",
            n_iter=14,
        ),
        MultiModelSpec(
            name="decision_tree",
            display_name="Decision Tree",
            estimator_class="DecisionTreeClassifier",
            adapter_type="sklearn",
            estimator_factory=lambda: DecisionTreeClassifier(random_state=random_state),
            param_space={
                "classifier__max_depth": [3, 4, 5, 6, 8, 10],
                "classifier__min_samples_split": [2, 10, 20, 40],
                "classifier__min_samples_leaf": [2, 5, 10, 20],
                "classifier__criterion": ["gini", "entropy"],
            },
            search_strategy="random",
            n_iter=n_iter,
        ),
        MultiModelSpec(
            name="random_forest",
            display_name="Random Forest",
            estimator_class="RandomForestClassifier",
            adapter_type="sklearn",
            estimator_factory=lambda: RandomForestClassifier(
                random_state=random_state, n_jobs=1
            ),
            param_space={
                "classifier__n_estimators": [150, 250, 350],
                "classifier__max_depth": [6, 8, 10, 14, None],
                "classifier__min_samples_split": [2, 5, 10],
                "classifier__min_samples_leaf": [1, 2, 4, 8],
                "classifier__max_features": ["sqrt", "log2"],
            },
            search_strategy="random",
            n_iter=n_iter,
        ),
        MultiModelSpec(
            name="xgboost",
            display_name="XGBoost",
            estimator_class="XGBClassifier",
            adapter_type="xgboost",
            estimator_factory=lambda: XGBClassifier(
                eval_metric="logloss", random_state=random_state, n_jobs=1
            ),
            param_space={
                "classifier__n_estimators": [100, 180, 260],
                "classifier__max_depth": [3, 4, 5, 6],
                "classifier__learning_rate": [0.03, 0.05, 0.08, 0.12],
                "classifier__subsample": [0.8, 0.9, 1.0],
                "classifier__colsample_bytree": [0.8, 0.9, 1.0],
                "classifier__min_child_weight": [1, 3, 5],
            },
            search_strategy="random",
            n_iter=n_iter,
        ),
        MultiModelSpec(
            name="lightgbm",
            display_name="LightGBM",
            estimator_class="LGBMClassifier",
            adapter_type="lightgbm",
            estimator_factory=lambda: LGBMClassifier(
                random_state=random_state, n_jobs=1, verbose=-1
            ),
            param_space={
                "classifier__n_estimators": [100, 180, 260],
                "classifier__max_depth": [3, 5, 7, -1],
                "classifier__num_leaves": [15, 31, 63],
                "classifier__learning_rate": [0.03, 0.05, 0.08, 0.12],
                "classifier__subsample": [0.8, 1.0],
                "classifier__colsample_bytree": [0.8, 1.0],
                "classifier__min_child_samples": [10, 20, 40],
            },
            search_strategy="random",
            n_iter=n_iter,
        ),
    ]


class MultiModelTrainingPipeline:
    """Trains, tunes (train-CV only), benchmarks, and registers all 5 Telco churn models.

    Preserves existing Phase 2 single-model artifacts (`models/baseline_model.joblib`,
    `experiments/baseline_evaluation.json`) while saving versioned artifacts under
    `models/registry/<model_name>/<version>/`.
    """

    def __init__(
        self,
        registry_dir: Union[str, Path] = Path("models/registry"),
        experiments_dir: Union[str, Path] = Path("experiments"),
        random_state: int = 42,
        selection_metric: str = "roc_auc",
        cv_folds: int = 5,
        n_iter: int = 12,
    ) -> None:
        normalized_metric = selection_metric.lower()
        if normalized_metric not in _VALID_SELECTION_METRICS:
            raise ValueError(
                f"Unsupported selection_metric '{selection_metric}'. "
                f"Expected one of: {sorted(_VALID_SELECTION_METRICS)}."
            )
        if cv_folds < 2:
            raise ValueError("cv_folds must be at least 2.")

        self.registry_dir = Path(registry_dir)
        self.experiments_dir = Path(experiments_dir)
        self.random_state = int(random_state)
        self.selection_metric = normalized_metric
        self.cv_folds = int(cv_folds)
        self.n_iter = int(n_iter)

    def _resolve_next_version(self, model_dir: Path) -> str:
        if not model_dir.exists():
            return "v1"
        existing = [
            int(p.name[1:])
            for p in model_dir.iterdir()
            if p.is_dir() and p.name.startswith("v") and p.name[1:].isdigit()
        ]
        return f"v{(max(existing) + 1) if existing else 1}"

    def run(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        schema: Optional[DatasetSchema] = None,
        specs: Optional[list[MultiModelSpec]] = None,
        train_size: float = 0.6,
        val_size: float = 0.2,
        test_size: float = 0.2,
    ) -> MultiModelExperimentReport:
        """Execute leak-free 5-model hyperparameter tuning, validation, test benchmark, and registry persistence."""
        split: SplitResult = stratified_train_val_test_split(
            X=X,
            y=y,
            train_size=train_size,
            val_size=val_size,
            test_size=test_size,
            random_state=self.random_state,
        )
        numeric_features, categorical_features = infer_feature_groups(
            split.X_train, schema=schema
        )
        model_specs = specs or build_five_model_specs(
            random_state=self.random_state, n_iter=self.n_iter
        )

        self.registry_dir.mkdir(parents=True, exist_ok=True)
        self.experiments_dir.mkdir(parents=True, exist_ok=True)

        cv = StratifiedKFold(
            n_splits=self.cv_folds, shuffle=True, random_state=self.random_state
        )
        cv_scoring = _SKLEARN_SCORING_MAP[self.selection_metric]

        fitted_pipelines: dict[str, Pipeline] = {}
        tuned_metadata: list[dict[str, Any]] = []

        # Step A: Leak-free hyperparameter tuning + validation evaluation (X_test strictly untouched)
        for spec in model_specs:
            logger.info(
                "Tuning and training '%s' (%s) on X_train (%d rows)...",
                spec.name,
                spec.estimator_class,
                len(split.X_train),
            )
            preprocessor = build_model_preprocessor(
                model_name=spec.name,
                numeric_features=numeric_features,
                categorical_features=categorical_features,
            )
            base_pipeline = Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("classifier", spec.estimator_factory()),
                ]
            )
            prep_desc = (
                "median+StandardScaler (numeric), most_frequent+OneHotEncoder (nominal)"
                if spec.name == "logistic_regression"
                else "median unscaled (numeric), most_frequent+OneHotEncoder (nominal)"
            )

            tune_t0 = time.perf_counter()
            if spec.search_strategy == "grid":
                search = GridSearchCV(
                    estimator=base_pipeline,
                    param_grid=spec.param_space,
                    scoring=cv_scoring,
                    cv=cv,
                    n_jobs=1,
                    refit=False,
                )
                tuning_method = f"GridSearchCV({self.cv_folds}-fold StratifiedKFold on train split)"
            else:
                search = RandomizedSearchCV(
                    estimator=base_pipeline,
                    param_distributions=spec.param_space,
                    n_iter=spec.n_iter,
                    scoring=cv_scoring,
                    cv=cv,
                    random_state=self.random_state,
                    n_jobs=1,
                    refit=False,
                )
                tuning_method = f"RandomizedSearchCV(n_iter={spec.n_iter}, {self.cv_folds}-fold StratifiedKFold on train split)"

            search.fit(split.X_train, split.y_train)
            tuning_time_s = round(time.perf_counter() - tune_t0, 4)

            best_params = {
                k.replace("classifier__", ""): v
                for k, v in search.best_params_.items()
            }
            best_cv_score = float(search.best_score_)

            # Refit a clean pipeline with best CV parameters on X_train while measuring fit time & peak memory
            final_estimator = spec.estimator_factory()
            final_estimator.set_params(**best_params)
            final_pipeline = Pipeline(
                steps=[
                    (
                        "preprocessor",
                        build_model_preprocessor(
                            model_name=spec.name,
                            numeric_features=numeric_features,
                            categorical_features=categorical_features,
                        ),
                    ),
                    ("classifier", final_estimator),
                ]
            )

            tracemalloc.start()
            fit_t0 = time.perf_counter()
            final_pipeline.fit(split.X_train, split.y_train)
            train_time_s = round(time.perf_counter() - fit_t0, 4)
            _, peak_train_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peak_train_mb = round(peak_train_bytes / (1024.0 * 1024.0), 4)

            # Evaluate strictly on X_val for validation comparison
            val_preds = final_pipeline.predict(split.X_val)
            val_proba = (
                final_pipeline.predict_proba(split.X_val)
                if hasattr(final_pipeline, "predict_proba")
                else None
            )
            val_metrics = evaluate_binary_classification(
                y_true=split.y_val, y_pred=val_preds, y_proba=val_proba
            )

            # Persist versioned artifact
            version = self._resolve_next_version(self.registry_dir / spec.name)
            version_dir = self.registry_dir / spec.name / version
            version_dir.mkdir(parents=True, exist_ok=True)
            artifact_path = (version_dir / f"{spec.name}_{version}.joblib").resolve()
            joblib.dump(final_pipeline, artifact_path)
            size_bytes = int(artifact_path.stat().st_size)

            fitted_pipelines[spec.name] = final_pipeline
            tuned_metadata.append(
                {
                    "spec": spec,
                    "version": version,
                    "version_dir": version_dir,
                    "artifact_path": artifact_path,
                    "size_bytes": size_bytes,
                    "prep_desc": prep_desc,
                    "tuning_method": tuning_method,
                    "best_cv_score": best_cv_score,
                    "best_params": best_params,
                    "val_metrics": val_metrics,
                    "tuning_time_s": tuning_time_s,
                    "train_time_s": train_time_s,
                    "peak_train_mb": peak_train_mb,
                }
            )

        # Select best overall model strictly via validation metrics
        best_val_entry = max(
            tuned_metadata,
            key=lambda item: (
                float(getattr(item["val_metrics"], self.selection_metric) or -1.0),
                float(item["val_metrics"].f1_score),
                float(item["val_metrics"].accuracy),
            ),
        )
        best_val_name = best_val_entry["spec"].name

        # Step B: Final untouched X_test evaluation & adapter latency/memory benchmark
        records: list[MultiModelEvaluationRecord] = []
        registry_entries: dict[str, Any] = {}

        for item in tuned_metadata:
            spec = item["spec"]
            artifact_path = item["artifact_path"]
            adapter = create_adapter(spec.adapter_type, model_name=spec.name)
            adapter.load_model(artifact_path)

            tracemalloc.start()
            inf_t0 = time.perf_counter()
            inf_out = adapter.predict_with_proba(split.X_test)
            inf_elapsed_ms = (time.perf_counter() - inf_t0) * 1000.0
            _, peak_inf_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            n_test = max(1, len(split.X_test))
            test_metrics = evaluate_binary_classification(
                y_true=split.y_test,
                y_pred=inf_out.predictions,
                y_proba=inf_out.probabilities,
            )

            eff = ModelEfficiencyMetrics(
                tuning_time_seconds=item["tuning_time_s"],
                training_time_seconds=item["train_time_s"],
                inference_latency_ms_total=round(inf_elapsed_ms, 4),
                inference_latency_ms_per_record=round(inf_elapsed_ms / n_test, 6),
                model_size_bytes=item["size_bytes"],
                model_size_mb=round(item["size_bytes"] / (1024.0 * 1024.0), 4),
                peak_training_memory_mb=item["peak_train_mb"],
                peak_inference_memory_mb=round(peak_inf_bytes / (1024.0 * 1024.0), 4),
            )

            meta_path = (item["version_dir"] / "metadata.json").resolve()
            record = MultiModelEvaluationRecord(
                model_name=spec.name,
                display_name=spec.display_name,
                version=item["version"],
                adapter_type=spec.adapter_type,
                estimator_class=spec.estimator_class,
                preprocessing_strategy=item["prep_desc"],
                tuning_method=item["tuning_method"],
                best_cv_score=item["best_cv_score"],
                best_hyperparameters=item["best_params"],
                validation_metrics=item["val_metrics"],
                test_metrics=test_metrics,
                efficiency=eff,
                artifact_path=str(artifact_path),
                metadata_path=str(meta_path),
                is_best_validation_model=(spec.name == best_val_name),
            )
            meta_path.write_text(json.dumps(record.to_dict(), indent=2), encoding="utf-8")
            records.append(record)

            registry_entries[spec.name] = {
                "model_name": spec.name,
                "display_name": spec.display_name,
                "latest_version": item["version"],
                "adapter_type": spec.adapter_type,
                "estimator_class": spec.estimator_class,
                "artifact_path": str(artifact_path),
                "metadata_path": str(meta_path),
                "is_best_validation_model": (spec.name == best_val_name),
                "validation_metrics": item["val_metrics"].to_dict(),
                "test_metrics": test_metrics.to_dict(),
                "efficiency": eff.to_dict(),
                "best_hyperparameters": item["best_params"],
            }

        registry_file = (self.registry_dir / "registry.json").resolve()
        registry_payload = {
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "random_state": self.random_state,
            "selection_metric": self.selection_metric,
            "best_validation_model_name": best_val_name,
            "models": registry_entries,
        }
        registry_file.write_text(json.dumps(registry_payload, indent=2), encoding="utf-8")

        json_path = (self.experiments_dir / "multi_model_evaluation.json").resolve()
        csv_path = (self.experiments_dir / "multi_model_evaluation.csv").resolve()

        report = MultiModelExperimentReport(
            created_at=datetime.now(timezone.utc).isoformat(),
            random_state=self.random_state,
            cv_folds=self.cv_folds,
            selection_metric=self.selection_metric,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
            split_metadata=split.split_metadata,
            best_validation_model_name=best_val_name,
            registry_path=str(registry_file),
            json_report_path=str(json_path),
            csv_report_path=str(csv_path),
            models=records,
        )

        json_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        self._write_csv_summary(csv_path, records)
        return report

    @staticmethod
    def _write_csv_summary(
        csv_path: Path, records: list[MultiModelEvaluationRecord]
    ) -> None:
        fieldnames = [
            "model_name",
            "display_name",
            "version",
            "adapter_type",
            "val_accuracy",
            "val_precision",
            "val_recall",
            "val_f1_score",
            "val_roc_auc",
            "test_accuracy",
            "test_precision",
            "test_recall",
            "test_f1_score",
            "test_roc_auc",
            "best_cv_score",
            "tuning_time_seconds",
            "training_time_seconds",
            "inference_latency_ms_total",
            "inference_latency_ms_per_record",
            "model_size_mb",
            "peak_training_memory_mb",
            "peak_inference_memory_mb",
            "is_best_validation_model",
        ]
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for r in records:
                writer.writerow(
                    {
                        "model_name": r.model_name,
                        "display_name": r.display_name,
                        "version": r.version,
                        "adapter_type": r.adapter_type,
                        "val_accuracy": r.validation_metrics.accuracy,
                        "val_precision": r.validation_metrics.precision,
                        "val_recall": r.validation_metrics.recall,
                        "val_f1_score": r.validation_metrics.f1_score,
                        "val_roc_auc": r.validation_metrics.roc_auc,
                        "test_accuracy": r.test_metrics.accuracy,
                        "test_precision": r.test_metrics.precision,
                        "test_recall": r.test_metrics.recall,
                        "test_f1_score": r.test_metrics.f1_score,
                        "test_roc_auc": r.test_metrics.roc_auc,
                        "best_cv_score": r.best_cv_score,
                        "tuning_time_seconds": r.efficiency.tuning_time_seconds,
                        "training_time_seconds": r.efficiency.training_time_seconds,
                        "inference_latency_ms_total": r.efficiency.inference_latency_ms_total,
                        "inference_latency_ms_per_record": r.efficiency.inference_latency_ms_per_record,
                        "model_size_mb": r.efficiency.model_size_mb,
                        "peak_training_memory_mb": r.efficiency.peak_training_memory_mb,
                        "peak_inference_memory_mb": r.efficiency.peak_inference_memory_mb,
                        "is_best_validation_model": r.is_best_validation_model,
                    }
                )
