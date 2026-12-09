"""Baseline preprocessing, stratified splitting, and model training pipelines."""

from .multi_model_trainer import (
    MultiModelEvaluationRecord,
    MultiModelExperimentReport,
    MultiModelSpec,
    MultiModelTrainingPipeline,
    build_five_model_specs,
)
from .preprocessing import (
    build_feature_preprocessor,
    build_model_preprocessor,
    clean_telco_dataframe,
    infer_feature_groups,
    prepare_telco_features_and_target,
)
from .splitter import SplitResult, stratified_train_val_test_split
from .trainer import (
    BaselineTrainingPipeline,
    CandidateEvaluationRecord,
    CandidateModelSpec,
    TrainingExperimentReport,
    build_default_baseline_candidates,
)

__all__ = [
    "BaselineTrainingPipeline",
    "CandidateEvaluationRecord",
    "CandidateModelSpec",
    "MultiModelEvaluationRecord",
    "MultiModelExperimentReport",
    "MultiModelSpec",
    "MultiModelTrainingPipeline",
    "SplitResult",
    "TrainingExperimentReport",
    "build_default_baseline_candidates",
    "build_feature_preprocessor",
    "build_five_model_specs",
    "build_model_preprocessor",
    "clean_telco_dataframe",
    "infer_feature_groups",
    "prepare_telco_features_and_target",
    "stratified_train_val_test_split",
]
