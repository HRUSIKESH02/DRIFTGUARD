"""Label-aware multi-signal alert escalation framework for DriftGuard."""

from ..core.results import AlertLevel, AlertResult
from .alert_history import AlertHistoryStore
from .alert_schema import (
    AffectedFeatureDiagnostic,
    AggregatedSignalsBundle,
    Alert,
    AlertSeverity,
    AlertStatus,
    DiagnosticReport,
    EvidenceQualityLevel,
    NormalizedSignal,
    RecommendationItem,
    RootCauseDiagnostic,
    SignalContribution,
    SignalReliabilityStatus,
)
from .escalation_engine import AlertEscalationEngine
from .recommendations import RecommendationEngine
from .root_cause import RootCauseAnalyzer
from .signal_aggregator import (
    SignalAggregator,
    benjamini_hochberg_adjust,
    bootstrap_confusion_matrix_cis,
)

__all__ = [
    "AffectedFeatureDiagnostic",
    "AggregatedSignalsBundle",
    "Alert",
    "AlertEscalationEngine",
    "AlertHistoryStore",
    "AlertLevel",
    "AlertResult",
    "AlertSeverity",
    "AlertStatus",
    "DiagnosticReport",
    "EvidenceQualityLevel",
    "NormalizedSignal",
    "RecommendationEngine",
    "RecommendationItem",
    "RootCauseAnalyzer",
    "RootCauseDiagnostic",
    "SignalAggregator",
    "SignalContribution",
    "SignalReliabilityStatus",
    "benjamini_hochberg_adjust",
    "bootstrap_confusion_matrix_cis",
]
