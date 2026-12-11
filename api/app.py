"""Lightweight, optional, strictly read-only FastAPI service for DriftGuard.

Run separately from Streamlit on Windows:
    .venv\\Scripts\\python.exe -m uvicorn api.app:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import os
from pathlib import Path
import threading
from typing import Any, Optional

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware

from dashboard.config import PROJECT_ROOT
from dashboard.data_loader import DriftGuardDashboardDataLoader
from src import __version__
from src.core.config import ConfigManager
from src.streaming import LiveMonitoringRunner


def create_api_app(
    project_root: Path = PROJECT_ROOT,
    config_path: Path = Path("configs/default_config.json"),
    enable_auto_stream: Optional[bool] = None,
) -> FastAPI:
    """Build a DriftGuard FastAPI service backed by DriftGuardDashboardDataLoader."""
    if enable_auto_stream is None:
        auto_stream = os.getenv("DRIFTGUARD_AUTO_STREAM", "false").strip().lower() in {
            "1",
            "true",
            "yes",
        }
    else:
        auto_stream = bool(enable_auto_stream)

    stream_state: dict[str, Any] = {
        "runner": None,
        "thread": None,
        "error": None,
    }

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if auto_stream:
            def _run_cloud_stream() -> None:
                try:
                    resolved_cfg = (
                        config_path
                        if config_path.is_absolute()
                        else (project_root / config_path)
                    )
                    cfg = ConfigManager(project_root=project_root).load(resolved_cfg)
                    interval = float(os.getenv("DRIFTGUARD_STREAM_INTERVAL", "10.0"))
                    runner = LiveMonitoringRunner(
                        config=cfg,
                        mode="continuous",
                        batch_size=50,
                        window_size=200,
                        interval_seconds=max(2.0, interval),
                        dynamic_stream=True,
                    )
                    stream_state["runner"] = runner
                    runner.run()
                except Exception as exc:  # pragma: no cover - runtime cloud guard
                    stream_state["error"] = str(exc)

            t = threading.Thread(
                target=_run_cloud_stream,
                name="driftguard-cloud-live-stream",
                daemon=True,
            )
            stream_state["thread"] = t
            t.start()
        yield
        runner = stream_state.get("runner")
        if runner is not None:
            runner.stop()

    api = FastAPI(
        title="DriftGuard Monitoring API",
        version=__version__,
        description="Observability API serving Phase 2-7 and live DriftGuard telemetry.",
        lifespan=lifespan,
    )

    raw_origins = os.getenv("DRIFTGUARD_ALLOWED_ORIGINS", "*").strip()
    allowed_origins = (
        ["*"]
        if not raw_origins or raw_origins == "*"
        else [o.strip() for o in raw_origins.split(",") if o.strip()]
    )
    api.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "HEAD", "OPTIONS"],
        allow_headers=["*"],
    )

    _loader_cache: dict[Optional[str], DriftGuardDashboardDataLoader] = {}

    def _loader(selected_model_id: Optional[str] = None) -> DriftGuardDashboardDataLoader:
        # Cached loaders automatically invalidate file caches when underlying (mtime_ns, size) changes.
        if selected_model_id not in _loader_cache:
            _loader_cache[selected_model_id] = DriftGuardDashboardDataLoader(
                project_root=project_root,
                config_path=config_path,
                selected_model_id=selected_model_id,
            )
        return _loader_cache[selected_model_id]

    @api.get("/health")
    def health() -> dict[str, Any]:
        loader = _loader()
        thread = stream_state.get("thread")
        return {
            "status": "ok",
            "service": "driftguard-readonly-api",
            "version": __version__,
            "dataset": loader.config.data.dataset_name,
            "model_name": loader.config.model.model_name,
            "registered_models": [m["model_name"] for m in loader.list_available_models()],
            "read_only": not auto_stream,
            "auto_stream_enabled": auto_stream,
            "auto_stream_alive": bool(thread is not None and thread.is_alive()),
            "auto_stream_error": stream_state.get("error"),
        }

    @api.get("/api/live-summary")
    def get_live_summary(model_id: Optional[str] = Query(default=None)) -> dict[str, Any]:
        ov = _loader(model_id).load_overview()
        kpis = ov.get("kpis", {})
        cur_perf = kpis.get("current_performance", {})
        thread = stream_state.get("thread")
        return {
            "is_live": bool(ov.get("is_live")),
            "auto_stream_enabled": auto_stream,
            "auto_stream_alive": bool(thread is not None and thread.is_alive()),
            "data_mode": ov.get("data_mode"),
            "window_count": ov.get("window_count", 0),
            "latest_window_id": ov.get("latest_window_id"),
            "total_events_processed": kpis.get("total_events_processed", 0),
            "labels_received": kpis.get("labels_received", 0),
            "label_coverage_pct": kpis.get("label_coverage_pct"),
            "latest_alert_status": kpis.get("latest_alert_status"),
            "latest_alert_severity": kpis.get("latest_alert_severity"),
            "latest_accuracy": kpis.get("latest_accuracy"),
            "latest_f1_score": kpis.get("latest_f1_score"),
            "previous_accuracy": cur_perf.get("previous_accuracy"),
            "previous_f1_score": cur_perf.get("previous_f1_score"),
            "accuracy_delta": cur_perf.get("accuracy_delta"),
            "f1_delta": cur_perf.get("f1_delta"),
            "performance_trend": (ov.get("performance_trend") or [])[-12:],
            "data_drift_detected": kpis.get("data_drift_detected"),
            "data_quality_status": kpis.get("data_quality_status"),
        }

    @api.get("/api/models")
    def get_models() -> dict[str, Any]:
        return _loader().load_multi_model_comparison()

    @api.get("/api/cross-model-drift")
    def get_cross_model_drift() -> dict[str, Any]:
        return _loader().load_cross_model_drift_comparison()

    @api.get("/api/overview")
    def get_overview(model_id: Optional[str] = Query(default=None)) -> dict[str, Any]:
        return _loader(model_id).load_overview()

    @api.get("/api/drift")
    def get_drift(
        window_id: Optional[str] = Query(default=None),
        feature_name: Optional[str] = Query(default=None),
        model_id: Optional[str] = Query(default=None),
    ) -> dict[str, Any]:
        loader = _loader(model_id)
        payload = loader.load_drift_data(window_id=window_id)
        if feature_name:
            payload["feature_comparison"] = loader.load_feature_comparison(
                feature_name=feature_name,
                window_id=window_id,
            )
        return payload

    @api.get("/api/predictions")
    def get_predictions(
        window_id: Optional[str] = Query(default=None),
        include_probabilities: bool = Query(default=False),
        model_id: Optional[str] = Query(default=None),
    ) -> dict[str, Any]:
        payload = _loader(model_id).load_prediction_drift_data(window_id=window_id)
        if not include_probabilities:
            payload["reference_probability_count"] = len(payload.pop("reference_probabilities", []))
            payload["incoming_probability_count"] = len(payload.pop("incoming_probabilities", []))
        return payload

    @api.get("/api/quality")
    def get_quality(
        window_id: Optional[str] = Query(default=None),
        model_id: Optional[str] = Query(default=None),
    ) -> dict[str, Any]:
        return _loader(model_id).load_data_quality_data(window_id=window_id)

    @api.get("/api/performance")
    def get_performance(
        window_id: Optional[str] = Query(default=None),
        model_id: Optional[str] = Query(default=None),
    ) -> dict[str, Any]:
        return _loader(model_id).load_performance_data(window_id=window_id)

    @api.get("/api/labels")
    def get_labels(
        store_id: Optional[str] = Query(default=None),
        model_id: Optional[str] = Query(default=None),
    ) -> dict[str, Any]:
        return _loader(model_id).load_label_monitoring_data(store_id=store_id)

    @api.get("/api/alerts")
    def get_alerts(
        status: Optional[str] = Query(default=None),
        severity: Optional[str] = Query(default=None),
        pipeline_id: Optional[str] = Query(default=None),
        model_id: Optional[str] = Query(default=None),
        scope_model_id: Optional[str] = Query(default=None),
        start_date: Optional[str] = Query(default=None),
        end_date: Optional[str] = Query(default=None),
    ) -> dict[str, Any]:
        return _loader(scope_model_id or model_id).load_alerts_and_diagnostics(
            status_filter=status,
            severity_filter=severity,
            pipeline_filter=pipeline_id,
            model_filter=model_id,
            start_date=start_date,
            end_date=end_date,
        )

    @api.get("/api/diagnostics")
    def get_diagnostics(
        alert_id: Optional[str] = Query(default=None),
        model_id: Optional[str] = Query(default=None),
    ) -> dict[str, Any]:
        loader = _loader(model_id)
        alerts_bundle = loader.load_alerts_and_diagnostics()
        recs_bundle = loader.load_recommendations(alert_id=alert_id)
        selected = recs_bundle.get("selected_alert")
        return {
            "selected_alert": selected,
            "diagnostic_report": (selected or {}).get("diagnostic_report"),
            "recommendations": recs_bundle.get("recommendations", []),
            "advisory_only": True,
            "total_diagnostic_reports": sum(
                1 for a in alerts_bundle["alerts"] if a.get("diagnostic_report")
            ),
            "provenance": recs_bundle.get("provenance"),
        }

    return api


app = create_api_app()
