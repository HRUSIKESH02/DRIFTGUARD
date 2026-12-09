"""Comprehensive Phase 9 unit & integration tests for DriftGuard dashboard & API."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from fastapi.testclient import TestClient

from api.app import create_api_app
from dashboard.components.charts import (
    build_alert_distribution_chart,
    build_alert_timeline_chart,
    build_categorical_feature_distribution_chart,
    build_confusion_matrix_heatmap,
    build_diagnostic_rank_chart,
    build_drifted_donut_chart,
    build_event_timeline_chart,
    build_feature_drift_bar_chart,
    build_feature_issue_comparison_chart,
    build_label_coverage_gauge_chart,
    build_label_delay_histogram,
    build_matched_vs_pending_chart,
    build_missing_values_chart,
    build_numerical_feature_distribution_chart,
    build_performance_comparison_chart,
    build_performance_trend_chart,
    build_prediction_distribution_chart,
    build_probability_histogram_chart,
    build_quality_issue_distribution_chart,
    build_significance_comparison_chart,
)
from dashboard.config import DASHBOARD_PAGES, PROJECT_ROOT
from dashboard.data_loader import DriftGuardDashboardDataLoader


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_minimal_config(root: Path) -> Path:
    cfg = {
        "project_name": "DriftGuard-Test",
        "environment": "test",
        "paths": {
            "reference_data_dir": "data/reference",
            "incoming_data_dir": "data/incoming",
            "models_dir": "models",
            "experiments_dir": "experiments",
            "logs_dir": "logs",
        },
        "logging": {"level": "INFO", "log_to_file": False, "log_file_name": "test.log", "max_bytes": 1024, "backup_count": 1},
        "data": {
            "dataset_name": "ibm_telco_churn",
            "reference_file": "data/reference/WA_Fn-UseC_-Telco-Customer-Churn.csv",
            "target_column": "Churn",
            "id_column": "customerID",
            "strict_schema": True,
            "allow_missing_total_charges": True,
        },
        "model": {
            "adapter_type": "sklearn",
            "model_name": "baseline_churn_model",
            "model_path": "models/baseline_model.joblib",
            "task_type": "classification",
        },
        "streaming": {
            "predictions_output_file": "data/incoming/stream_predictions.jsonl",
            "labels_output_file": "data/incoming/stream_labels.jsonl",
            "failed_events_file": "data/incoming/stream_failed_events.jsonl",
        },
        "labels": {"store_db_path": "data/incoming/driftguard_labels.db"},
        "alerting": {"alert_history_db_path": "data/incoming/driftguard_alerts.db"},
    }
    cfg_path = root / "configs" / "default_config.json"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    return cfg_path


class TestDashboardDataLoaderAndIntegrity(unittest.TestCase):
    """Tests read-only data loading, edge cases, missing/corrupt data, and immutability."""

    def test_real_outputs_load_cleanly_and_remain_unmodified(self) -> None:
        preserved_files = [
            PROJECT_ROOT / "data/incoming/stream_predictions.jsonl",
            PROJECT_ROOT / "data/incoming/stream_labels.jsonl",
            PROJECT_ROOT / "experiments/phase4_inputs/baseline_stream/stream_predictions.jsonl",
            PROJECT_ROOT / "experiments/phase4_inputs/baseline_stream/stream_labels.jsonl",
            PROJECT_ROOT / "experiments/phase4_drift_experiments.json",
            PROJECT_ROOT / "experiments/phase5_label_experiments.json",
            PROJECT_ROOT / "experiments/phase6_escalation_experiments.json",
            PROJECT_ROOT / "experiments/phase7_diagnostic_experiments.json",
        ]
        before_hashes = {p: _sha256(p) for p in preserved_files}

        loader = DriftGuardDashboardDataLoader(project_root=PROJECT_ROOT)
        overview = loader.load_overview()
        if overview.get("is_live"):
            self.assertGreaterEqual(overview["kpis"]["total_events_processed"], 200)
            self.assertGreaterEqual(overview["kpis"]["successful_predictions"], 200)
            self.assertGreaterEqual(overview["kpis"]["failed_events"], 0)
        else:
            self.assertEqual(overview["kpis"]["total_events_processed"], 200)
            self.assertEqual(overview["kpis"]["successful_predictions"], 200)
            self.assertEqual(overview["kpis"]["failed_events"], 0)
        self.assertIn(overview["kpis"]["current_alert_status"], {"NORMAL", "WARNING", "CRITICAL", "INSUFFICIENT_EVIDENCE"})

        drift = loader.load_drift_data("exp_2_numerical_shift")
        self.assertEqual(drift["summary"]["window_id"], "exp_2_numerical_shift")
        self.assertGreater(drift["summary"]["fdr_drifted_count"], 0)
        # Ensure BH-FDR q-value differs from or >= raw p-value across multi-feature checks
        p_vals = [f["p_value"] for f in drift["features"] if f["p_value"] is not None]
        q_vals = [f["fdr_q_value"] for f in drift["features"] if f["fdr_q_value"] is not None]
        self.assertEqual(len(p_vals), len(q_vals))
        self.assertTrue(all(q >= p - 1e-12 for p, q in zip(p_vals, q_vals)))

        # Real feature distribution for preserved Phase 3 window vs synthetic window
        cmp_real = loader.load_feature_comparison("MonthlyCharges", window_id="exp_1_reference_like")
        self.assertTrue(cmp_real["incoming_distribution_available"])
        self.assertGreater(len(cmp_real["reference_values"]), 1000)
        self.assertEqual(len(cmp_real["incoming_values"]), 200)

        cmp_synth = loader.load_feature_comparison("MonthlyCharges", window_id="exp_2_numerical_shift")
        self.assertFalse(cmp_synth["incoming_distribution_available"])

        perf_insuff = loader.load_performance_data("exp_9_insufficient_labeled_samples")
        self.assertFalse(perf_insuff["evidence_sufficient"])
        self.assertEqual(perf_insuff["status"], "INSUFFICIENT_EVIDENCE")
        self.assertNotIn("accuracy", perf_insuff["evaluation_metrics"])

        lbl = loader.load_label_monitoring_data("exp_2_fixed_delay")
        self.assertEqual(lbl["availability"]["total_predictions"], 200)
        self.assertEqual(len(lbl["delay_seconds"]), 200)

        after_hashes = {p: _sha256(p) for p in preserved_files}
        self.assertEqual(before_hashes, after_hashes)

    def test_missing_empty_and_corrupted_jsonl_files_handled_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = _write_minimal_config(root)
            inc_dir = root / "data" / "incoming"
            inc_dir.mkdir(parents=True, exist_ok=True)
            # Mix valid JSONL line with corrupted line and non-dict JSON line
            valid_line = json.dumps(
                {
                    "event_id": "evt-1",
                    "event_timestamp": "2026-11-26T00:00:00+00:00",
                    "processing_timestamp": "2026-11-26T00:00:01+00:00",
                    "customer_features": {"tenure": 12},
                    "prediction": 0,
                }
            )
            (inc_dir / "stream_predictions.jsonl").write_text(
                f"{valid_line}\n{{broken-json\n[1, 2, 3]\n",
                encoding="utf-8",
            )
            (inc_dir / "stream_labels.jsonl").write_text("", encoding="utf-8")

            loader = DriftGuardDashboardDataLoader(project_root=root, config_path=cfg_path)
            overview = loader.load_overview()
            self.assertEqual(overview["kpis"]["successful_predictions"], 1)
            self.assertTrue(any("corrupted" in w.lower() for w in overview["provenance"]["warnings"]))

            pred_data = loader.load_prediction_drift_data()
            self.assertFalse(pred_data["supports_probabilities"])
            self.assertIn("probability", pred_data["probability_note"].lower())

    def test_alert_filtering_and_sqlite_alerts_and_recommendations(self) -> None:
        loader = DriftGuardDashboardDataLoader(project_root=PROJECT_ROOT)
        all_alerts = loader.load_alerts_and_diagnostics()
        self.assertGreaterEqual(len(all_alerts["alerts"]), 6)

        crit_only = loader.load_alerts_and_diagnostics(status_filter="CRITICAL")
        self.assertTrue(len(crit_only["alerts"]) >= 1)
        self.assertTrue(all(a["status"] == "CRITICAL" for a in crit_only["alerts"]))

        recs = loader.load_recommendations(alert_id=crit_only["alerts"][0]["alert_id"])
        self.assertTrue(recs["advisory_only"])
        self.assertGreater(len(recs["recommendations"]), 0)
        for item in recs["recommendations"]:
            self.assertIn("recommendation", item)
            self.assertIn("reason", item)
            self.assertIn("next_investigation_step", item)

        # Also verify SQLite alert history integration in isolated temp root
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = _write_minimal_config(root)
            db_path = root / "data" / "incoming" / "driftguard_alerts.db"
            db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(db_path))
            conn.execute(
                """
                CREATE TABLE alert_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    alert_id TEXT UNIQUE NOT NULL,
                    pipeline_id TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    batch_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    status TEXT NOT NULL,
                    previous_status TEXT,
                    transition TEXT,
                    severity TEXT NOT NULL,
                    is_duplicate_ongoing INTEGER NOT NULL,
                    consecutive_windows_in_state INTEGER NOT NULL,
                    triggering_signals_json TEXT NOT NULL,
                    missing_evidence_json TEXT NOT NULL,
                    requires_retraining_review INTEGER NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            payload = {
                "alert_id": "sql-alert-1",
                "batch_id": "win-sqlite-1",
                "timestamp": "2026-11-26T01:00:00+00:00",
                "pipeline_id": "pipe_alpha",
                "model_id": "xgb_v2",
                "status": "WARNING",
                "severity": "medium",
                "triggering_signals": ["data_drift"],
                "requires_retraining_review": False,
            }
            conn.execute(
                """
                INSERT INTO alert_history (
                    alert_id, pipeline_id, model_id, batch_id, timestamp,
                    status, previous_status, transition, severity, is_duplicate_ongoing,
                    consecutive_windows_in_state, triggering_signals_json,
                    missing_evidence_json, requires_retraining_review, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, NULL, NULL, ?, 0, 1, '["data_drift"]', '[]', 0, ?)
                """,
                ("sql-alert-1", "pipe_alpha", "xgb_v2", "win-sqlite-1", "2026-11-26T01:00:00+00:00", "WARNING", "medium", json.dumps(payload)),
            )
            conn.commit()
            conn.close()

            isolated_loader = DriftGuardDashboardDataLoader(project_root=root, config_path=cfg_path)
            filtered = isolated_loader.load_alerts_and_diagnostics(
                pipeline_filter="pipe_alpha",
                model_filter="xgb_v2",
                start_date="2026-11-26T00:00:00+00:00",
                end_date="2026-11-26T02:00:00+00:00",
            )
            self.assertEqual(len(filtered["alerts"]), 1)
            self.assertEqual(filtered["alerts"][0]["alert_id"], "sql-alert-1")


class TestDashboardChartsAndComponents(unittest.TestCase):
    """Tests Plotly chart generation across real, multiclass, missing-proba, and empty inputs."""

    def test_all_chart_builders_handle_empty_and_multiclass_inputs(self) -> None:
        # Empty states never throw and return valid Plotly figures
        for fig in (
            build_event_timeline_chart([]),
            build_prediction_distribution_chart({}, {}),
            build_alert_distribution_chart({}),
            build_alert_timeline_chart([], []),
            build_feature_drift_bar_chart([]),
            build_significance_comparison_chart([]),
            build_drifted_donut_chart(0, 0, 0),
            build_numerical_feature_distribution_chart("MonthlyCharges", [], []),
            build_categorical_feature_distribution_chart("Contract", [], []),
            build_probability_histogram_chart([], []),
            build_missing_values_chart({}),
            build_quality_issue_distribution_chart({}),
            build_feature_issue_comparison_chart({}, {}, {}),
            build_performance_comparison_chart({}, {}, evidence_sufficient=False),
            build_performance_trend_chart([]),
            build_confusion_matrix_heatmap(None),
            build_label_coverage_gauge_chart(None),
            build_label_delay_histogram([]),
            build_diagnostic_rank_chart([]),
        ):
            self.assertTrue(hasattr(fig, "data"))

        # Multiclass 3x3 confusion matrix heatmap
        mc_fig = build_confusion_matrix_heatmap(
            [[30, 5, 2], [4, 28, 3], [1, 6, 25]],
            class_labels=["Low", "Medium", "High"],
        )
        self.assertEqual(len(mc_fig.data), 1)
        self.assertEqual(mc_fig.layout.title.text, "Confusion Matrix (3x3)")

        # Populated diagnostic rank chart
        diag_fig = build_diagnostic_rank_chart(
            [{"feature_name": "MonthlyCharges", "feature_type": "numerical", "rank_score": 0.62, "effect_size": 0.41, "fdr_q_value": 1e-10}]
        )
        self.assertEqual(len(diag_fig.data), 1)
        matched_fig = build_matched_vs_pending_chart(150, 50, 2, 1, 0)
        self.assertEqual(len(matched_fig.data), 1)


class TestReadOnlyFastAPIService(unittest.TestCase):
    """Tests optional read-only FastAPI endpoints."""

    def test_all_readonly_endpoints_return_200_and_real_data(self) -> None:
        api = create_api_app(project_root=PROJECT_ROOT)
        client = TestClient(api)

        health = client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertTrue(health.json()["read_only"])

        for route in (
            "/api/overview",
            "/api/drift?feature_name=MonthlyCharges",
            "/api/predictions",
            "/api/quality",
            "/api/performance",
            "/api/labels",
            "/api/alerts?status=CRITICAL",
            "/api/diagnostics",
        ):
            resp = client.get(route)
            self.assertEqual(resp.status_code, 200, f"Route failed: {route}")


class TestStreamlitAppSmoke(unittest.TestCase):
    """Runs Streamlit's built-in headless AppTest across all 9 navigation pages."""

    def test_all_nine_dashboard_pages_render_without_exceptions(self) -> None:
        from streamlit.testing.v1 import AppTest

        app_file = PROJECT_ROOT / "dashboard" / "app.py"
        at = AppTest.from_file(str(app_file), default_timeout=30)
        at.run()
        self.assertFalse(at.exception, f"Overview raised exception: {at.exception}")

        for page_name in DASHBOARD_PAGES:
            at.radio(key="dg_nav_page").set_value(page_name).run()
            self.assertFalse(at.exception, f"Page '{page_name}' raised exception: {at.exception}")


if __name__ == "__main__":
    unittest.main()
