"""Comprehensive tests for LiveMonitoringRunner and live-first dashboard integration."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import shutil
import threading
import time
import unittest

import pandas as pd

from dashboard.config import PROJECT_ROOT
from dashboard.data_loader import DriftGuardDashboardDataLoader, reset_live_monitoring_data
from src.alerts import AlertStatus
from src.core import ConfigManager
from src.data import TelcoChurnDataLoader
from src.streaming import LiveMonitoringRunner


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_isolated_project(tmp_root: Path) -> tuple[Path, Path]:
    """Create a lightweight isolated project root referencing real read-only Telco/model artifacts."""
    cfg_mgr = ConfigManager(project_root=PROJECT_ROOT)
    base_cfg = cfg_mgr.load(PROJECT_ROOT / "configs" / "default_config.json")
    raw = base_cfg.to_dict()

    # Point read-only heavy assets to real workspace artifacts, but isolate all outputs to tmp_root
    live_dir = tmp_root / "data" / "live"
    inc_dir = tmp_root / "data" / "incoming"
    exp_dir = tmp_root / "experiments"
    logs_dir = tmp_root / "logs"
    live_dir.mkdir(parents=True, exist_ok=True)
    inc_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    # Copy baseline_evaluation.json and phase5 snapshot into temp experiments/ to test live precedence
    shutil.copy2(PROJECT_ROOT / "experiments" / "baseline_evaluation.json", exp_dir / "baseline_evaluation.json")
    shutil.copy2(PROJECT_ROOT / "experiments" / "phase5_label_experiments.json", exp_dir / "phase5_label_experiments.json")
    shutil.copy2(PROJECT_ROOT / "experiments" / "phase4_drift_experiments.json", exp_dir / "phase4_drift_experiments.json")

    raw["project_root"] = str(tmp_root)
    raw["paths"] = {
        "reference_data_dir": str((PROJECT_ROOT / "data" / "reference").resolve()),
        "incoming_data_dir": str(inc_dir),
        "models_dir": str((PROJECT_ROOT / "models").resolve()),
        "experiments_dir": str(exp_dir),
        "logs_dir": str(logs_dir),
    }
    raw["logging"]["log_to_file"] = False
    raw["streaming"]["predictions_output_file"] = str(inc_dir / "stream_predictions.jsonl")
    raw["streaming"]["labels_output_file"] = str(inc_dir / "stream_labels.jsonl")
    raw["streaming"]["failed_events_file"] = str(inc_dir / "stream_failed_events.jsonl")
    raw["labels"]["store_db_path"] = str(inc_dir / "driftguard_labels.db")
    raw["alerting"]["alert_history_db_path"] = str(inc_dir / "driftguard_alerts.db")
    raw["live"] = {
        "live_data_dir": str(live_dir),
        "predictions_output_file": str(live_dir / "stream_predictions.jsonl"),
        "labels_output_file": str(live_dir / "stream_labels.jsonl"),
        "failed_events_file": str(live_dir / "stream_failed_events.jsonl"),
        "labels_db_path": str(live_dir / "driftguard_labels.db"),
        "alerts_db_path": str(live_dir / "driftguard_alerts.db"),
        "monitoring_state_file": str(live_dir / "live_monitoring_state.jsonl"),
        "pipeline_id": "live_test_pipeline",
        "model_id": "live_test_model",
        "default_mode": "finite",
        "batch_size": 20,
        "monitoring_window_size": 40,
        "arrival_interval_seconds": 0.0,
        "max_records": 80,
        "label_delay_batches": 1,
        "label_arrival_ratio": 0.85,
        "out_of_order_labels": True,
    }

    cfg_path = tmp_root / "configs" / "live_test_config.json"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    return tmp_root, cfg_path


class TestLivePipelineAndDashboardIntegration(unittest.TestCase):
    """End-to-end verification of LiveMonitoringRunner, live SQLite labels, alerts, and dashboard precedence."""

    def test_finite_live_run_delayed_labels_duplicates_recalculation_and_dashboard_precedence(self) -> None:
        import tempfile

        preserved_files = [
            PROJECT_ROOT / "data/incoming/stream_predictions.jsonl",
            PROJECT_ROOT / "data/incoming/stream_labels.jsonl",
            PROJECT_ROOT / "experiments/phase4_drift_experiments.json",
            PROJECT_ROOT / "experiments/phase5_label_experiments.json",
            PROJECT_ROOT / "experiments/phase6_escalation_experiments.json",
            PROJECT_ROOT / "experiments/phase7_diagnostic_experiments.json",
        ]
        before_hashes = {p: _sha256(p) for p in preserved_files}

        with tempfile.TemporaryDirectory() as tmp:
            root, cfg_path = _make_isolated_project(Path(tmp))
            config = ConfigManager(project_root=root).load(cfg_path)

            with LiveMonitoringRunner(
                config=config,
                mode="finite",
                batch_size=20,
                window_size=40,
                interval_seconds=0.0,
                max_records=80,
                label_delay_batches=1,
                label_arrival_ratio=0.75,
                out_of_order_labels=True,
                random_state=42,
            ) as runner:
                summary = runner.run(flush_remaining_labels_on_end=False)

                self.assertEqual(summary.total_events_received, 80)
                self.assertEqual(summary.total_predictions_persisted, 80)
                self.assertEqual(summary.windows_evaluated, 2)
                self.assertTrue(summary.is_replayed_test_data)
                self.assertGreater(summary.pending_labels, 0)
                self.assertGreater(summary.labels_matched, 30)
                self.assertIsNotNone(summary.latest_accuracy)
                self.assertIsNotNone(summary.latest_f1_score)

                # Verify predictions + labels + state + DBs persisted ONLY in data/live/
                self.assertTrue((root / "data/live/stream_predictions.jsonl").exists())
                self.assertTrue((root / "data/live/stream_labels.jsonl").exists())
                self.assertTrue((root / "data/live/driftguard_labels.db").exists())
                self.assertTrue((root / "data/live/driftguard_alerts.db").exists())
                self.assertTrue((root / "data/live/live_monitoring_state.jsonl").exists())

                # Verify duplicate label protection & dynamic metric recalculation on new arriving labels
                pending = runner.label_store.get_pending_predictions()
                self.assertGreater(len(pending), 0)
                matched_existing = runner.label_store.get_matched_records()
                dup_event = matched_existing[0]

                future_ts = (datetime.now(timezone.utc) + timedelta(seconds=5)).isoformat()
                submissions = [
                    # Duplicate submission must be ignored
                    {"event_id": dup_event.event_id, "ground_truth_label": "Yes", "arrival_timestamp": future_ts},
                ]
                # Deliberately submit wrong ground truth for all remaining pending events to force metric shift
                for p in pending:
                    flipped = 0 if int(p.prediction) == 1 else 1
                    submissions.append({"event_id": p.event_id, "ground_truth_label": flipped, "arrival_timestamp": future_ts})

                ingest_res, new_state = runner.submit_external_labels(submissions, evaluate_after=True)
                self.assertEqual(ingest_res.duplicate, 1)
                self.assertEqual(ingest_res.matched, len(pending))
                self.assertIsNotNone(new_state)
                new_acc = new_state["evaluation_metrics"]["accuracy"]
                self.assertNotAlmostEqual(new_acc, summary.latest_accuracy, places=4)

            # Verify Dashboard DataLoader prioritizes LIVE data over Phase 5 historical snapshot (0.780 / 0.542)
            loader = DriftGuardDashboardDataLoader(project_root=root, config_path=cfg_path)
            self.assertTrue(loader.is_live_active())
            overview = loader.load_overview()
            self.assertEqual(overview["data_mode"], "LIVE")
            self.assertTrue(overview["is_live"])
            self.assertEqual(overview["kpis"]["total_events_processed"], 80)
            self.assertEqual(overview["kpis"]["pending_labels"], 0)
            self.assertAlmostEqual(overview["kpis"]["label_coverage_pct"], 100.0, places=2)
            self.assertAlmostEqual(overview["kpis"]["current_performance"]["accuracy"], new_acc, places=4)
            # Confirm NOT pinned to static Phase 5 0.780
            self.assertNotAlmostEqual(overview["kpis"]["current_performance"]["accuracy"], 0.78, places=4)

            perf = loader.load_performance_data()
            self.assertEqual(perf["data_mode"], "LIVE")
            self.assertTrue(perf["window_id"].startswith("live:"))

            lbl_mon = loader.load_label_monitoring_data()
            self.assertEqual(lbl_mon["store_id"], "live_labels_db")
            self.assertEqual(lbl_mon["data_mode"], "LIVE")
            self.assertEqual(lbl_mon["availability"]["duplicate_labels"], 1)

            alerts_bundle = loader.load_alerts_and_diagnostics()
            self.assertGreaterEqual(alerts_bundle["live_alerts_count"], 1)

        after_hashes = {p: _sha256(p) for p in preserved_files}
        self.assertEqual(before_hashes, after_hashes)

    def test_insufficient_evidence_live_drift_and_restart_append_safety(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root, cfg_path = _make_isolated_project(Path(tmp))
            config = ConfigManager(project_root=root).load(cfg_path)

            # 1. Insufficient evidence when label_arrival_ratio=0.0
            with LiveMonitoringRunner(
                config=config,
                mode="finite",
                batch_size=20,
                window_size=40,
                interval_seconds=0.0,
                max_records=40,
                label_arrival_ratio=0.0,
            ) as runner_empty_lbl:
                sum_insuff = runner_empty_lbl.run()
                self.assertEqual(sum_insuff.labels_matched, 0)
                self.assertEqual(sum_insuff.pending_labels, 40)
                self.assertIsNone(sum_insuff.latest_accuracy)
                self.assertEqual(sum_insuff.latest_alert_status, AlertStatus.INSUFFICIENT_EVIDENCE.value)

            loader = DriftGuardDashboardDataLoader(project_root=root, config_path=cfg_path)
            perf_insuff = loader.load_performance_data()
            self.assertEqual(perf_insuff["status"], "INSUFFICIENT_EVIDENCE")
            self.assertFalse(perf_insuff["evidence_sufficient"])

            # 2. Restart with shifted data -> appends cleanly & detects live covariate drift
            raw_df, _ = TelcoChurnDataLoader(
                file_path=PROJECT_ROOT / "data" / "reference" / "WA_Fn-UseC_-Telco-Customer-Churn.csv",
                require_target=True,
            ).load_and_validate()
            shifted = raw_df.iloc[:40].copy()
            shifted["MonthlyCharges"] = pd.to_numeric(shifted["MonthlyCharges"]) + 45.0
            shifted["Contract"] = "Month-to-month"

            with LiveMonitoringRunner(
                config=config,
                mode="finite",
                batch_size=20,
                window_size=40,
                interval_seconds=0.0,
                max_records=40,
                label_delay_batches=0,
                label_arrival_ratio=1.0,
                source_dataset=shifted,
            ) as runner_restarted:
                sum_2 = runner_restarted.run(flush_remaining_labels_on_end=True)
                self.assertEqual(sum_2.window_ids, ["live_win_0002"])
                self.assertEqual(sum_2.total_predictions_persisted, 40)

            # Predictions file should have 40 + 40 = 80 lines (append-only, restart-safe)
            pred_lines = [
                l for l in (root / "data/live/stream_predictions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
            ]
            self.assertEqual(len(pred_lines), 80)

            drift_bundle = loader.load_drift_data("live:live_win_0002")
            self.assertGreater(drift_bundle["summary"]["fdr_drifted_count"], 0)
            feat_names = {f["feature_name"] for f in drift_bundle["features"] if f["fdr_detected"]}
            self.assertIn("MonthlyCharges", feat_names)

    def test_continuous_mode_graceful_shutdown(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root, cfg_path = _make_isolated_project(Path(tmp))
            config = ConfigManager(project_root=root).load(cfg_path)

            with LiveMonitoringRunner(
                config=config,
                mode="continuous",
                batch_size=15,
                window_size=30,
                interval_seconds=0.05,
                max_records=None,
                label_delay_batches=0,
                label_arrival_ratio=1.0,
            ) as runner:
                def _stop_soon() -> None:
                    time.sleep(0.25)
                    runner.stop()

                t = threading.Thread(target=_stop_soon, daemon=True)
                t.start()
                summary = runner.run(flush_remaining_labels_on_end=True)
                t.join(timeout=2.0)

                self.assertTrue(summary.stopped_early)
                self.assertGreater(summary.total_events_received, 0)
                self.assertGreaterEqual(summary.windows_evaluated, 1)

    def test_reset_live_monitoring_data_and_rolling_retention(self) -> None:
        import tempfile
        from src.streaming.live_runner import _enforce_jsonl_retention

        with tempfile.TemporaryDirectory() as tmp:
            root, cfg_path = _make_isolated_project(Path(tmp))
            config = ConfigManager(project_root=root).load(cfg_path)

            # Populate isolated live files via finite run
            with LiveMonitoringRunner(
                config=config,
                mode="finite",
                batch_size=20,
                window_size=40,
                interval_seconds=0.0,
                max_records=40,
                label_delay_batches=0,
                label_arrival_ratio=1.0,
            ) as runner:
                runner.run(flush_remaining_labels_on_end=True)

            self.assertTrue((root / "data/live/stream_predictions.jsonl").exists())
            self.assertTrue((root / "data/live/driftguard_labels.db").exists())

            # Preserved historical/reference files must remain untouched on reset
            ref_before = _sha256(root / "experiments/baseline_evaluation.json")
            res = reset_live_monitoring_data(project_root=root, config_path=cfg_path, wait_seconds=0.5)
            self.assertTrue(res["immediate_complete"])
            self.assertGreater(res["deleted_files"], 0)
            self.assertFalse((root / "data/live/stream_predictions.jsonl").exists())
            self.assertFalse((root / "data/live/driftguard_labels.db").exists())
            self.assertEqual(ref_before, _sha256(root / "experiments/baseline_evaluation.json"))

            # Verify rolling JSONL retention trims oversized logs safely to newest lines
            big_jsonl = root / "data/live/retention_test.jsonl"
            big_jsonl.write_text(
                "\n".join(json.dumps({"i": i, "pad": "x" * 240}) for i in range(60)) + "\n",
                encoding="utf-8",
            )
            _enforce_jsonl_retention(big_jsonl, max_lines=40, keep_lines=15)
            kept = [json.loads(ln)["i"] for ln in big_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(kept, list(range(45, 60)))

    def test_dynamic_stream_varies_metrics_and_tracks_window_deltas(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root, cfg_path = _make_isolated_project(Path(tmp))
            config = ConfigManager(project_root=root).load(cfg_path)

            for _ in range(6):
                with LiveMonitoringRunner(
                    config=config,
                    mode="finite",
                    batch_size=50,
                    window_size=200,
                    interval_seconds=0.0,
                    max_records=200,
                    dynamic_stream=True,
                ) as runner:
                    summary = runner.run(flush_remaining_labels_on_end=True)
                    self.assertFalse(summary.is_replayed_test_data)
                    self.assertEqual(summary.total_failed_events, 0)

            loader = DriftGuardDashboardDataLoader(project_root=root, config_path=cfg_path)
            overview = loader.load_overview()
            self.assertEqual(overview["window_count"], 6)
            trend = overview["performance_trend"]
            self.assertEqual(len(trend), 6)
            f1_vals = [float(t["f1_score"]) for t in trend]
            acc_vals = [float(t["accuracy"]) for t in trend]
            # Varied synthetic regimes must fluctuate (both non-constant and >= 0.05 spread)
            self.assertGreater(max(f1_vals) - min(f1_vals), 0.05)
            self.assertGreater(max(acc_vals) - min(acc_vals), 0.05)
            cur_perf = overview["kpis"]["current_performance"]
            self.assertIsNotNone(cur_perf["previous_f1_score"])
            self.assertIsNotNone(cur_perf["f1_delta"])
            self.assertIsNotNone(cur_perf["accuracy_delta"])


if __name__ == "__main__":
    unittest.main()
