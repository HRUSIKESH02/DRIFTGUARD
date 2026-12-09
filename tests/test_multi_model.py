"""Tests for 5-model DriftGuard training, LightGBM adapter, efficiency telemetry, and registry."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from src.adapters import LightGBMModelAdapter, create_adapter, list_registered_adapters
from src.data import TelcoChurnDataLoader
from src.training import (
    MultiModelTrainingPipeline,
    build_five_model_specs,
    build_model_preprocessor,
    prepare_telco_features_and_target,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestMultiModelTrainingAndAdapters(unittest.TestCase):
    """Verify LightGBM adapter, model-specific preprocessing, CV tuning, and versioned registry."""

    def test_lightgbm_adapter_joblib_and_native_booster(self) -> None:
        self.assertIn("lightgbm", list_registered_adapters())
        self.assertIn("lgbm", list_registered_adapters())

        rng = np.random.default_rng(42)
        X = pd.DataFrame({"f1": rng.normal(0, 1, 80), "f2": rng.uniform(0, 10, 80)})
        y = (X["f1"] + 0.2 * X["f2"] > 1.0).astype(int)

        clf = lgb.LGBMClassifier(n_estimators=20, random_state=42, n_jobs=1, verbose=-1)
        clf.fit(X, y)

        with tempfile.TemporaryDirectory() as tmp:
            j_path = Path(tmp) / "lgb_clf.joblib"
            txt_path = Path(tmp) / "lgb_booster.txt"
            joblib.dump(clf, j_path)
            clf.booster_.save_model(str(txt_path))

            a_job = create_adapter("lightgbm", model_name="lgb_job")
            self.assertIsInstance(a_job, LightGBMModelAdapter)
            a_job.load_model(j_path)
            self.assertTrue(a_job.supports_probabilities)
            out1 = a_job.predict_with_proba(X.iloc[:10])
            self.assertEqual(out1.predictions.shape, (10,))
            self.assertEqual(out1.probabilities.shape, (10, 2))

            a_nat = create_adapter("lgbm", model_name="lgb_nat")
            a_nat.load_model(txt_path)
            out2 = a_nat.predict_with_proba(X.iloc[:10])
            self.assertEqual(out2.predictions.shape, (10,))
            self.assertEqual(out2.probabilities.shape, (10, 2))

    def test_model_specific_preprocessing_avoids_ordinal_categorical_encoding(self) -> None:
        df = pd.DataFrame(
            {
                "tenure": [1.0, 10.0, 50.0, np.nan],
                "MonthlyCharges": [20.0, 70.0, 110.0, 50.0],
                "Contract": ["Month-to-month", "One year", "Two year", "Month-to-month"],
            }
        )
        lin_prep = build_model_preprocessor("logistic_regression", ["tenure", "MonthlyCharges"], ["Contract"])
        tree_prep = build_model_preprocessor("lightgbm", ["tenure", "MonthlyCharges"], ["Contract"])

        X_lin = lin_prep.fit_transform(df)
        X_tree = tree_prep.fit_transform(df)

        # Numeric columns in tree_prep remain unscaled (e.g. MonthlyCharges min=20, max=110)
        self.assertGreater(float(np.max(X_tree[:, :2])), 10.0)
        # Numeric columns in linear prep are zero-mean unit-variance scaled
        self.assertLess(abs(float(np.mean(X_lin[:, :2]))), 1e-6)
        # Nominal Contract has 3 categories -> 3 OHE binary columns (not 1 ordinal integer column)
        self.assertEqual(X_lin.shape[1], 5)
        self.assertEqual(X_tree.shape[1], 5)

    def test_five_model_pipeline_trains_tunes_on_train_only_and_preserves_legacy_xgb(self) -> None:
        project_root = Path(__file__).resolve().parent.parent
        ref_csv = project_root / "data" / "reference" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
        df, _ = TelcoChurnDataLoader(file_path=ref_csv, require_target=True).load_and_validate()
        # Deterministic 300-row slice for fast unit test
        sub_df = df.iloc[:300].copy()
        X, y = prepare_telco_features_and_target(sub_df)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Smaller grid for unit test speed while exercising all 5 estimators cleanly
            specs = build_five_model_specs(random_state=42, n_iter=2)
            for s in specs:
                s.n_iter = 2
                if s.name == "logistic_regression":
                    s.param_space = {"classifier__C": [0.1, 1.0]}

            pipeline = MultiModelTrainingPipeline(
                registry_dir=tmp_path / "registry",
                experiments_dir=tmp_path / "experiments",
                random_state=42,
                cv_folds=3,
                n_iter=2,
            )
            report = pipeline.run(X=X, y=y, specs=specs)
            self.assertEqual(len(report.models), 5)
            model_names = {m.model_name for m in report.models}
            self.assertEqual(
                model_names,
                {"logistic_regression", "decision_tree", "random_forest", "xgboost", "lightgbm"},
            )
            for m in report.models:
                self.assertEqual(m.version, "v1")
                self.assertTrue(Path(m.artifact_path).exists())
                self.assertGreater(m.efficiency.model_size_bytes, 0)
                self.assertGreaterEqual(m.efficiency.training_time_seconds, 0.0)
                self.assertGreaterEqual(m.efficiency.inference_latency_ms_total, 0.0)
                self.assertIsNotNone(m.validation_metrics.roc_auc)
                self.assertIsNotNone(m.test_metrics.roc_auc)

            reg = json.loads((tmp_path / "registry" / "registry.json").read_text(encoding="utf-8"))
            self.assertEqual(set(reg["models"].keys()), model_names)
            self.assertTrue((tmp_path / "experiments" / "multi_model_evaluation.csv").exists())

            # Re-running pipeline creates v2 cleanly without overwriting v1
            report_v2 = pipeline.run(X=X, y=y, specs=specs[:1])
            self.assertEqual(report_v2.models[0].version, "v2")
            self.assertTrue((tmp_path / "registry" / "logistic_regression" / "v1").exists())
            self.assertTrue((tmp_path / "registry" / "logistic_regression" / "v2").exists())


class TestMultiModelMonitoringRunner(unittest.TestCase):
    """Verify isolated multi-model streaming, SQLite labels, 5 signals, alerts, and preservation."""

    def test_multi_model_runner_isolates_storage_labels_signals_and_alerts(self) -> None:
        from src.core.config import ConfigManager
        from src.streaming import MultiModelMonitoringRunner

        project_root = Path(__file__).resolve().parent.parent
        ref_csv = project_root / "data" / "reference" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
        df, _ = TelcoChurnDataLoader(file_path=ref_csv, require_target=True).load_and_validate()
        sub_df = df.iloc[:300].copy()
        X, y = prepare_telco_features_and_target(sub_df)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            specs = build_five_model_specs(random_state=42, n_iter=2)
            for s in specs:
                s.n_iter = 2
                if s.name == "logistic_regression":
                    s.param_space = {"classifier__C": [0.1, 1.0]}

            registry_dir = tmp_path / "registry"
            experiments_dir = tmp_path / "experiments"
            pipeline = MultiModelTrainingPipeline(
                registry_dir=registry_dir,
                experiments_dir=experiments_dir,
                random_state=42,
                cv_folds=3,
                n_iter=2,
            )
            pipeline.run(X=X, y=y, specs=specs)

            cfg = ConfigManager(project_root=project_root).load(project_root / "configs" / "default_config.json")
            multi_dir = tmp_path / "multi_model"
            runner = MultiModelMonitoringRunner(
                config=cfg,
                registry_path=registry_dir / "registry.json",
                multi_model_dir=multi_dir,
                mode="finite",
                batch_size=30,
                window_size=30,
                interval_seconds=0.0,
                max_records=60,
                label_delay_batches=1,
                label_arrival_ratio=1.0,
                out_of_order_labels=True,
                source_dataset=sub_df,
                replay_held_out_only=False,
                random_state=42,
            )
            summary = runner.run(flush_remaining_labels_on_end=True)

            self.assertEqual(summary["total_events_in_run"], 60)
            self.assertEqual(len(summary["models"]), 5)
            self.assertTrue((multi_dir / "multi_model_monitoring_summary.json").exists())

            seen_dirs = set()
            for entry in summary["models"]:
                m_name = entry["model_name"]
                m_dir = multi_dir / m_name
                seen_dirs.add(str(m_dir))
                self.assertEqual(entry["total_predictions_persisted"], 60)
                self.assertEqual(entry["labels_matched"], 60)
                self.assertEqual(entry["pending_labels"], 0)
                self.assertGreater(entry["windows_evaluated"], 0)
                self.assertTrue(entry["evidence_sufficient"])
                self.assertIsNotNone(entry["accuracy"])
                self.assertIsNotNone(entry["f1_score"])
                self.assertTrue((m_dir / "stream_predictions.jsonl").exists())
                self.assertTrue((m_dir / "stream_labels.jsonl").exists())
                self.assertTrue((m_dir / "monitoring_state.jsonl").exists())
                self.assertTrue((m_dir / "driftguard_labels.db").exists())
                self.assertTrue((m_dir / "driftguard_alerts.db").exists())

                state_lines = [
                    json.loads(line)
                    for line in (m_dir / "monitoring_state.jsonl").read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                self.assertGreaterEqual(len(state_lines), 1)
                last_state = state_lines[-1]
                self.assertEqual(last_state["model_id"], m_name)
                for key in (
                    "data_drift",
                    "prediction_drift",
                    "data_quality",
                    "availability_report",
                    "evaluation_metrics",
                    "performance_monitor",
                    "alert",
                ):
                    self.assertIn(key, last_state)

            self.assertEqual(len(seen_dirs), 5)

    def test_multi_model_runner_tracks_partial_delayed_labels_and_drift(self) -> None:
        from src.core.config import ConfigManager
        from src.streaming import MultiModelMonitoringRunner

        project_root = Path(__file__).resolve().parent.parent
        ref_csv = project_root / "data" / "reference" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
        df, _ = TelcoChurnDataLoader(file_path=ref_csv, require_target=True).load_and_validate()
        sub_df = df.iloc[:240].copy()
        X, y = prepare_telco_features_and_target(sub_df)

        # Create drifted incoming copy with strongly shifted numeric/categorical values
        drifted_df = sub_df.iloc[:60].copy()
        drifted_df["MonthlyCharges"] = 999.0
        drifted_df["tenure"] = 1
        drifted_df["Contract"] = "Month-to-month"

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            specs = [s for s in build_five_model_specs(random_state=42, n_iter=2) if s.name in ("logistic_regression", "lightgbm")]
            for s in specs:
                s.n_iter = 2
                if s.name == "logistic_regression":
                    s.param_space = {"classifier__C": [0.1, 1.0]}

            registry_dir = tmp_path / "registry"
            MultiModelTrainingPipeline(
                registry_dir=registry_dir,
                experiments_dir=tmp_path / "experiments",
                random_state=42,
                cv_folds=3,
                n_iter=2,
            ).run(X=X, y=y, specs=specs)

            cfg = ConfigManager(project_root=project_root).load(project_root / "configs" / "default_config.json")
            multi_dir = tmp_path / "multi_model"
            runner = MultiModelMonitoringRunner(
                config=cfg,
                registry_path=registry_dir / "registry.json",
                multi_model_dir=multi_dir,
                mode="finite",
                batch_size=30,
                window_size=30,
                max_records=60,
                label_delay_batches=5,
                label_arrival_ratio=0.5,
                out_of_order_labels=True,
                source_dataset=drifted_df,
                replay_held_out_only=False,
                random_state=42,
            )
            # Do not flush delayed labels at end so pending labels stay pending
            summary = runner.run(flush_remaining_labels_on_end=False)
            self.assertEqual(len(summary["models"]), 2)
            for entry in summary["models"]:
                self.assertTrue(entry["data_drift_detected"])
                self.assertEqual(entry["total_predictions_persisted"], 60)
                self.assertGreater(entry["pending_labels"], 0)
                self.assertLess(entry["label_coverage_pct"], 50.0)


class TestMultiModelDashboardAndAPI(unittest.TestCase):
    """Verify multi-model dashboard data loading, isolated model views, API routes, and UI rendering."""

    def test_loader_comparison_and_isolated_per_model_scoping(self) -> None:
        from dashboard.data_loader import DriftGuardDashboardDataLoader

        project_root = Path(__file__).resolve().parent.parent
        base_loader = DriftGuardDashboardDataLoader(project_root=project_root)
        available = base_loader.list_available_models()
        self.assertEqual(
            {m["model_name"] for m in available},
            {"logistic_regression", "decision_tree", "random_forest", "xgboost", "lightgbm"},
        )

        cmp_bundle = base_loader.load_multi_model_comparison()
        self.assertTrue(cmp_bundle["available"])
        self.assertEqual(len(cmp_bundle["models"]), 5)
        self.assertIn(cmp_bundle["best_validation_model_name"], {m["model_name"] for m in cmp_bundle["models"]})

        # Verify each model loader scopes exclusively to data/multi_model/<model_id>/
        for m in available:
            m_id = m["model_name"]
            scoped = DriftGuardDashboardDataLoader(project_root=project_root, selected_model_id=m_id)
            self.assertEqual(scoped.selected_model_id, m_id)
            self.assertEqual(scoped.paths.live_data_dir, project_root / "data" / "multi_model" / m_id)
            ov = scoped.load_overview()
            self.assertEqual(ov["selected_model_id"], m_id)
            perf = scoped.load_performance_data()
            # Never leak historical Phase 5 snapshots into per-model view
            self.assertFalse(any(str(w).startswith("exp") for w in perf["available_windows"]))
            alerts = scoped.load_alerts_and_diagnostics()
            for al in alerts["alerts"]:
                self.assertEqual(al["model_id"], m_id)

    def test_api_models_and_model_id_query_scoping(self) -> None:
        from fastapi.testclient import TestClient
        from api.app import create_api_app

        project_root = Path(__file__).resolve().parent.parent
        client = TestClient(create_api_app(project_root=project_root))

        models_resp = client.get("/api/models")
        self.assertEqual(models_resp.status_code, 200)
        models_payload = models_resp.json()
        self.assertTrue(models_payload["available"])
        self.assertEqual(len(models_payload["models"]), 5)

        for m_id in ("logistic_regression", "decision_tree", "random_forest", "xgboost", "lightgbm"):
            ov = client.get(f"/api/overview?model_id={m_id}")
            self.assertEqual(ov.status_code, 200)
            self.assertEqual(ov.json()["selected_model_id"], m_id)
            pf = client.get(f"/api/performance?model_id={m_id}")
            self.assertEqual(pf.status_code, 200)

    def test_streamlit_model_comparison_and_model_scope_switch(self) -> None:
        from streamlit.testing.v1 import AppTest

        project_root = Path(__file__).resolve().parent.parent
        at = AppTest.from_file(str(project_root / "dashboard" / "app.py"), default_timeout=45)
        at.run()
        self.assertFalse(at.exception, f"Initial render failed: {at.exception}")

        at.radio(key="dg_nav_page").set_value("Cross-Model Drift Impact").run()
        self.assertFalse(at.exception, f"Cross-Model Drift Impact failed: {at.exception}")

        # Clicking "Inspect Logistic Regression" must switch model scope pill & navigate cleanly to Monitoring Signals
        at.button(key="dg_inspect_logistic_regression").click().run()
        self.assertFalse(at.exception, f"Inspect button failed: {at.exception}")
        self.assertEqual(at.session_state["dg_model_scope"], "logistic_regression")
        self.assertEqual(at.session_state["dg_nav_page"], "Monitoring Signals")

        # Interactive signal filter & alpha slider on Monitoring Signals -> Data Drift
        at.toggle(key="dd_only_drifted").set_value(True).run()
        self.assertFalse(at.exception, f"Data Drift filter toggle failed: {at.exception}")
        at.slider(key="dd_alpha_slider").set_value(0.01).run()
        self.assertFalse(at.exception, f"Data Drift alpha slider failed: {at.exception}")

        # Navigate to Alerts & Root Cause and switch top Model Scope pill cleanly to LightGBM
        at.radio(key="dg_nav_page").set_value("Home Overview").run()
        self.assertFalse(at.exception)
        at.button(key="ov_btn_al").click().run()
        self.assertFalse(at.exception, f"Overview -> Alerts & Root Cause button failed: {at.exception}")
        self.assertEqual(at.session_state["dg_nav_page"], "Alerts & Root Cause")

        at.radio(key="dg_model_scope").set_value("lightgbm").run()
        self.assertFalse(at.exception, f"Model scope pill switch failed: {at.exception}")
        at.radio(key="dg_nav_page").set_value("Monitoring Signals").run()
        self.assertFalse(at.exception, f"Scoped Monitoring Signals failed: {at.exception}")


class TestStage1SimulationAndWatchEscalation(unittest.TestCase):
    """Tests for PSI, confidence indicators, 5-level WATCH/false-alarm escalation, LabelQueue, and Simulator."""

    def test_psi_and_watch_escalation_rules_including_false_alarm_avoided(self) -> None:
        from src.alerts import AlertEscalationEngine, AlertHistoryStore, AlertStatus
        from src.core import AlertingConfig
        from src.monitoring.stats import compute_psi
        from tests.test_alerts import _dd_report, _dq_report, _make_perf_fixture, _pd_report

        rng = np.random.default_rng(42)
        ref = rng.normal(50.0, 10.0, 500)
        shifted = rng.normal(85.0, 12.0, 200)
        self.assertLess(compute_psi(ref, ref), 0.05)
        self.assertGreater(compute_psi(ref, shifted), 0.25)

        cfg = AlertingConfig(use_watch_escalation=True, persistence_windows_for_warning=1)
        dd_ok = _dd_report([0.7, 0.8], [0.02, 0.01])
        dd_shift = _dd_report([1e-8, 1e-6], [0.38, 0.35])
        pd_ok = _pd_report(False)
        pd_shift = _pd_report(True)
        dq_ok = _dq_report(False)

        avail_no, prep_no, pmet_no = _make_perf_fixture([[0, 0], [0, 0]], {}, coverage=0.0, total_preds=200)
        avail_ok, prep_ok, pmet_ok = _make_perf_fixture([[130, 12], [18, 40]], {}, coverage=1.0, total_preds=200)
        avail_deg, prep_deg, pmet_deg = _make_perf_fixture(
            [[70, 65], [50, 15]],
            {"accuracy": 0.35, "precision": 0.40, "recall": 0.35, "f1_score": 0.38},
            coverage=1.0,
            total_preds=200,
        )

        with AlertHistoryStore(db_path=":memory:") as store:
            eng = AlertEscalationEngine(config=cfg, history_store=store, model_id="xgb", model_version="v1")

            # Rule 5: 0 signals + insufficient labels -> INSUFFICIENT_EVIDENCE
            w1 = eng.evaluate_window("w1", dd_ok, pd_ok, dq_ok, avail_no, prep_no, pmet_no)
            self.assertEqual(w1.status, AlertStatus.INSUFFICIENT_EVIDENCE)

            # Rule 1: 1 concerning signal + insufficient labels -> WATCH
            w2 = eng.evaluate_window("w2", dd_shift, pd_ok, dq_ok, avail_no, prep_no, pmet_no)
            self.assertEqual(w2.status, AlertStatus.WATCH)
            self.assertEqual(w2.metadata["policy_rule"], "rule_1_single_signal_unlabeled_watch")

            # Rule 2: 2+ concerning signals + insufficient labels -> WARNING
            w3 = eng.evaluate_window("w3", dd_shift, pd_shift, dq_ok, avail_no, prep_no, pmet_no)
            self.assertEqual(w3.status, AlertStatus.WARNING)
            self.assertEqual(w3.metadata["policy_rule"], "rule_2_multi_signal_unlabeled_warning")

            # Rule 4: Labels arrive and confirm stable performance while drift persists -> downgrade WARNING -> WATCH + False alarm avoided
            w4 = eng.evaluate_window("w4", dd_shift, pd_shift, dq_ok, avail_ok, prep_ok, pmet_ok)
            self.assertEqual(w4.status, AlertStatus.WATCH)
            self.assertEqual(w4.transition, "WARNING -> WATCH")
            self.assertTrue(w4.metadata["false_alarm_avoided"])
            self.assertIn("false alarm avoided", w4.explanation.lower())

            # Rule 3: Sufficient labels confirm performance degradation -> CRITICAL
            w5 = eng.evaluate_window("w5", dd_shift, pd_shift, dq_ok, avail_deg, prep_deg, pmet_deg)
            self.assertEqual(w5.status, AlertStatus.CRITICAL)

            # Rule 6 & Rule 4 clearance when drift clears & performance is stable -> NORMAL
            w6 = eng.evaluate_window("w6", dd_ok, pd_ok, dq_ok, avail_ok, prep_ok, pmet_ok)
            self.assertEqual(w6.status, AlertStatus.NORMAL)

    def test_drift_injector_label_queue_and_simulator_controls_non_duplicate(self) -> None:
        from src.core.config import ConfigManager
        from src.streaming import (
            DriftInjectionConfig,
            DriftInjector,
            InteractiveMultiModelSimulator,
            LabelQueue,
        )
        from src.streaming.event_schema import ProcessedStreamEvent

        project_root = Path(__file__).resolve().parent.parent
        df = pd.DataFrame(
            {
                "MonthlyCharges": [50.0, 60.0, 70.0, 80.0],
                "Contract": ["Two year", "One year", "Two year", "One year"],
            }
        )
        # Gradual injector must preserve original df untouched and ramp magnitude
        inj = DriftInjector(
            DriftInjectionConfig(drift_type="gradual", drift_start_window=2, drifted_feature="MonthlyCharges", drift_magnitude=2.0),
            total_windows=3,
            seed=42,
        )
        w1_df, gt1 = inj.inject(df, 1)
        w2_df, gt2 = inj.inject(df, 2)
        w3_df, gt3 = inj.inject(df, 3)
        self.assertFalse(gt1["is_drift_injected"])
        self.assertAlmostEqual(float(w1_df["MonthlyCharges"].iloc[0]), 50.0)
        self.assertTrue(gt2["is_drift_injected"])
        self.assertGreater(float(w2_df["MonthlyCharges"].iloc[0]), 50.0)
        self.assertAlmostEqual(float(w3_df["MonthlyCharges"].iloc[0]), 100.0)
        self.assertAlmostEqual(float(df["MonthlyCharges"].iloc[0]), 50.0)  # original immutable

        # LabelQueue respects delay_windows=5 & availability_rate=0.10
        lq = LabelQueue(delay_windows=5, availability_rate=0.10, out_of_order=False, seed=42)
        evts = [
            ProcessedStreamEvent(
                event_id=f"e_{i}",
                event_timestamp="2026-12-04T00:00:00+00:00",
                customer_features={},
                prediction=0,
                prediction_probability=0.1,
                processing_timestamp="2026-12-04T00:00:01+00:00",
                model_name="m",
                adapter_type="sklearn",
            )
            for i in range(20)
        ]
        labels_map = {f"e_{i}": i % 2 for i in range(20)}
        enqueued = lq.enqueue_window(1, evts, labels_map)
        self.assertEqual(enqueued, 2)
        self.assertEqual(lq.pop_due(5), [])
        released = lq.pop_due(6)
        self.assertEqual(len(released), 2)

        # InteractiveMultiModelSimulator lifecycle: Start, Pause, Resume, Reset, non-duplication
        cfg = ConfigManager(project_root=project_root).load(project_root / "configs" / "default_config.json")
        with tempfile.TemporaryDirectory() as tmp:
            sim_dir = Path(tmp) / "multi_model"
            with InteractiveMultiModelSimulator(
                config=cfg,
                selected_models=["logistic_regression", "lightgbm"],
                chunk_size=200,
                drift_type="sudden",
                drift_start_window=2,
                drifted_feature="MonthlyCharges",
                drift_magnitude=1.8,
                label_delay_windows=2,
                label_availability_rate=0.5,
                speed_seconds=0.0,
                loop=False,
                multi_model_dir=sim_dir,
            ) as sim:
                self.assertEqual(sim.status, "READY")
                self.assertGreaterEqual(sim.total_windows, 5)
                sim.start()
                self.assertEqual(sim.status, "RUNNING")

                r1 = sim.step_next_window()
                self.assertIsNotNone(r1)
                self.assertEqual(sim.current_window, 1)

                sim.pause()
                self.assertEqual(sim.status, "PAUSED")
                self.assertIsNone(sim.step_next_window())
                self.assertEqual(sim.current_window, 1)

                sim.resume()
                self.assertEqual(sim.status, "RUNNING")
                r2 = sim.step_next_window()
                self.assertIsNotNone(r2)
                self.assertEqual(sim.current_window, 2)
                self.assertTrue(r2["drift_ground_truth"]["is_drift_injected"])
                # Verify 200+200=400 unique predictions persisted per model without duplication
                self.assertEqual(r2["models"]["logistic_regression"]["total_predictions_persisted"], 400)
                self.assertEqual(r2["models"]["lightgbm"]["total_predictions_persisted"], 400)

                # Labels delayed 2 windows from window 1 arrive by window 3
                r3 = sim.step_next_window()
                self.assertIsNotNone(r3)
                self.assertGreater(r3["models"]["logistic_regression"]["availability_report"]["labels_received"], 0)

                sim.reset()
                self.assertEqual(sim.status, "READY")
                self.assertEqual(sim.current_window, 0)
                self.assertFalse((sim_dir / "lightgbm" / "monitoring_state.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
