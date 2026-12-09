"""Unit & integration tests for Controlled Cross-Model Drift Impact Comparison."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient

from api.app import create_api_app
from dashboard.components.charts import (
    build_cross_model_before_after_f1_chart,
    build_cross_model_degradation_latency_chart,
    build_cross_model_drift_window_f1_chart,
)
from dashboard.data_loader import DriftGuardDashboardDataLoader
from src.core.config import ConfigManager
from src.evaluation import (
    CrossModelDriftExperiment,
    CrossModelDriftExperimentConfig,
    compute_f1_drift_impact,
    summarize_cross_model_drift_impact,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestCrossModelDriftImpactComparison(unittest.TestCase):
    """Verify fairness, isolation, PENDING gating, formulas, API, and UI rendering."""

    def test_controlled_experiment_fairness_formulas_and_isolation(self) -> None:
        cfg = ConfigManager(project_root=PROJECT_ROOT).load(PROJECT_ROOT / "configs" / "default_config.json")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            exp_cfg = CrossModelDriftExperimentConfig(
                chunk_size=120,
                drift_type="sudden",
                drift_start_window=2,
                drifted_feature="MonthlyCharges",
                drift_magnitude=2.0,
                label_availability_rate=0.85,
                label_delay_windows=1,
                max_records=480,
            )
            report = CrossModelDriftExperiment(
                config=cfg,
                experiment_config=exp_cfg,
                output_dir=tmp_dir / "cross_model_drift",
                report_path=tmp_dir / "cross_model_drift_comparison.json",
            ).run(save_report=True)

            self.assertTrue((tmp_dir / "cross_model_drift_comparison.json").exists())
            models = report["models"]
            self.assertEqual(
                {m["model_name"] for m in models},
                {"logistic_regression", "decision_tree", "random_forest", "xgboost", "lightgbm"},
            )

            # Fair comparison: identical stream counts and identical matched ground-truth label counts across all 5 models
            post_totals = {m["post_drift"]["total_predictions"] for m in models}
            post_matched = {m["post_drift"]["matched_labels"] for m in models}
            pre_totals = {m["pre_drift"]["total_predictions"] for m in models}
            pre_matched = {m["pre_drift"]["matched_labels"] for m in models}
            self.assertEqual(len(post_totals), 1)
            self.assertEqual(len(post_matched), 1)
            self.assertEqual(len(pre_totals), 1)
            self.assertEqual(len(pre_matched), 1)
            self.assertGreater(next(iter(post_matched)), 0)

            for m in models:
                # Isolated SQLite & JSONL per model directory
                m_dir = Path(m["storage_dir"])
                self.assertTrue((m_dir / "monitoring_state.jsonl").exists())
                self.assertTrue((m_dir / "driftguard_labels.db").exists())
                self.assertTrue((m_dir / "driftguard_alerts.db").exists())

                # Shared input drift detected consistently across all 5 models
                self.assertTrue(m["post_drift"]["data_drift_detected"])
                self.assertGreaterEqual(m["post_drift"]["max_psi"], 0.25)
                self.assertLess(m["post_drift"]["min_ks_p_value"], 0.05)

                # Verify exact formulas:
                # F1 Change = Post-drift F1 - Baseline F1
                # Degradation (%) = ((Baseline F1 - Post-drift F1) / Baseline F1) * 100
                base_f1 = m["baseline_metrics"]["f1_score"]
                post_f1 = m["post_drift"]["metrics"]["f1_score"]
                self.assertIsNotNone(post_f1)
                expected_change = round(post_f1 - base_f1, 6)
                expected_deg = round(base_f1 - post_f1, 6)
                expected_pct = round(((base_f1 - post_f1) / base_f1) * 100.0, 4)
                self.assertAlmostEqual(m["degradation"]["f1_change"], expected_change, places=6)
                self.assertAlmostEqual(m["degradation"]["f1_degradation"], expected_deg, places=6)
                self.assertAlmostEqual(m["degradation"]["performance_degradation_pct"], expected_pct, places=4)

                # Latency measured
                self.assertGreater(m["efficiency"]["mean_latency_ms_per_record"], 0.0)

            summary = report["summary"]
            self.assertEqual(summary["impact_status"], "EVALUATED")
            self.assertEqual(len(summary["shared_data_drift_models"]), 5)
            ranked = summary["ranking_by_f1_degradation"]
            degraded_ranked = [r for r in ranked if r["performance_degradation_pct"] > 0]
            self.assertEqual(ranked[0]["model_name"], summary["most_affected_model"]["model_name"])
            expected_least = degraded_ranked[-1]["model_name"] if len(degraded_ranked) >= 2 else ranked[-1]["model_name"]
            self.assertEqual(expected_least, summary["least_affected_model"]["model_name"])
            for r in ranked:
                if r["performance_degradation_pct"] < 0:
                    self.assertIn(r["model_name"], summary["improved_models"])

    def test_unlabeled_experiment_keeps_performance_and_degradation_pending(self) -> None:
        cfg = ConfigManager(project_root=PROJECT_ROOT).load(PROJECT_ROOT / "configs" / "default_config.json")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            exp_cfg = CrossModelDriftExperimentConfig(
                chunk_size=90,
                drift_type="sudden",
                drift_start_window=2,
                drifted_feature="MonthlyCharges",
                drift_magnitude=2.0,
                label_availability_rate=0.0,
                label_delay_windows=1,
                max_records=270,
            )
            report = CrossModelDriftExperiment(
                config=cfg,
                experiment_config=exp_cfg,
                output_dir=tmp_dir / "cross_model_drift",
                report_path=tmp_dir / "cross_model_drift_comparison.json",
            ).run(save_report=False)

            summary = report["summary"]
            self.assertEqual(summary["impact_status"], "INSUFFICIENT_EVIDENCE")
            self.assertIsNone(summary["most_affected_model"])
            self.assertIsNone(summary["least_affected_model"])
            self.assertEqual(len(summary["shared_data_drift_models"]), 5)
            self.assertEqual(summary["model_specific_degradation_models"], [])

            for m in report["models"]:
                self.assertEqual(m["pre_drift"]["evaluation_status"], "INSUFFICIENT_EVIDENCE")
                self.assertEqual(m["post_drift"]["evaluation_status"], "INSUFFICIENT_EVIDENCE")
                self.assertIsNone(m["post_drift"]["metrics"])
                self.assertEqual(m["degradation"]["status"], "INSUFFICIENT_EVIDENCE")
                self.assertIsNone(m["degradation"]["f1_change"])
                self.assertIsNone(m["degradation"]["f1_degradation"])
                self.assertIsNone(m["degradation"]["performance_degradation_pct"])

            # Empty/insufficient chart handling must never crash
            self.assertIsNotNone(build_cross_model_before_after_f1_chart(report["models"]))
            self.assertIsNotNone(build_cross_model_degradation_latency_chart(report["models"]))
            self.assertIsNotNone(build_cross_model_drift_window_f1_chart(report["window_trends"], 3))

    def test_f1_change_degradation_formulas_and_insufficient_gating(self) -> None:
        # Worse post-drift F1 -> negative F1 Change, positive Degradation (%)
        worse = compute_f1_drift_impact(baseline_f1=0.60, post_drift_f1=0.45, sufficient=True)
        self.assertEqual(worse["status"], "EVALUATED")
        self.assertEqual(worse["outcome"], "DEGRADED")
        self.assertAlmostEqual(worse["f1_change"], -0.15, places=6)
        self.assertAlmostEqual(worse["f1_degradation"], 0.15, places=6)
        self.assertAlmostEqual(worse["performance_degradation_pct"], 25.0, places=4)
        self.assertTrue(worse["model_specific_degradation_detected"])

        # Improved post-drift F1 -> positive F1 Change, negative Degradation (%)
        better = compute_f1_drift_impact(baseline_f1=0.50, post_drift_f1=0.55, sufficient=True)
        self.assertEqual(better["status"], "EVALUATED")
        self.assertEqual(better["outcome"], "IMPROVED")
        self.assertAlmostEqual(better["f1_change"], 0.05, places=6)
        self.assertAlmostEqual(better["f1_degradation"], -0.05, places=6)
        self.assertAlmostEqual(better["performance_degradation_pct"], -10.0, places=4)
        self.assertFalse(better["model_specific_degradation_detected"])

        # Unreliable inputs -> INSUFFICIENT_EVIDENCE (zero division or missing sufficiency)
        insuff = compute_f1_drift_impact(baseline_f1=0.60, post_drift_f1=0.45, sufficient=False)
        self.assertEqual(insuff["status"], "INSUFFICIENT_EVIDENCE")
        self.assertIsNone(insuff["f1_change"])
        self.assertIsNone(insuff["performance_degradation_pct"])

        zero_base = compute_f1_drift_impact(baseline_f1=0.0, post_drift_f1=0.30, sufficient=True)
        self.assertEqual(zero_base["status"], "INSUFFICIENT_EVIDENCE")
        self.assertIsNone(zero_base["performance_degradation_pct"])

    def test_cross_model_ranking_separates_degraded_and_improved_models(self) -> None:
        def _mk(name: str, base: float, post: float, matched: int = 680) -> dict:
            return {
                "model_name": name,
                "display_name": name.upper(),
                "post_drift": {
                    "data_drift_detected": True,
                    "evidence_sufficient": True,
                    "matched_labels": matched,
                },
                "degradation": compute_f1_drift_impact(base, post, sufficient=True, degradation_threshold=0.05),
            }

        # Note: m_a has smaller absolute drop (0.10) from 0.40 -> 25.0% pct deg,
        # while m_b has larger absolute drop (0.12) from 0.80 -> 15.0% pct deg.
        # Req 6: Most affected MUST be m_a by largest degradation % (25.0%).
        # Req 7: Least affected MUST be m_c (+2.0% pct deg among degraded), NOT m_d (-8.0% improved)!
        results = [
            _mk("m_a", 0.40, 0.30),  # +25.0% deg
            _mk("m_b", 0.80, 0.68),  # +15.0% deg
            _mk("m_c", 0.50, 0.49),  # +2.0% deg
            _mk("m_d", 0.50, 0.54),  # -8.0% improved
        ]
        summary = summarize_cross_model_drift_impact(results, degradation_threshold=0.05)
        self.assertEqual(summary["impact_status"], "EVALUATED")
        self.assertEqual(summary["most_affected_model"]["model_name"], "m_a")
        self.assertEqual(summary["least_degraded_model"]["model_name"], "m_c")
        self.assertEqual(summary["least_affected_model"]["model_name"], "m_c")
        self.assertEqual(summary["most_improved_model"]["model_name"], "m_d")
        self.assertEqual(summary["degraded_models"], ["m_a", "m_b", "m_c"])
        self.assertEqual(summary["improved_models"], ["m_d"])

        # All improved -> no degraded models -> least_degraded_model None, least_affected_model = most improved
        all_improved = [_mk("x", 0.50, 0.55), _mk("y", 0.60, 0.63)]
        imp_summary = summarize_cross_model_drift_impact(all_improved)
        self.assertEqual(imp_summary["impact_status"], "EVALUATED")
        self.assertIsNone(imp_summary["least_degraded_model"])
        self.assertEqual(imp_summary["least_affected_model"]["model_name"], "x")
        self.assertEqual(imp_summary["most_improved_model"]["model_name"], "x")
        self.assertEqual(imp_summary["improved_models"], ["x", "y"])

    def test_saved_experiment_dashboard_loader_api_and_ui_render(self) -> None:
        from streamlit.testing.v1 import AppTest

        loader = DriftGuardDashboardDataLoader(project_root=PROJECT_ROOT)
        bundle = loader.load_cross_model_drift_comparison()
        self.assertTrue(bundle["available"], "Run main.py --run-cross-model-drift before UI integration test.")
        self.assertEqual(len(bundle["models"]), 5)

        client = TestClient(create_api_app(project_root=PROJECT_ROOT))
        resp = client.get("/api/cross-model-drift")
        self.assertEqual(resp.status_code, 200)
        payload = resp.json()
        self.assertTrue(payload["available"])
        self.assertEqual(len(payload["models"]), 5)

        at = AppTest.from_file(str(PROJECT_ROOT / "dashboard" / "app.py"), default_timeout=45)
        at.run()
        self.assertFalse(at.exception)
        at.radio(key="dg_nav_page").set_value("Cross-Model Drift Impact").run()
        self.assertFalse(at.exception, f"Cross-Model Drift Impact page failed: {at.exception}")
        at.radio(key="dg_cmd_model_filter").set_value("Degraded Only").run()
        self.assertFalse(at.exception, f"Model filter failed: {at.exception}")
        at.button(key="dg_inspect_logistic_regression").click().run()
        self.assertFalse(at.exception, f"Section 6 Inspect button failed: {at.exception}")
        self.assertEqual(at.session_state["dg_nav_page"], "Monitoring Signals")


if __name__ == "__main__":
    unittest.main()
