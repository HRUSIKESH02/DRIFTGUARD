"""Unit tests for Phase 5 delayed/partial label management and performance monitoring."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import random
import tempfile
from typing import Optional
import unittest

from src.core import MonitoringResult, SeverityLevel, SignalType
from src.evaluation import ClassificationMetrics
from src.labels import (
    DelayedLabelPerformanceEvaluator,
    LabelIngestOutcome,
    PerformanceMonitor,
    SQLiteLabelStore,
    StoredPredictionRecord,
)


def _make_predictions(
    n_rows: int = 50,
    start_time: Optional[datetime] = None,
) -> list[StoredPredictionRecord]:
    base_dt = start_time or datetime(2026, 11, 25, 10, 0, 0, tzinfo=timezone.utc)
    records = []
    for idx in range(n_rows):
        pred_ts = (base_dt + timedelta(seconds=idx)).isoformat()
        pred = 1 if idx % 3 == 0 else 0
        prob = 0.82 if pred == 1 else 0.18
        records.append(
            StoredPredictionRecord(
                event_id=f"evt-test-{idx:04d}",
                prediction_timestamp=pred_ts,
                model_name="test_model",
                adapter_type="sklearn",
                prediction=pred,
                prediction_probability=prob,
                class_probabilities=[1.0 - prob, prob],
                customer_id=f"CUST-{idx:04d}",
            )
        )
    return records


class TestLabelStoreAndTracking(unittest.TestCase):
    """Tests for SQLiteLabelStore matching, delays, partial availability, and persistence."""

    def test_immediate_delayed_and_out_of_order_label_matching(self) -> None:
        preds = _make_predictions(10)
        with SQLiteLabelStore(db_path=":memory:") as store:
            inserted = store.register_predictions_batch(preds)
            self.assertEqual(inserted, 10)

            # Submit immediate label (0s) and delayed labels out of order (idx 5, 2, 0)
            t0 = datetime.fromisoformat(preds[0].prediction_timestamp)
            t2 = datetime.fromisoformat(preds[2].prediction_timestamp)
            t5 = datetime.fromisoformat(preds[5].prediction_timestamp)

            r5 = store.submit_label(preds[5].event_id, "Yes", (t5 + timedelta(seconds=300)).isoformat())
            r2 = store.submit_label(preds[2].event_id, "No", (t2 + timedelta(seconds=120)).isoformat())
            r0 = store.submit_label(preds[0].event_id, "Yes", t0.isoformat())

            self.assertEqual(r5.outcome, LabelIngestOutcome.MATCHED)
            self.assertEqual(r5.delay_seconds, 300.0)
            self.assertEqual(r2.delay_seconds, 120.0)
            self.assertEqual(r0.delay_seconds, 0.0)

            avail = store.get_availability_report(coverage_threshold=0.2)
            self.assertEqual(avail.total_predictions, 10)
            self.assertEqual(avail.labels_received, 3)
            self.assertEqual(avail.pending_labels, 7)
            self.assertAlmostEqual(avail.label_coverage_pct, 30.0)
            self.assertAlmostEqual(avail.average_delay_seconds, 140.0)
            self.assertAlmostEqual(avail.median_delay_seconds, 120.0)
            self.assertTrue(avail.coverage_sufficient)
            self.assertEqual(len(store.get_pending_predictions()), 7)

    def test_duplicate_invalid_and_unknown_labels_tracked_separately(self) -> None:
        preds = _make_predictions(5)
        with SQLiteLabelStore(db_path=":memory:") as store:
            store.register_predictions_batch(preds)
            t0 = datetime.fromisoformat(preds[0].prediction_timestamp)
            t1 = datetime.fromisoformat(preds[1].prediction_timestamp)

            # 1 valid match + 1 duplicate
            self.assertEqual(
                store.submit_label(preds[0].event_id, "Yes", t0.isoformat()).outcome,
                LabelIngestOutcome.MATCHED,
            )
            dup = store.submit_label(preds[0].event_id, "No", (t0 + timedelta(seconds=10)).isoformat())
            self.assertEqual(dup.outcome, LabelIngestOutcome.DUPLICATE)

            # Invalid values + pre-prediction timestamp
            self.assertEqual(
                store.submit_label(preds[1].event_id, "Maybe", t1.isoformat()).outcome,
                LabelIngestOutcome.INVALID_LABEL,
            )
            self.assertEqual(
                store.submit_label(preds[1].event_id, None, t1.isoformat()).outcome,
                LabelIngestOutcome.INVALID_LABEL,
            )
            self.assertEqual(
                store.submit_label(
                    preds[1].event_id, "No", (t1 - timedelta(seconds=10)).isoformat()
                ).outcome,
                LabelIngestOutcome.INVALID_LABEL,
            )

            # Unknown event_id
            unk = store.submit_label("evt-missing-999", "Yes", t0.isoformat())
            self.assertEqual(unk.outcome, LabelIngestOutcome.UNKNOWN_EVENT_ID)

            avail = store.get_availability_report(coverage_threshold=0.5)
            self.assertEqual(avail.labels_received, 1)
            self.assertEqual(avail.pending_labels, 4)
            self.assertEqual(avail.duplicate_labels, 1)
            self.assertEqual(avail.invalid_labels, 3)
            self.assertEqual(avail.unknown_event_ids, 1)
            self.assertFalse(avail.coverage_sufficient)
            # Original matched label must not be overwritten by duplicate
            matched = store.get_matched_records()
            self.assertEqual(len(matched), 1)
            self.assertEqual(matched[0].encoded_label, 1)

    def test_persistence_and_recovery_across_restarts(self) -> None:
        preds = _make_predictions(6)
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "labels_restart.db"
            with SQLiteLabelStore(db_path=db_path) as store1:
                store1.register_predictions_batch(preds)
                ts = datetime.fromisoformat(preds[0].prediction_timestamp)
                store1.submit_label(preds[0].event_id, "Yes", (ts + timedelta(seconds=50)).isoformat())
                store1.submit_label(preds[0].event_id, "Yes", (ts + timedelta(seconds=60)).isoformat())
                store1.submit_label("evt-unknown", "No", ts.isoformat())

            with SQLiteLabelStore(db_path=db_path) as store2:
                avail = store2.get_availability_report()
                self.assertEqual(avail.total_predictions, 6)
                self.assertEqual(avail.labels_received, 1)
                self.assertEqual(avail.pending_labels, 5)
                self.assertEqual(avail.duplicate_labels, 1)
                self.assertEqual(avail.unknown_event_ids, 1)
                matched = store2.get_matched_records()
                self.assertEqual(len(matched), 1)
                self.assertEqual(matched[0].event_id, preds[0].event_id)
                self.assertEqual(matched[0].delay_seconds, 50.0)


class TestEvaluatorAndPerformanceMonitor(unittest.TestCase):
    """Tests for delayed-label evaluation metrics, edge guards, and performance drift."""

    def test_evaluator_binary_multiclass_single_class_and_missing_proba(self) -> None:
        evaluator = DelayedLabelPerformanceEvaluator(min_sample_size=4)

        # Binary exact evaluation
        res = evaluator.evaluate_arrays(
            y_true=[1, 0, 1, 0],
            y_pred=[1, 0, 0, 0],
            y_proba=[0.9, 0.1, 0.4, 0.2],
            pending_count=6,
        )
        self.assertEqual(res.sample_count, 4)
        self.assertEqual(res.pending_excluded_count, 6)
        self.assertAlmostEqual(res.accuracy, 0.75)
        self.assertAlmostEqual(res.precision, 1.0)
        self.assertAlmostEqual(res.recall, 0.5)
        self.assertAlmostEqual(res.roc_auc, 1.0)
        self.assertTrue(res.sufficient_samples)

        # Single-class window + missing probabilities safely handled
        single = evaluator.evaluate_arrays(y_true=[0, 0, 0, 0], y_pred=[0, 0, 1, 0], y_proba=None)
        self.assertTrue(single.single_class_window)
        self.assertIsNone(single.roc_auc)
        self.assertEqual(single.roc_auc_reason, "probabilities_unavailable")

        single_with_prob = evaluator.evaluate_arrays(
            y_true=[1, 1, 1, 1],
            y_pred=[1, 1, 1, 1],
            y_proba=[0.8, 0.7, 0.9, 0.6],
        )
        self.assertIsNone(single_with_prob.roc_auc)
        self.assertEqual(single_with_prob.roc_auc_reason, "single_class_window")

        # Multiclass support without probabilities
        mc = evaluator.evaluate_arrays(
            y_true=["A", "B", "C", "A", "B", "C"],
            y_pred=["A", "B", "B", "A", "B", "C"],
            y_proba=None,
        )
        self.assertFalse(mc.is_binary)
        self.assertAlmostEqual(mc.accuracy, 5.0 / 6.0)
        self.assertIsNone(mc.roc_auc)

    def test_out_of_order_produces_identical_metrics_to_in_order(self) -> None:
        preds = _make_predictions(40)
        labels = ["Yes" if p.prediction == 1 else "No" for p in preds]

        with SQLiteLabelStore(db_path=":memory:") as s_in, SQLiteLabelStore(db_path=":memory:") as s_ooo:
            s_in.register_predictions_batch(preds)
            s_ooo.register_predictions_batch(preds)

            for p, lbl in zip(preds, labels):
                ts = datetime.fromisoformat(p.prediction_timestamp) + timedelta(seconds=10)
                s_in.submit_label(p.event_id, lbl, ts.isoformat())

            indices = list(range(len(preds)))
            random.Random(123).shuffle(indices)
            for idx in indices:
                p = preds[idx]
                ts = datetime.fromisoformat(p.prediction_timestamp) + timedelta(seconds=10 + idx)
                s_ooo.submit_label(p.event_id, labels[idx], ts.isoformat())

            ev = DelayedLabelPerformanceEvaluator(min_sample_size=30)
            m_in = ev.evaluate_records(s_in.get_matched_records())
            m_ooo = ev.evaluate_records(s_ooo.get_matched_records())
            self.assertEqual(m_in.accuracy, m_ooo.accuracy)
            self.assertEqual(m_in.f1_score, m_ooo.f1_score)
            self.assertEqual(m_in.confusion_matrix, m_ooo.confusion_matrix)

    def test_performance_monitor_detects_degradation_and_guards_insufficient_samples(self) -> None:
        preds = _make_predictions(40)
        baseline = ClassificationMetrics(
            accuracy=0.85,
            precision=0.75,
            recall=0.70,
            f1_score=0.72,
            roc_auc=0.88,
            confusion_matrix=[[24, 3], [3, 10]],
            sample_count=100,
            positive_rate=0.325,
        )
        monitor = PerformanceMonitor(
            baseline_metrics=baseline,
            performance_drop_threshold=0.05,
            min_sample_size=30,
            min_label_coverage=0.20,
        )

        # Scenario A: insufficient labeled samples (10/40)
        with SQLiteLabelStore(db_path=":memory:") as store_small:
            store_small.register_predictions_batch(preds)
            for p in preds[:10]:
                ts = datetime.fromisoformat(p.prediction_timestamp) + timedelta(seconds=30)
                store_small.submit_label(p.event_id, "Yes" if p.prediction == 1 else "No", ts.isoformat())
            avail_small = store_small.get_availability_report(coverage_threshold=0.2)
            rep_small = monitor.detect(
                matched_records=store_small.get_matched_records(),
                availability_report=avail_small,
            )
            self.assertFalse(rep_small.detected)
            self.assertEqual(rep_small.status, "insufficient_labeled_samples")

        # Scenario B: degraded performance on full matched window (40/40)
        with SQLiteLabelStore(db_path=":memory:") as store_deg:
            store_deg.register_predictions_batch(preds)
            for idx, p in enumerate(preds):
                ts = datetime.fromisoformat(p.prediction_timestamp) + timedelta(seconds=60)
                # Flip ground truth on 60% of rows
                flipped = (1 - int(p.prediction)) if idx % 5 < 3 else int(p.prediction)
                store_deg.submit_label(p.event_id, "Yes" if flipped == 1 else "No", ts.isoformat())
            avail_deg = store_deg.get_availability_report(coverage_threshold=0.2)
            rep_deg = monitor.detect(
                matched_records=store_deg.get_matched_records(),
                availability_report=avail_deg,
            )
            self.assertTrue(rep_deg.detected)
            self.assertEqual(rep_deg.status, "detected")
            self.assertIn(rep_deg.severity, (SeverityLevel.MEDIUM, SeverityLevel.HIGH))
            self.assertTrue(rep_deg.metadata["potential_concept_drift_signal"])
            mon_res = monitor.to_monitoring_result(rep_deg)
            self.assertIsInstance(mon_res, MonitoringResult)
            self.assertEqual(mon_res.signal_type, SignalType.MODEL_PERFORMANCE)
            self.assertAlmostEqual(mon_res.label_coverage, 1.0)


if __name__ == "__main__":
    unittest.main()
