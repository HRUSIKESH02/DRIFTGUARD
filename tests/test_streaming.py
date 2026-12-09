"""Unit tests for Phase 3 streaming data ingestion and model scoring."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.pipeline import Pipeline

from src.adapters import SklearnModelAdapter, create_adapter
from src.core import ConfigurationError
from src.data import build_telco_churn_schema
from src.streaming import (
    StreamConfig,
    StreamEvent,
    StreamingConsumer,
    StreamingProducer,
)
from src.training import (
    build_feature_preprocessor,
    infer_feature_groups,
    prepare_telco_features_and_target,
)


def _make_stream_fixture(n_rows: int = 12) -> pd.DataFrame:
    """Create a deterministic in-memory Telco-schema DataFrame for streaming tests."""
    rows = []
    for idx in range(n_rows):
        tenure = idx * 3
        monthly = 25.0 + float(idx) * 5.5
        rows.append(
            {
                "customerID": f"STRM-{idx:04d}",
                "gender": "Female" if idx % 2 == 0 else "Male",
                "SeniorCitizen": int(idx % 3 == 0),
                "Partner": "Yes" if idx % 2 == 0 else "No",
                "Dependents": "No",
                "tenure": tenure,
                "PhoneService": "Yes",
                "MultipleLines": "No" if idx % 2 == 0 else "Yes",
                "InternetService": "Fiber optic" if idx % 2 == 1 else "DSL",
                "OnlineSecurity": "No" if idx % 2 == 1 else "Yes",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes" if idx % 3 == 0 else "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month" if tenure < 15 else "Two year",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": monthly,
                "TotalCharges": " " if idx == 0 else f"{max(tenure, 1) * monthly:.2f}",
                "Churn": "Yes" if idx % 3 == 0 else "No",
            }
        )
    return pd.DataFrame(rows)


def _train_temp_pipeline(df: pd.DataFrame, model_path: Path, estimator=None) -> Path:
    """Fit and persist a lightweight preprocessing+estimator pipeline for test loading."""
    X, y = prepare_telco_features_and_target(df, target_column="Churn", id_column="customerID")
    schema = build_telco_churn_schema(require_target=True, allow_missing_total_charges=True)
    num_cols, cat_cols = infer_feature_groups(X, schema=schema)
    preprocessor = build_feature_preprocessor(num_cols, cat_cols)
    clf = estimator if estimator is not None else LogisticRegression(max_iter=500, random_state=42)
    pipeline = Pipeline(steps=[("preprocessing", preprocessor), ("estimator", clf)])
    pipeline.fit(X, y)
    joblib.dump(pipeline, model_path)
    return model_path


class TestStreamingPhase3(unittest.TestCase):
    """Verify StreamingProducer, StreamingConsumer, validation, isolation, and output."""

    def test_stream_config_validation_rejects_invalid_values(self) -> None:
        with self.assertRaises(ConfigurationError):
            StreamConfig(delivery_mode="invalid_mode")
        with self.assertRaises(ConfigurationError):
            StreamConfig(batch_size=0)
        with self.assertRaises(ConfigurationError):
            StreamConfig(arrival_interval_seconds=-0.1)
        with self.assertRaises(ConfigurationError):
            StreamConfig(output_format="parquet")

    def test_producer_record_and_batch_delivery_preserve_features_and_ids(self) -> None:
        df = _make_stream_fixture(7)

        record_cfg = StreamConfig(delivery_mode="record", max_records=5)
        record_producer = StreamingProducer(dataset=df, config=record_cfg)
        record_batches = list(record_producer.emit_events())

        self.assertEqual(len(record_batches), 5)
        self.assertTrue(all(len(batch) == 1 for batch in record_batches))
        emitted_ids = [batch[0].event_id for batch in record_batches]
        self.assertEqual(len(set(emitted_ids)), 5)

        first_event = record_batches[0][0]
        self.assertNotIn("Churn", first_event.features)
        self.assertEqual(first_event.features["customerID"], "STRM-0000")
        self.assertEqual(first_event.features["TotalCharges"], " ")
        self.assertEqual(first_event.ground_truth_label, "Yes")
        self.assertTrue(first_event.event_timestamp)

        batch_cfg = StreamConfig(delivery_mode="batch", batch_size=3, max_records=7)
        batch_producer = StreamingProducer(dataset=df, config=batch_cfg)
        batches = list(batch_producer.emit_events())
        self.assertEqual([len(b) for b in batches], [3, 3, 1])
        self.assertEqual(batch_producer.emitted_count, 7)

    def test_producer_graceful_stop(self) -> None:
        df = _make_stream_fixture(10)
        cfg = StreamConfig(delivery_mode="record", arrival_interval_seconds=0.0)
        producer = StreamingProducer(dataset=df, config=cfg)

        collected: list[StreamEvent] = []
        for event in producer.iter_records():
            collected.append(event)
            if len(collected) == 3:
                producer.stop()

        self.assertEqual(len(collected), 3)
        self.assertEqual(producer.emitted_count, 3)
        self.assertTrue(producer.is_stopped)
        self.assertTrue(producer.stopped_early)

    def test_consumer_scores_stream_with_adapter_and_separates_labels_jsonl(self) -> None:
        df = _make_stream_fixture(12)
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            model_path = _train_temp_pipeline(df, tmp / "model.joblib")
            adapter = SklearnModelAdapter(model_name="test_churn_model")
            adapter.load_model(model_path)

            preds_file = tmp / "stream_predictions.jsonl"
            labels_file = tmp / "stream_labels.jsonl"
            failed_file = tmp / "stream_failed.jsonl"

            stream_cfg = StreamConfig(
                delivery_mode="batch",
                batch_size=4,
                output_format="jsonl",
                predictions_output_file=preds_file,
                labels_output_file=labels_file,
                failed_events_file=failed_file,
            )
            producer = StreamingProducer(dataset=df, config=stream_cfg)
            consumer = StreamingConsumer(model_adapter=adapter, config=stream_cfg)
            summary = consumer.consume_stream(producer=producer, persist=True)

            self.assertEqual(summary.records_received, 12)
            self.assertEqual(summary.records_processed, 12)
            self.assertEqual(summary.records_failed, 0)
            self.assertEqual(summary.batches_processed, 3)
            self.assertFalse(failed_file.exists())

            pred_lines = [
                json.loads(line) for line in preds_file.read_text(encoding="utf-8").splitlines()
            ]
            label_lines = [
                json.loads(line) for line in labels_file.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(pred_lines), 12)
            self.assertEqual(len(label_lines), 12)

            for pred_row, label_row in zip(pred_lines, label_lines):
                self.assertEqual(pred_row["event_id"], label_row["event_id"])
                self.assertEqual(pred_row["event_timestamp"], label_row["event_timestamp"])
                self.assertTrue(pred_row["processing_timestamp"])
                self.assertIn(pred_row["prediction"], (0, 1))
                self.assertIsNotNone(pred_row["prediction_probability"])
                self.assertGreaterEqual(pred_row["prediction_probability"], 0.0)
                self.assertLessEqual(pred_row["prediction_probability"], 1.0)
                self.assertNotIn("Churn", pred_row["customer_features"])
                self.assertNotIn("ground_truth_label", pred_row)
                self.assertIn(label_row["ground_truth_label"], ("Yes", "No"))

    def test_consumer_handles_invalid_records_without_crashing_stream(self) -> None:
        df = _make_stream_fixture(8)
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            model_path = _train_temp_pipeline(df, tmp / "model.joblib")
            adapter = create_adapter("sklearn", model_name="resilient_model")
            adapter.load_model(model_path)

            preds_file = tmp / "preds.csv"
            labels_file = tmp / "labels.csv"
            failed_file = tmp / "failed.csv"

            stream_cfg = StreamConfig(
                delivery_mode="batch",
                batch_size=5,
                output_format="csv",
                predictions_output_file=preds_file,
                labels_output_file=labels_file,
                failed_events_file=failed_file,
            )
            consumer = StreamingConsumer(model_adapter=adapter, config=stream_cfg)

            valid_row = df.iloc[1].drop(labels=["Churn"]).to_dict()
            invalid_missing_col = dict(valid_row)
            del invalid_missing_col["Contract"]

            invalid_domain = dict(valid_row)
            invalid_domain["MonthlyCharges"] = -15.0

            invalid_total = dict(valid_row)
            invalid_total["TotalCharges"] = "not_numeric"

            mixed_batch = [
                StreamEvent(
                    event_id="evt-valid-1",
                    event_timestamp="2026-11-25T10:00:00+00:00",
                    features=valid_row,
                    ground_truth_label="No",
                ),
                StreamEvent(
                    event_id="evt-bad-missing",
                    event_timestamp="2026-11-25T10:00:01+00:00",
                    features=invalid_missing_col,
                ),
                StreamEvent(
                    event_id="evt-bad-negative",
                    event_timestamp="2026-11-25T10:00:02+00:00",
                    features=invalid_domain,
                ),
                StreamEvent(
                    event_id="evt-bad-totalcharges",
                    event_timestamp="2026-11-25T10:00:03+00:00",
                    features=invalid_total,
                ),
                {"event_id": "", "features": {}},
            ]

            batch_result = consumer.process_batch(mixed_batch, persist=True)
            self.assertEqual(len(batch_result.processed), 1)
            self.assertEqual(len(batch_result.failed), 4)
            self.assertEqual(batch_result.processed[0].event_id, "evt-valid-1")
            self.assertEqual(
                {item.event_id for item in batch_result.failed},
                {"evt-bad-missing", "evt-bad-negative", "evt-bad-totalcharges", "unknown"},
            )

            with preds_file.open("r", encoding="utf-8", newline="") as handle:
                pred_rows = list(csv.DictReader(handle))
            with failed_file.open("r", encoding="utf-8", newline="") as handle:
                failed_rows = list(csv.DictReader(handle))

            self.assertEqual(len(pred_rows), 1)
            self.assertEqual(pred_rows[0]["event_id"], "evt-valid-1")
            self.assertEqual(len(failed_rows), 4)

    def test_consumer_supports_models_without_predict_proba(self) -> None:
        df = _make_stream_fixture(8)
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            model_path = _train_temp_pipeline(
                df,
                tmp / "ridge_model.joblib",
                estimator=RidgeClassifier(random_state=42),
            )
            adapter = create_adapter("sklearn", model_name="ridge_no_proba")
            adapter.load_model(model_path)

            consumer = StreamingConsumer(model_adapter=adapter)
            row = df.iloc[2].drop(labels=["Churn"]).to_dict()
            event = StreamEvent(
                event_id="evt-ridge-1",
                event_timestamp="2026-11-25T10:05:00+00:00",
                features=row,
            )
            result = consumer.process_event(event, persist=False)

            self.assertEqual(len(result.processed), 1)
            self.assertEqual(len(result.failed), 0)
            self.assertEqual(result.processed[0].event_id, "evt-ridge-1")
            self.assertIn(result.processed[0].prediction, (0, 1))
            self.assertIsNone(result.processed[0].prediction_probability)

    def test_consumer_stops_when_consumer_stop_called(self) -> None:
        df = _make_stream_fixture(10)
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            model_path = _train_temp_pipeline(df, tmp / "model.joblib")
            adapter = SklearnModelAdapter(model_name="stop_test_model")
            adapter.load_model(model_path)

            cfg = StreamConfig(delivery_mode="batch", batch_size=2)
            producer = StreamingProducer(dataset=df, config=cfg)
            consumer = StreamingConsumer(model_adapter=adapter, config=cfg)
            summary = consumer.consume_stream(producer=producer, max_batches=2, persist=False)

            self.assertEqual(summary.batches_processed, 2)
            self.assertEqual(summary.records_received, 4)
            self.assertEqual(summary.records_processed, 4)
            self.assertTrue(summary.stopped_early)

            # Also verify explicit consumer.stop() halts an active stream after batch 1
            producer.reset()
            original_emit = producer.emit_events

            def _stopping_emit():
                for idx, batch in enumerate(original_emit()):
                    yield batch
                    if idx == 0:
                        consumer.stop()

            producer.emit_events = _stopping_emit  # type: ignore[method-assign]
            summary_stopped = consumer.consume_stream(producer=producer, persist=False)
            self.assertEqual(summary_stopped.batches_processed, 1)
            self.assertEqual(summary_stopped.records_received, 2)
            self.assertTrue(summary_stopped.stopped_early)

    def test_end_to_end_streaming_from_disk_csv_via_stream_config(self) -> None:
        df = _make_stream_fixture(30)
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            csv_path = tmp / "telco_disk.csv"
            df.to_csv(csv_path, index=False)
            model_path = _train_temp_pipeline(df, tmp / "pipeline.joblib")

            preds_out = tmp / "disk_stream_predictions.jsonl"
            labels_out = tmp / "disk_stream_labels.jsonl"
            cfg = StreamConfig(
                delivery_mode="batch",
                batch_size=3,
                output_format="jsonl",
                predictions_output_file=preds_out,
                labels_output_file=labels_out,
                replay_held_out_only=True,
                model_path=model_path,
                dataset_path=csv_path,
                train_ratio=0.6,
                val_ratio=0.2,
                test_ratio=0.2,
                random_state=42,
            )
            producer = StreamingProducer(config=cfg)
            self.assertEqual(producer.record_count, 6)  # 20% held-out of 30 rows

            adapter = SklearnModelAdapter(model_name="disk_csv_model")
            adapter.load_model(model_path)
            consumer = StreamingConsumer(model_adapter=adapter, config=cfg)
            summary = consumer.consume_stream(producer=producer, persist=True)

            self.assertEqual(summary.records_received, 6)
            self.assertEqual(summary.records_processed, 6)
            self.assertEqual(summary.records_failed, 0)
            self.assertTrue(preds_out.exists())
            self.assertTrue(labels_out.exists())
            pred_rows = [json.loads(l) for l in preds_out.read_text(encoding="utf-8").splitlines()]
            label_rows = [json.loads(l) for l in labels_out.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(pred_rows), 6)
            self.assertEqual(len(label_rows), 6)
            self.assertEqual([r["event_id"] for r in pred_rows], [r["event_id"] for r in label_rows])


if __name__ == "__main__":
    unittest.main()
