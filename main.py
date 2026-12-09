"""Phase 1 CLI entrypoint for DriftGuard foundation verification and dataset validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import sys
from typing import Optional

from src import __version__
from src.adapters import list_registered_adapters
from src.core import (
    ConfigManager,
    DriftGuardError,
    get_logger,
    setup_logging,
)
from src.data import TelcoChurnDataLoader
from src.evaluation import (
    CrossModelDriftExperiment,
    CrossModelDriftExperimentConfig,
)
from src.streaming import (
    LiveMonitoringRunner,
    MultiModelMonitoringRunner,
    StreamConfig,
    StreamingConsumer,
    StreamingProducer,
)
from src.training import (
    BaselineTrainingPipeline,
    MultiModelTrainingPipeline,
    prepare_telco_features_and_target,
)


def build_argument_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for DriftGuard."""
    parser = argparse.ArgumentParser(
        prog="driftguard",
        description=(
            "DriftGuard: A Label-Aware Multi-Signal Alert Escalation Framework "
            "(Phase 1 Foundation CLI)"
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default_config.json"),
        help="Path to the DriftGuard JSON/YAML configuration file.",
    )
    parser.add_argument(
        "--validate-data",
        type=Path,
        default=None,
        help="Path to an IBM Telco Customer Churn CSV file to load and validate.",
    )
    parser.add_argument(
        "--unlabeled",
        action="store_true",
        help="Validate dataset without requiring the target column (for incoming batches).",
    )
    parser.add_argument(
        "--check-setup",
        action="store_true",
        help="Verify configuration, logging, registered adapters, and expected paths.",
    )
    parser.add_argument(
        "--train-baseline",
        action="store_true",
        help="Run Phase 2 preprocessing, stratified splitting, and baseline model training.",
    )
    parser.add_argument(
        "--train-all-models",
        action="store_true",
        help="Train, CV-tune, benchmark, and register all 5 models (LR, DT, RF, XGB, LGBM).",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Optional override dataset CSV path for --train-baseline or --run-stream.",
    )
    parser.add_argument(
        "--run-stream",
        action="store_true",
        help="Run Phase 3 streaming ingestion and scoring with the saved baseline model.",
    )
    parser.add_argument(
        "--stream-mode",
        type=str,
        choices=["record", "batch"],
        default=None,
        help="Override streaming delivery mode ('record' or 'batch').",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override batch size for batch-mode streaming.",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=None,
        help="Override arrival interval in seconds between emitted records/batches.",
    )
    parser.add_argument(
        "--max-records",
        type=int,
        default=None,
        help="Maximum number of records to stream.",
    )
    parser.add_argument(
        "--output-format",
        type=str,
        choices=["jsonl", "csv"],
        default=None,
        help="Structured output format for processed stream events ('jsonl' or 'csv').",
    )
    parser.add_argument(
        "--run-live",
        action="store_true",
        help="Run the isolated live streaming + delayed-label SQLite + monitoring pipeline (data/live/).",
    )
    parser.add_argument(
        "--live-mode",
        type=str,
        choices=["finite", "continuous"],
        default=None,
        help="Live runner execution mode ('finite' replay or 'continuous' until Ctrl+C).",
    )
    parser.add_argument(
        "--run-multi-model-monitor",
        action="store_true",
        help="Run isolated 5-model monitoring & alert escalation pipeline (data/multi_model/).",
    )
    parser.add_argument(
        "--multi-mode",
        type=str,
        choices=["finite", "continuous"],
        default="finite",
        help="Multi-model monitor mode ('finite' replay or 'continuous' until Ctrl+C).",
    )
    parser.add_argument(
        "--run-cross-model-drift",
        action="store_true",
        help="Run controlled cross-model drift impact experiment across all 5 registered models.",
    )
    parser.add_argument(
        "--drift-type",
        type=str,
        choices=["sudden", "gradual", "none"],
        default="sudden",
        help="Drift injection pattern for --run-cross-model-drift.",
    )
    parser.add_argument(
        "--drift-feature",
        type=str,
        default="MonthlyCharges",
        help="Target feature for shared drift injection in --run-cross-model-drift.",
    )
    parser.add_argument(
        "--drift-magnitude",
        type=float,
        default=2.0,
        help="Multiplier / shift magnitude for --run-cross-model-drift.",
    )
    parser.add_argument(
        "--drift-start-window",
        type=int,
        default=3,
        help="1-based start window for drift injection in --run-cross-model-drift.",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=None,
        help="Monitoring window size (records per evaluation window) for --run-live.",
    )
    parser.add_argument(
        "--label-delay-batches",
        type=int,
        default=None,
        help="Simulated delay in batches before ground-truth labels arrive in --run-live.",
    )
    parser.add_argument(
        "--label-ratio",
        type=float,
        default=None,
        help="Fraction [0.0, 1.0] of labels arriving in --run-live (remaining stay pending).",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default=None,
        help="Override logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL).",
    )
    return parser


def run_cli(argv: Optional[list[str]] = None) -> int:
    """Execute the DriftGuard Phase 1 CLI workflow and return a process exit code."""
    parser = build_argument_parser()
    args = parser.parse_args(argv)

    project_root = Path(__file__).resolve().parent
    config_manager = ConfigManager(project_root=project_root)

    try:
        config = config_manager.load(args.config)
        setup_logging(
            config=config.logging,
            logs_dir=config.paths.logs_dir,
            level_override=args.log_level,
        )
    except (DriftGuardError, ValueError) as exc:
        print(f"[DriftGuard] Initialization failed: {exc}", file=sys.stderr)
        return 1

    logger = get_logger("cli")
    logger.info(
        "Initialized %s (%s) in '%s' environment.",
        config.project_name,
        __version__,
        config.environment,
    )

    if args.validate_data is not None:
        dataset_path = args.validate_data
        if not dataset_path.is_absolute():
            dataset_path = (project_root / dataset_path).resolve()

        loader = TelcoChurnDataLoader(
            file_path=dataset_path,
            strict_schema=config.data.strict_schema,
            require_target=not args.unlabeled,
            allow_missing_total_charges=config.data.allow_missing_total_charges,
        )
        try:
            _, report = loader.load_and_validate()
        except DriftGuardError as exc:
            logger.error("Dataset validation failed: %s", exc)
            print(f"[DriftGuard] Dataset validation failed: {exc}", file=sys.stderr)
            return 1

        print(json.dumps(report.to_dict(), indent=2))
        return 0

    if args.train_baseline:
        dataset_path = args.dataset if args.dataset is not None else config.data.reference_file
        if not dataset_path.is_absolute():
            dataset_path = (project_root / dataset_path).resolve()

        loader = TelcoChurnDataLoader(
            file_path=dataset_path,
            strict_schema=config.data.strict_schema,
            require_target=True,
            allow_missing_total_charges=config.data.allow_missing_total_charges,
        )
        try:
            df, validation_report = loader.load_and_validate()
            X, y = prepare_telco_features_and_target(
                df=df,
                target_column=config.data.target_column,
                id_column=config.data.id_column,
            )
            trainer = BaselineTrainingPipeline(
                models_dir=config.paths.models_dir,
                experiments_dir=config.paths.experiments_dir,
                best_model_path=config.model.model_path,
                random_state=config.training.random_state,
                selection_metric=config.training.selection_metric,
                save_all_models=config.training.save_all_models,
            )
            experiment_report = trainer.run(
                X=X,
                y=y,
                schema=loader.get_schema(),
                train_size=config.training.train_ratio,
                val_size=config.training.val_ratio,
                test_size=config.training.test_ratio,
            )
        except (DriftGuardError, ValueError) as exc:
            logger.error("Baseline training failed: %s", exc)
            print(f"[DriftGuard] Baseline training failed: {exc}", file=sys.stderr)
            return 1

        output_payload = {
            "validation": {
                "dataset_name": validation_report.dataset_name,
                "row_count": validation_report.row_count,
                "column_count": validation_report.column_count,
                "is_valid": validation_report.is_valid,
            },
            "training": experiment_report.to_dict(),
        }
        print(json.dumps(output_payload, indent=2))
        return 0

    if args.train_all_models:
        dataset_path = args.dataset if args.dataset is not None else config.data.reference_file
        if not dataset_path.is_absolute():
            dataset_path = (project_root / dataset_path).resolve()

        loader = TelcoChurnDataLoader(
            file_path=dataset_path,
            strict_schema=config.data.strict_schema,
            require_target=True,
            allow_missing_total_charges=config.data.allow_missing_total_charges,
        )
        try:
            df, _ = loader.load_and_validate()
            X, y = prepare_telco_features_and_target(
                df=df,
                target_column=config.data.target_column,
                id_column=config.data.id_column,
            )
            mm_pipeline = MultiModelTrainingPipeline(
                registry_dir=config.paths.models_dir / "registry",
                experiments_dir=config.paths.experiments_dir,
                random_state=config.training.random_state,
                selection_metric=config.training.selection_metric,
            )
            mm_report = mm_pipeline.run(
                X=X,
                y=y,
                schema=loader.get_schema(),
                train_size=config.training.train_ratio,
                val_size=config.training.val_ratio,
                test_size=config.training.test_ratio,
            )
        except (DriftGuardError, ValueError) as exc:
            logger.error("Multi-model training failed: %s", exc)
            print(f"[DriftGuard] Multi-model training failed: {exc}", file=sys.stderr)
            return 1

        print(json.dumps(mm_report.to_dict(), indent=2))
        return 0

    if args.run_stream:
        overrides: dict[str, object] = {}
        if args.dataset is not None:
            ds_path = args.dataset
            if not ds_path.is_absolute():
                ds_path = (project_root / ds_path).resolve()
            overrides["dataset_path"] = ds_path
        if args.stream_mode is not None:
            overrides["delivery_mode"] = args.stream_mode
        if args.batch_size is not None:
            overrides["batch_size"] = args.batch_size
        if args.interval is not None:
            overrides["arrival_interval_seconds"] = args.interval
        if args.max_records is not None:
            overrides["max_records"] = args.max_records
        if args.output_format is not None:
            overrides["output_format"] = args.output_format

        try:
            stream_cfg = StreamConfig.from_driftguard_config(config, **overrides)
            producer = StreamingProducer(config=stream_cfg)
            consumer = StreamingConsumer.from_config(config=config, stream_config=stream_cfg)
            stream_summary = consumer.consume_stream(producer=producer, persist=True)
        except (DriftGuardError, ValueError, TypeError) as exc:
            logger.error("Streaming execution failed: %s", exc)
            print(f"[DriftGuard] Streaming execution failed: {exc}", file=sys.stderr)
            return 1

        stream_output = {
            "stream_config": stream_cfg.to_dict(),
            "model": consumer.model_adapter.get_metadata(),
            "summary": stream_summary.to_dict(),
        }
        print(json.dumps(stream_output, indent=2))
        return 0

    if args.run_live:
        try:
            with LiveMonitoringRunner(
                config=config,
                mode=args.live_mode,
                batch_size=args.batch_size,
                window_size=args.window_size,
                interval_seconds=args.interval,
                max_records=args.max_records,
                label_delay_batches=args.label_delay_batches,
                label_arrival_ratio=args.label_ratio,
            ) as runner:
                def _handle_signal(signum: int, _frame: object) -> None:
                    logger.info("Received signal %d; stopping live runner gracefully.", signum)
                    runner.stop()

                signal.signal(signal.SIGINT, _handle_signal)
                if hasattr(signal, "SIGTERM"):
                    signal.signal(signal.SIGTERM, _handle_signal)

                live_summary = runner.run()
        except (DriftGuardError, ValueError, TypeError) as exc:
            logger.error("Live monitoring execution failed: %s", exc)
            print(f"[DriftGuard] Live monitoring execution failed: {exc}", file=sys.stderr)
            return 1

        print(json.dumps({"live_summary": live_summary.to_dict()}, indent=2))
        return 0

    if args.run_multi_model_monitor:
        try:
            with MultiModelMonitoringRunner(
                config=config,
                mode=args.multi_mode,
                batch_size=args.batch_size if args.batch_size is not None else config.live.batch_size,
                window_size=args.window_size if args.window_size is not None else config.live.monitoring_window_size,
                interval_seconds=args.interval if args.interval is not None else 0.0,
                max_records=args.max_records if args.max_records is not None else (200 if args.multi_mode == "finite" else None),
                label_delay_batches=args.label_delay_batches if args.label_delay_batches is not None else config.live.label_delay_batches,
                label_arrival_ratio=args.label_ratio if args.label_ratio is not None else config.live.label_arrival_ratio,
            ) as mm_runner:
                def _handle_mm_signal(signum: int, _frame: object) -> None:
                    logger.info("Received signal %d; stopping multi-model runner gracefully.", signum)
                    mm_runner.stop()

                signal.signal(signal.SIGINT, _handle_mm_signal)
                if hasattr(signal, "SIGTERM"):
                    signal.signal(signal.SIGTERM, _handle_mm_signal)

                mm_summary = mm_runner.run(flush_remaining_labels_on_end=(args.multi_mode == "finite"))
        except (DriftGuardError, ValueError, TypeError) as exc:
            logger.error("Multi-model monitoring execution failed: %s", exc)
            print(f"[DriftGuard] Multi-model monitoring execution failed: {exc}", file=sys.stderr)
            return 1

        print(json.dumps({"multi_model_summary": mm_summary}, indent=2))
        return 0

    if args.run_cross_model_drift:
        try:
            exp_cfg = CrossModelDriftExperimentConfig(
                chunk_size=args.window_size if args.window_size is not None else config.simulation.default_chunk_size,
                drift_type=args.drift_type,
                drift_start_window=args.drift_start_window,
                drifted_feature=args.drift_feature,
                drift_magnitude=args.drift_magnitude,
                label_availability_rate=args.label_ratio if args.label_ratio is not None else 0.85,
                label_delay_windows=args.label_delay_batches if args.label_delay_batches is not None else 1,
            )
            experiment = CrossModelDriftExperiment(config=config, experiment_config=exp_cfg)
            drift_report = experiment.run(save_report=True)
        except (DriftGuardError, ValueError, TypeError) as exc:
            logger.error("Cross-model drift experiment failed: %s", exc)
            print(f"[DriftGuard] Cross-model drift experiment failed: {exc}", file=sys.stderr)
            return 1

        print(json.dumps({"cross_model_drift_comparison": drift_report.get("summary")}, indent=2))
        return 0

    summary = {
        "project": config.project_name,
        "version": __version__,
        "environment": config.environment,
        "registered_adapters": list_registered_adapters(),
        "configured_adapter": config.model.adapter_type,
        "configured_model_path": str(config.model.model_path),
        "model_artifact_present": config.model.model_path.exists(),
        "configured_reference_dataset": str(config.data.reference_file),
        "reference_dataset_present": config.data.reference_file.exists(),
    }
    print(json.dumps(summary, indent=2))

    if not config.data.reference_file.exists():
        logger.warning(
            "Reference dataset not found at '%s'. Place the real IBM Telco Customer Churn CSV there before Phase 2.",
            config.data.reference_file,
        )

    return 0


def main() -> None:
    """Standard script entrypoint."""
    sys.exit(run_cli())


if __name__ == "__main__":
    main()
