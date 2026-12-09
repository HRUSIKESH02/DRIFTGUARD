"""Tests for ConfigManager and logging utilities."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import tempfile
import unittest

from src.core import (
    ConfigManager,
    ConfigurationError,
    LoggingConfig,
    get_logger,
    setup_logging,
)


class TestConfigAndLogging(unittest.TestCase):
    """Verify configuration loading, validation, path resolution, and logging."""

    def test_load_default_config(self) -> None:
        project_root = Path(__file__).resolve().parent.parent
        manager = ConfigManager(project_root=project_root)
        cfg = manager.load("configs/default_config.json")

        self.assertEqual(cfg.project_name, "DriftGuard")
        self.assertEqual(cfg.model.adapter_type, "sklearn")
        self.assertEqual(cfg.data.target_column, "Churn")
        self.assertTrue(cfg.paths.reference_data_dir.is_absolute())
        self.assertEqual(cfg.paths.reference_data_dir, (project_root / "data/reference").resolve())

    def test_missing_config_raises_configuration_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            manager = ConfigManager(project_root=tmp_dir)
            with self.assertRaises(ConfigurationError):
                manager.load("configs/nonexistent.json")

    def test_invalid_threshold_raises_configuration_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            bad_cfg_path = Path(tmp_dir) / "bad_config.json"
            bad_cfg_path.write_text(
                json.dumps({"monitoring": {"data_drift_threshold": 1.5}}),
                encoding="utf-8",
            )
            manager = ConfigManager(project_root=tmp_dir)
            with self.assertRaises(ConfigurationError):
                manager.load(bad_cfg_path)

    def test_setup_logging_creates_rotating_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            logs_dir = Path(tmp_dir) / "logs"
            log_cfg = LoggingConfig(
                level="DEBUG",
                log_to_file=True,
                log_file_name="test_driftguard.log",
            )
            root_logger = setup_logging(config=log_cfg, logs_dir=logs_dir)
            child_logger = get_logger("tests.logging")
            child_logger.info("Phase 1 logging verification message.")

            for handler in list(root_logger.handlers):
                handler.flush()
                root_logger.removeHandler(handler)
                handler.close()

            log_file = logs_dir / "test_driftguard.log"
            self.assertTrue(log_file.exists())
            content = log_file.read_text(encoding="utf-8")
            self.assertIn("Phase 1 logging verification message.", content)
            self.assertEqual(child_logger.parent.name, "driftguard")
            self.assertEqual(root_logger.level, logging.DEBUG)


if __name__ == "__main__":
    unittest.main()
