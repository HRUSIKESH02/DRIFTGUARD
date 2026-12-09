"""Centralized logging configuration for DriftGuard."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

from .config import LoggingConfig

_ROOT_LOGGER_NAME = "driftguard"
_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(
    config: Optional[LoggingConfig] = None,
    logs_dir: Optional[Path | str] = None,
    level_override: Optional[str] = None,
) -> logging.Logger:
    """Configure the root DriftGuard logger with console and optional rotating file handlers."""
    cfg = config or LoggingConfig()
    effective_level = (level_override or cfg.level).upper()
    numeric_level = getattr(logging, effective_level, None)
    if not isinstance(numeric_level, int):
        raise ValueError(f"Unsupported logging level: '{effective_level}'.")

    logger = logging.getLogger(_ROOT_LOGGER_NAME)
    logger.setLevel(numeric_level)
    logger.propagate = False

    # Close and clear existing handlers so repeated setup calls remain idempotent.
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(fmt=_LOG_FORMAT, datefmt=_DATE_FORMAT)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if cfg.log_to_file:
        target_dir = Path(logs_dir) if logs_dir is not None else Path("logs")
        target_dir.mkdir(parents=True, exist_ok=True)
        log_file_path = target_dir / cfg.log_file_name

        file_handler = RotatingFileHandler(
            filename=log_file_path,
            maxBytes=cfg.max_bytes,
            backupCount=cfg.backup_count,
            encoding="utf-8",
        )
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """Return a namespaced child logger under the DriftGuard root logger."""
    if not name:
        return logging.getLogger(_ROOT_LOGGER_NAME)
    if name == _ROOT_LOGGER_NAME or name.startswith(f"{_ROOT_LOGGER_NAME}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{_ROOT_LOGGER_NAME}.{name}")
