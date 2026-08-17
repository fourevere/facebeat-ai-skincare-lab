"""Idempotent loguru configuration."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from loguru import logger


def configure_logging(
    level: str | None = None,
    log_file: Path | None = None,
    *,
    serialize_file: bool = True,
) -> Any:
    """Reset loguru sinks and configure stderr plus an optional rotating file sink."""

    resolved_level = (level or os.getenv("COSMETIC_LOG_LEVEL", "INFO")).upper()
    logger.remove()
    logger.add(
        sys.stderr,
        level=resolved_level,
        colorize=True,
        enqueue=False,
        backtrace=False,
        diagnose=False,
    )
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        logger.add(
            log_file,
            level=resolved_level,
            rotation="10 MB",
            retention="30 days",
            encoding="utf-8",
            serialize=serialize_file,
            enqueue=True,
            backtrace=False,
            diagnose=False,
        )
    return logger


def get_logger() -> Any:
    """Return the shared loguru logger."""

    return logger

