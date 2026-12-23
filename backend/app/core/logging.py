"""Structured JSON logging helpers for pipeline latency and stage observability."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

LOGGER_NAME = "aegis_net"


def configure_logging(level: str = "INFO") -> None:
    """Configure root logger for structured AEGIS-Net logs."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(numeric_level)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)


def log_stage(
    event_id: str,
    stage: str,
    elapsed_ms: float,
    **extra: Any,
) -> None:
    """Emit a structured log record tracking event_id, stage, and elapsed_ms."""
    logger = logging.getLogger(LOGGER_NAME)
    payload: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event_id": event_id,
        "stage": stage,
        "elapsed_ms": round(elapsed_ms, 2),
        **extra,
    }
    logger.info(json.dumps(payload, default=str))
