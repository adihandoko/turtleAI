"""Structured application and audit logging for TurtleAI."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from turtleai.config import LoggingConfig

APP_LOG_FILENAME = "turtleai.log"
AUDIT_LOG_FILENAME = "audit.jsonl"


def setup_logging(config: LoggingConfig, logger_name: str = "turtleai") -> logging.Logger:
    """Configure rotating file logging for TurtleAI without duplicating handlers."""
    log_dir = Path(config.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(logger_name)
    level = getattr(logging, config.level.upper(), logging.INFO)
    logger.setLevel(level)
    logger.propagate = False

    # Close and clear existing handlers so repeated calls (e.g. in tests) are clean
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S%z",
    )

    file_handler = RotatingFileHandler(
        filename=log_dir / APP_LOG_FILENAME,
        maxBytes=config.max_bytes,
        backupCount=config.backup_count,
        encoding="utf-8",
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


class AuditLogger:
    """Append-only JSONL audit logger for instructions, plans, commands, tests, and errors."""

    def __init__(self, log_dir: str | Path, session_id: str = "default") -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.audit_path = self.log_dir / AUDIT_LOG_FILENAME
        self.session_id = session_id

    def record(
        self,
        event_type: str,
        payload: dict[str, Any],
        phase: str = "init",
    ) -> dict[str, Any]:
        """Append a single structured audit record to audit.jsonl."""
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "session_id": self.session_id,
            "phase": phase,
            "event_type": event_type,
            "payload": payload,
        }
        with self.audit_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry


def read_log_tail(log_path: Path, lines: int = 50) -> list[str]:
    """Read the last `lines` lines from a log file, returning [] if missing."""
    if not log_path.exists():
        return []
    if lines <= 0:
        return []
    content = log_path.read_text(encoding="utf-8").splitlines()
    return content[-lines:]
