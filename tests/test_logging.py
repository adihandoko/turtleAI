"""Unit tests for rotating file logging, audit JSONL logging, and state store."""

import json
from pathlib import Path

from turtleai.config import LoggingConfig
from turtleai.logging_setup import (
    APP_LOG_FILENAME,
    AUDIT_LOG_FILENAME,
    AuditLogger,
    read_log_tail,
    setup_logging,
)
from turtleai.state import StateStore


def test_setup_logging_writes_to_file(tmp_path: Path) -> None:
    cfg = LoggingConfig(log_dir=str(tmp_path), level="INFO")
    logger = setup_logging(cfg, logger_name="turtleai.test_file")
    logger.info("phase1 test message")

    log_file = tmp_path / APP_LOG_FILENAME
    assert log_file.exists()
    content = log_file.read_text(encoding="utf-8")
    assert "phase1 test message" in content


def test_audit_logger_writes_valid_jsonl(tmp_path: Path) -> None:
    audit = AuditLogger(tmp_path, session_id="sess-001")
    entry = audit.record("plan_created", {"steps": 3}, phase="planning")

    audit_file = tmp_path / AUDIT_LOG_FILENAME
    assert audit_file.exists()
    lines = audit_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed["session_id"] == "sess-001"
    assert parsed["event_type"] == "plan_created"
    assert parsed["phase"] == "planning"
    assert parsed["payload"] == {"steps": 3}
    assert parsed["timestamp"] == entry["timestamp"]


def test_read_log_tail(tmp_path: Path) -> None:
    log_file = tmp_path / "sample.log"
    log_file.write_text("line1\nline2\nline3\nline4\n", encoding="utf-8")

    assert read_log_tail(log_file, lines=2) == ["line3", "line4"]
    assert read_log_tail(log_file, lines=0) == []
    assert read_log_tail(tmp_path / "missing.log", lines=10) == []


def test_state_store_persistence_and_transitions(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "runtime_state.json")
    initial = store.load(default_model="qwen2.5-coder-3b-q4_k_m", default_mode="eco")
    assert initial.execution_status == "idle"
    assert initial.current_model == "qwen2.5-coder-3b-q4_k_m"

    paused = store.transition("paused", default_model="qwen2.5-coder-3b-q4_k_m", default_mode="eco")
    assert paused.execution_status == "paused"

    reloaded = store.load()
    assert reloaded.execution_status == "paused"
    assert reloaded.current_model == "qwen2.5-coder-3b-q4_k_m"
