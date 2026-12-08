"""Session memory, task history, and persistence store (Phase 3)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from turtleai.agent.safety import CommandSafetyPolicy


class StepRecord(BaseModel):
    """Recorded history of a single agent iteration."""

    iteration: int
    step_id: int
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    success: bool
    output: str = ""
    error: str | None = None
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class SessionRecord(BaseModel):
    """Full persisted record of a TurtleAI run session."""

    session_id: str
    instruction_path: str
    raw_instruction: str
    workspace: str
    plan_steps: list[dict[str, Any]] = Field(default_factory=list)
    history: list[StepRecord] = Field(default_factory=list)
    modified_files: list[str] = Field(default_factory=list)
    test_results: list[dict[str, Any]] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    retries: list[dict[str, Any]] = Field(default_factory=list)
    final_status: str = "in_progress"
    summary: str = ""
    updated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class SessionMemory:
    """Persists step history, modified files, and errors atomically to JSON."""

    def __init__(self, memory_path: str | Path) -> None:
        self.memory_path = Path(memory_path)

    def save(self, record: SessionRecord) -> SessionRecord:
        self.memory_path.parent.mkdir(parents=True, exist_ok=True)
        updated = record.model_copy(
            update={"updated_at": datetime.now(timezone.utc).isoformat()}
        )
        tmp = self.memory_path.with_suffix(".json.tmp")
        tmp.write_text(updated.model_dump_json(indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.memory_path)
        return updated

    def load(self) -> SessionRecord | None:
        if not self.memory_path.exists():
            return None
        data = json.loads(self.memory_path.read_text(encoding="utf-8"))
        return SessionRecord.model_validate(data)


class RecoverySummary(BaseModel):
    """Safe recovery metadata extracted from an interrupted session."""

    session_id: str
    instruction_path: str
    workspace: str
    completed_iterations: int
    skipped_destructive_commands: list[str] = Field(default_factory=list)
    resumable: bool = True


def find_latest_recoverable_session(log_dir: str | Path) -> Path | None:
    """Return the most recently modified interrupted session JSON file, if any."""
    directory = Path(log_dir)
    if not directory.exists():
        return None
    candidates = sorted(
        directory.glob("session_*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for path in candidates:
        try:
            rec = SessionMemory(path).load()
        except Exception:
            continue
        if rec is not None and rec.final_status in {"in_progress", "paused", "stopped"}:
            return path
    return None


def analyze_recovery(
    record: SessionRecord,
    safety_policy: CommandSafetyPolicy | None = None,
) -> RecoverySummary:
    """Inspect an interrupted session and flag destructive commands so they are never auto-replayed."""
    policy = safety_policy or CommandSafetyPolicy()
    skipped: list[str] = []
    for step in record.history:
        if step.tool == "run_command":
            cmd = str(step.arguments.get("command", ""))
            if cmd and policy.is_destructive(cmd):
                skipped.append(cmd)
    return RecoverySummary(
        session_id=record.session_id,
        instruction_path=record.instruction_path,
        workspace=record.workspace,
        completed_iterations=len(record.history),
        skipped_destructive_commands=skipped,
        resumable=(record.final_status != "completed"),
    )
