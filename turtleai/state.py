"""Runtime status and control state persistence for TurtleAI CLI."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

ExecutionStatus = Literal[
    "idle",
    "running",
    "paused",
    "stopped",
    "cooling_down",
    "completed",
    "failed",
]


class RuntimeState(BaseModel):
    """Snapshot of TurtleAI runtime status displayed by `turtle status`."""

    current_task: str = "none"
    current_phase: str = "idle"
    current_model: str = "unconfigured"
    mode: Literal["eco", "balanced", "rabbit"] = "eco"
    cpu_usage: float | None = None
    ram_usage: float | None = None
    temperature_c: float | None = None
    iteration_count: int = Field(default=0, ge=0)
    test_status: str = "not_run"
    execution_status: ExecutionStatus = "idle"
    updated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class StateStore:
    """JSON-backed runtime state store for status, pause, resume, and stop."""

    def __init__(self, state_file: str | Path) -> None:
        self.state_file = Path(state_file)

    def load(
        self,
        default_model: str = "unconfigured",
        default_mode: Literal["eco", "balanced", "rabbit"] = "eco",
    ) -> RuntimeState:
        """Load persisted runtime state, or return a fresh idle state."""
        if not self.state_file.exists():
            return RuntimeState(current_model=default_model, mode=default_mode)
        raw = json.loads(self.state_file.read_text(encoding="utf-8"))
        return RuntimeState.model_validate(raw)

    def save(self, state: RuntimeState) -> RuntimeState:
        """Persist runtime state atomically via temp file replacement."""
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        updated = state.model_copy(
            update={"updated_at": datetime.now(timezone.utc).isoformat()}
        )
        tmp_path = self.state_file.with_suffix(".json.tmp")
        tmp_path.write_text(updated.model_dump_json(indent=2) + "\n", encoding="utf-8")
        tmp_path.replace(self.state_file)
        return updated

    def transition(
        self,
        new_status: ExecutionStatus,
        default_model: str = "unconfigured",
        default_mode: Literal["eco", "balanced", "rabbit"] = "eco",
    ) -> RuntimeState:
        """Update execution_status and persist."""
        state = self.load(default_model=default_model, default_mode=default_mode)
        state = state.model_copy(update={"execution_status": new_status})
        return self.save(state)
