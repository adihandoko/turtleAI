"""Integration tests for Phase 7: Crash recovery, HardwareGuard integration, and full workflow."""

from __future__ import annotations

import json
from pathlib import Path

from turtleai.agent.controller import AgentController
from turtleai.agent.memory import (
    SessionMemory,
    SessionRecord,
    StepRecord,
    analyze_recovery,
    find_latest_recoverable_session,
)
from turtleai.config import HardwareConfig, TurtleConfig
from turtleai.hardware.thermal_monitor import HardwareGuard
from turtleai.logging_setup import AUDIT_LOG_FILENAME, AuditLogger
from turtleai.runtime.llama_runtime import InferenceResult, OfflineReadinessReport
from turtleai.state import StateStore


class StubCPU:
    def read_usage_percent(self, sample_interval_s: float = 0.0) -> float:
        return 25.0


class StubMem:
    def read_usage_percent(self) -> float:
        return 45.0

    def read_process_rss_mb(self) -> float:
        return 60.0


class SequenceThermal:
    def __init__(self, temps: list[float]) -> None:
        self.temps = list(temps)

    def read_temperature_c(self) -> float:
        return self.temps.pop(0) if len(self.temps) > 1 else self.temps[0]


class FakeRuntime:
    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)

    def verify_offline_readiness(self) -> OfflineReadinessReport:
        return OfflineReadinessReport(
            ready=True,
            binary_path="/fake/llama-cli",
            binary_ok=True,
            model_path="/fake/model.gguf",
            model_ok=True,
        )

    def generate(
        self,
        prompt: str,
        max_tokens: int = 512,
        system_prompt: str | None = None,
        timeout_seconds: int | None = None,
        max_cores: int | None = None,
        cpu_duty_cycle: float = 1.0,
    ) -> InferenceResult:
        text = self.responses.pop(0) if self.responses else '{"tool":"finish","arguments":{"summary":"done"}}'
        return InferenceResult(
            prompt=prompt,
            text=text,
            model_name="fake-model",
            threads_used=max_cores or 1,
            duration_seconds=0.01,
            exit_code=0,
        )


def test_recovery_detects_and_never_replays_destructive_commands(tmp_path: Path) -> None:
    log_dir = tmp_path / "logs"
    ws = tmp_path / "ws"
    ws.mkdir()
    instr = tmp_path / "task.md"
    instr.write_text("# Objective\nFinish module safely.\n", encoding="utf-8")

    # Simulate an interrupted session containing a destructive command in prior history
    session_file = log_dir / "session_interrupted01.json"
    SessionMemory(session_file).save(
        SessionRecord(
            session_id="interrupted01",
            instruction_path=str(instr),
            raw_instruction="# Objective\nFinish module safely.\n",
            workspace=str(ws),
            history=[
                StepRecord(
                    iteration=1,
                    step_id=1,
                    tool="run_command",
                    arguments={"command": "rm -rf old_build"},
                    success=False,
                    error="Interrupted",
                )
            ],
            final_status="in_progress",
        )
    )

    found = find_latest_recoverable_session(log_dir)
    assert found == session_file

    loaded = SessionMemory(found).load()
    assert loaded is not None
    summary = analyze_recovery(loaded)
    assert summary.resumable is True
    assert "rm -rf old_build" in summary.skipped_destructive_commands

    # Recover safely with a cool hardware guard and fake runtime
    cfg = TurtleConfig(
        logging={"log_dir": str(log_dir)},
        paths={"state_file": str(log_dir / "state.json")},
    )
    guard = HardwareGuard(
        config=HardwareConfig(),
        configured_mode="eco",
        cpu_monitor=StubCPU(),  # type: ignore[arg-type]
        memory_monitor=StubMem(),  # type: ignore[arg-type]
        thermal_monitor=SequenceThermal([50.0]),  # type: ignore[arg-type]
        sleep_fn=lambda _: None,
    )
    rt = FakeRuntime([
        json.dumps({"steps": [{"title": "Verify", "description": "Finish"}]}),
        json.dumps({"tool": "finish", "arguments": {"summary": "Recovered safely without rm."}}),
    ])
    controller = AgentController(
        config=cfg,
        runtime=rt,  # type: ignore[arg-type]
        state_store=StateStore(log_dir / "state.json"),
        audit_logger=AuditLogger(log_dir),
        hardware_guard=guard,
        sleep_fn=lambda _: None,
    )
    report = controller.recover(session_file)
    assert report.status == "completed"
    audit_text = (log_dir / AUDIT_LOG_FILENAME).read_text(encoding="utf-8")
    assert "session_recovery_started" in audit_text
    assert "rm -rf old_build" in audit_text


def test_controller_waits_through_hardware_cooldown_and_resumes(tmp_path: Path) -> None:
    log_dir = tmp_path / "logs"
    ws = tmp_path / "ws"
    ws.mkdir()
    instr = tmp_path / "task.md"
    instr.write_text("# Objective\nCreate ok.txt\n", encoding="utf-8")

    cfg = TurtleConfig(
        logging={"log_dir": str(log_dir)},
        paths={"state_file": str(log_dir / "state.json")},
    )
    # First reading 80°C (triggers COOL DOWN), then 65°C (still cooling), then 58°C (resumes!)
    guard = HardwareGuard(
        config=HardwareConfig(warning_temp_c=65.0, pause_temp_c=78.0, resume_temp_c=60.0),
        configured_mode="balanced",
        cpu_monitor=StubCPU(),  # type: ignore[arg-type]
        memory_monitor=StubMem(),  # type: ignore[arg-type]
        thermal_monitor=SequenceThermal([80.0, 65.0, 58.0, 55.0]),  # type: ignore[arg-type]
        sleep_fn=lambda _: None,
    )
    rt = FakeRuntime([
        json.dumps({"steps": [{"title": "Write ok.txt", "description": "Write file"}]}),
        json.dumps({"tool": "write_file", "arguments": {"path": "ok.txt", "content": "ok"}}),
        json.dumps({"tool": "finish", "arguments": {"summary": "Done after cooldown"}}),
    ])
    controller = AgentController(
        config=cfg,
        runtime=rt,  # type: ignore[arg-type]
        state_store=StateStore(log_dir / "state.json"),
        audit_logger=AuditLogger(log_dir),
        hardware_guard=guard,
        sleep_fn=lambda _: None,
    )
    report = controller.run(instr, workspace=ws)
    assert report.status == "completed"
    assert (ws / "ok.txt").read_text(encoding="utf-8") == "ok"


def test_controller_blocks_planning_inference_when_overheated(tmp_path: Path) -> None:
    log_dir = tmp_path / "logs"
    ws = tmp_path / "ws"
    ws.mkdir()
    instr = tmp_path / "task.md"
    instr.write_text("# Objective\nShould not run while hot.\n", encoding="utf-8")

    cfg = TurtleConfig(
        logging={"log_dir": str(log_dir)},
        paths={"state_file": str(log_dir / "state.json")},
    )
    hot_guard = HardwareGuard(
        config=HardwareConfig(warning_temp_c=65.0, pause_temp_c=78.0, resume_temp_c=60.0),
        configured_mode="eco",
        cpu_monitor=StubCPU(),  # type: ignore[arg-type]
        memory_monitor=StubMem(),  # type: ignore[arg-type]
        thermal_monitor=SequenceThermal([95.0]),  # type: ignore[arg-type]
        sleep_fn=lambda _: None,
    )

    class CountingRuntime(FakeRuntime):
        def __init__(self) -> None:
            super().__init__([])
            self.call_count = 0

        def generate(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            self.call_count += 1
            return super().generate(*args, **kwargs)

    rt = CountingRuntime()
    messages: list[str] = []
    controller = AgentController(
        config=cfg,
        runtime=rt,  # type: ignore[arg-type]
        state_store=StateStore(log_dir / "state.json"),
        audit_logger=AuditLogger(log_dir),
        hardware_guard=hot_guard,
        progress_callback=messages.append,
        sleep_fn=lambda _: None,
    )
    report = controller.run(instr, workspace=ws)
    assert report.status == "paused"
    assert report.iterations == 0
    assert rt.call_count == 0
    assert any("[COOL_DOWN]" in m for m in messages)
