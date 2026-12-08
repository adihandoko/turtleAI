"""Unit tests for preflight instruction complexity check and automatic task decomposition."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from turtleai.agent.controller import AgentController
from turtleai.agent.decomposer import TaskDecomposer, assess_instruction_for_split
from turtleai.agent.planner import parse_instruction_file
from turtleai.config import AssistConfig, HardwareConfig, TurtleConfig
from turtleai.hardware.thermal_monitor import HardwareGuard
from turtleai.logging_setup import AuditLogger
from turtleai.runtime.gemini_assist import GeminiAssistClient
from turtleai.runtime.llama_runtime import InferenceResult, OfflineReadinessReport
from turtleai.state import StateStore


class _CoolCPU:
    def read_usage_percent(self, sample_interval_s: float = 0.0) -> float:
        return 10.0


class _CoolMem:
    def read_usage_percent(self) -> float:
        return 40.0

    def read_process_rss_mb(self) -> float:
        return 50.0


class _CoolThermal:
    def read_temperature_c(self) -> float:
        return 50.0


class _ScriptedRuntime:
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

    def generate(self, prompt: str, **kwargs: Any) -> InferenceResult:
        text = self.responses.pop(0) if self.responses else '{"tool":"finish","arguments":{"summary":"done"}}'
        return InferenceResult(
            prompt=prompt,
            text=text,
            model_name="fake-3b",
            threads_used=1,
            duration_seconds=0.01,
            exit_code=0,
        )


def test_assess_instruction_checks_char_size_files_and_target_lines(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()

    # 1) Small single-file instruction -> no split
    small = tmp_path / "small.md"
    small.write_text("# Objective\nAdd helper.\n\n## Allowed Files\n- helper.go\n", encoding="utf-8")
    res_small = assess_instruction_for_split(parse_instruction_file(small), ws, max_chars=500, max_allowed_files=1)
    assert res_small.should_split is False

    # 2) Large character count -> split
    large = tmp_path / "large.md"
    large.write_text("# Objective\n" + ("Refactor domain logic. " * 40) + "\n", encoding="utf-8")
    res_large = assess_instruction_for_split(parse_instruction_file(large), ws, max_chars=300, max_allowed_files=1)
    assert res_large.should_split is True
    assert any("chars > threshold" in r for r in res_large.reasons)

    # 3) Multiple allowed files -> split
    multi = tmp_path / "multi.md"
    multi.write_text(
        "# Objective\nImplement password policy.\n\n## Allowed Files\n- internal/app/auth/password_test.go\n- internal/app/auth/password.go\n",
        encoding="utf-8",
    )
    res_multi = assess_instruction_for_split(parse_instruction_file(multi), ws, max_chars=1500, max_allowed_files=1)
    assert res_multi.should_split is True
    assert any("allowed_files count" in r for r in res_multi.reasons)

    # 4) Existing huge target file -> split
    (ws / "handlers.go").write_text("\n".join(f"// line {i}" for i in range(600)) + "\n", encoding="utf-8")
    big_target = tmp_path / "big_target.md"
    big_target.write_text("# Objective\nEdit handlers.\n\n## Allowed Files\n- handlers.go\n", encoding="utf-8")
    res_big = assess_instruction_for_split(
        parse_instruction_file(big_target), ws, max_chars=1500, max_allowed_files=1, max_target_file_lines=500
    )
    assert res_big.should_split is True
    assert res_big.target_file_max_lines == 600


def test_decomposer_deterministic_fallback_orders_impl_before_test(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    md = tmp_path / "task.md"
    md.write_text(
        "# Objective\nCreate PasswordPolicy and unit tests.\n\n"
        "## Allowed Files\n- internal/app/auth/password_test.go\n- internal/app/auth/password.go\n",
        encoding="utf-8",
    )
    decomposer = TaskDecomposer()
    out_files = decomposer.decompose(parse_instruction_file(md), ws, tmp_path / "subtasks")
    assert len(out_files) == 2
    first_parsed = parse_instruction_file(out_files[0])
    second_parsed = parse_instruction_file(out_files[1])
    assert first_parsed.allowed_files == ["internal/app/auth/password.go"]
    assert second_parsed.allowed_files == ["internal/app/auth/password_test.go"]


def test_controller_auto_splits_and_runs_subtasks_sequentially(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    log_dir = tmp_path / "logs"
    md = tmp_path / "auth_task.md"
    md.write_text(
        "# Objective\nCreate PasswordPolicy and unit tests.\n\n"
        "## Allowed Files\n- internal/app/auth/password.go\n- internal/app/auth/password_test.go\n",
        encoding="utf-8",
    )

    assist_replies = [
        # 1) Decompose call
        json.dumps({
            "subtasks": [
                {
                    "title": "Create password.go",
                    "objective": "Implement PasswordPolicy in internal/app/auth/password.go",
                    "allowed_files": ["internal/app/auth/password.go"],
                },
                {
                    "title": "Create password_test.go",
                    "objective": "Add unit tests in internal/app/auth/password_test.go",
                    "allowed_files": ["internal/app/auth/password_test.go"],
                },
            ]
        }),
        # 2) Plan for subtask 1
        json.dumps({"steps": [{"title": "Write password.go", "description": "Create file"}]}),
        # 3) Plan for subtask 2
        json.dumps({"steps": [{"title": "Write password_test.go", "description": "Create test"}]}),
    ]

    def fake_agy(argv: list[str], timeout_seconds: int) -> tuple[int, str, str]:
        return 0, assist_replies.pop(0), ""

    assist_cfg = AssistConfig(enabled=True, provider="antigravity", use_for_planning=True)
    cfg = TurtleConfig(
        mode="rabbit",
        logging={"log_dir": str(log_dir)},
        paths={"state_file": str(log_dir / "state.json")},
        execution={"auto_split": True, "split_char_threshold": 1500, "split_max_files": 1},
        assist=assist_cfg,
    )
    audit = AuditLogger(log_dir)
    assist_client = GeminiAssistClient(assist_cfg, audit_logger=audit, subprocess_runner=fake_agy)

    rt = _ScriptedRuntime([
        # Subtask 1 execution
        json.dumps({"tool": "write_file", "arguments": {"path": "internal/app/auth/password.go", "content": "package auth\n"}}),
        json.dumps({"tool": "finish", "arguments": {"summary": "Created password.go"}}),
        # Subtask 2 execution
        json.dumps({"tool": "write_file", "arguments": {"path": "internal/app/auth/password_test.go", "content": "package auth\n"}}),
        json.dumps({"tool": "finish", "arguments": {"summary": "Created password_test.go"}}),
    ])
    guard = HardwareGuard(
        config=HardwareConfig(),
        configured_mode="rabbit",
        cpu_monitor=_CoolCPU(),  # type: ignore[arg-type]
        memory_monitor=_CoolMem(),  # type: ignore[arg-type]
        thermal_monitor=_CoolThermal(),  # type: ignore[arg-type]
        sleep_fn=lambda _: None,
    )
    messages: list[str] = []
    controller = AgentController(
        config=cfg,
        runtime=rt,  # type: ignore[arg-type]
        state_store=StateStore(log_dir / "state.json"),
        audit_logger=audit,
        hardware_guard=guard,
        assist_client=assist_client,
        progress_callback=messages.append,
        sleep_fn=lambda _: None,
    )

    report = controller.run(md, workspace=ws)
    assert report.status == "completed"
    assert report.modified_files == [
        "internal/app/auth/password.go",
        "internal/app/auth/password_test.go",
    ]
    assert (ws / "internal/app/auth/password.go").exists()
    assert (ws / "internal/app/auth/password_test.go").exists()
    assert any("[preflight] Instruction check:" in m and "split=yes" in m for m in messages)
    assert any("[queue 1/2]" in m for m in messages)
    assert any("[queue 2/2]" in m for m in messages)

    # Micro-tasks were saved inside sibling `turtleAi/` folder and marked *.done.md
    sibling_dir = md.parent / "turtleAi"
    assert sibling_dir.is_dir()
    done_files = sorted(sibling_dir.glob("*.done.md"))
    assert len(done_files) == 2
    assert "<!-- turtleai:status=done -->" in done_files[0].read_text(encoding="utf-8")
    assert "✅ DONE" in done_files[0].read_text(encoding="utf-8")
    q_state = json.loads((sibling_dir / "queue_state.json").read_text(encoding="utf-8"))
    assert all(item["status"] == "done" for item in q_state["subtasks"])


def test_controller_resumes_sibling_turtleai_queue_skipping_done_subtasks(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    log_dir = tmp_path / "logs"
    ai_dir = tmp_path / "AI"
    ai_dir.mkdir()
    md = ai_dir / "001-big-plan.md"
    md.write_text(
        "# Objective\nBig plan.\n\n## Allowed Files\n- a.go\n- b.go\n",
        encoding="utf-8",
    )

    # Pre-populate AI/turtleAi with 1st subtask already done and 2nd pending
    q_dir = ai_dir / "turtleAi"
    q_dir.mkdir()
    (q_dir / "01-a.done.md").write_text(
        "<!-- turtleai:status=done -->\n> **Status:** ✅ DONE\n\n# Objective\nCreate a.go\n",
        encoding="utf-8",
    )
    (q_dir / "02-b.md").write_text(
        "# Objective\nCreate b.go\n\n## Allowed Files\n- b.go\n",
        encoding="utf-8",
    )
    (q_dir / "queue_state.json").write_text(
        json.dumps({
            "source_instruction": str(md.resolve()),
            "subtasks": [
                {"file": "01-a.done.md", "status": "done", "session_id": "prev1", "modified_files": ["a.go"]},
                {"file": "02-b.md", "status": "pending", "session_id": "", "modified_files": []},
            ],
        }),
        encoding="utf-8",
    )

    cfg = TurtleConfig(
        mode="rabbit",
        logging={"log_dir": str(log_dir)},
        paths={"state_file": str(log_dir / "state.json")},
        execution={"auto_split": True, "split_char_threshold": 1500, "split_max_files": 1},
    )
    rt = _ScriptedRuntime([
        # Only subtask 2 runs: plan -> write b.go -> finish
        json.dumps({"steps": [{"title": "Write b.go", "description": "Create b.go"}]}),
        json.dumps({"tool": "write_file", "arguments": {"path": "b.go", "content": "package main\n"}}),
        json.dumps({"tool": "finish", "arguments": {"summary": "Created b.go"}}),
    ])
    guard = HardwareGuard(
        config=HardwareConfig(),
        configured_mode="rabbit",
        cpu_monitor=_CoolCPU(),  # type: ignore[arg-type]
        memory_monitor=_CoolMem(),  # type: ignore[arg-type]
        thermal_monitor=_CoolThermal(),  # type: ignore[arg-type]
        sleep_fn=lambda _: None,
    )
    messages: list[str] = []
    controller = AgentController(
        config=cfg,
        runtime=rt,  # type: ignore[arg-type]
        state_store=StateStore(log_dir / "state.json"),
        audit_logger=AuditLogger(log_dir),
        hardware_guard=guard,
        progress_callback=messages.append,
        sleep_fn=lambda _: None,
    )
    report = controller.run(md, workspace=ws)
    assert report.status == "completed"
    assert (ws / "b.go").exists()
    assert (q_dir / "02-b.done.md").exists()
    assert any("Skipping already completed: 01-a.done.md" in m for m in messages)
