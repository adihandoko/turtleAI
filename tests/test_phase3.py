"""Unit tests for Phase 3: Instruction parser, Planner, Validator, Executor, Memory, Controller."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from turtleai.agent.controller import AgentController
from turtleai.agent.executor import CommandExecutor
from turtleai.agent.memory import SessionMemory, SessionRecord
from turtleai.agent.planner import (
    InstructionParseError,
    TaskPlanner,
    parse_instruction_file,
    scan_workspace_files,
)
from turtleai.agent.validator import (
    ActionValidator,
    RestrictedCommandError,
    ValidationError,
)
from turtleai.config import HardwareConfig, TurtleConfig
from turtleai.hardware.thermal_monitor import HardwareGuard
from turtleai.logging_setup import AuditLogger
from turtleai.runtime.llama_runtime import InferenceResult, OfflineReadinessReport
from turtleai.state import StateStore


class FakeRuntime:
    """Deterministic offline stub of LlamaRuntime for Phase 3 unit tests."""

    def __init__(self, responses: list[str], ready: bool = True) -> None:
        self.responses = list(responses)
        self.ready = ready
        self.calls: list[str] = []

    def verify_offline_readiness(self) -> OfflineReadinessReport:
        return OfflineReadinessReport(
            ready=self.ready,
            binary_path="/fake/llama-cli" if self.ready else None,
            binary_ok=self.ready,
            model_path="/fake/model.gguf",
            model_ok=self.ready,
            errors=[] if self.ready else ["Fake runtime not ready"],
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
        self.calls.append(prompt)
        text = self.responses.pop(0) if self.responses else '{"tool":"finish","arguments":{"summary":"done"}}'
        return InferenceResult(
            prompt=prompt,
            text=text,
            model_name="fake-model",
            threads_used=max_cores or 1,
            duration_seconds=0.01,
            exit_code=0,
        )


def test_parse_instruction_markdown_and_txt(tmp_path: Path) -> None:
    md = tmp_path / "task.md"
    md.write_text(
        "# Tujuan Pekerjaan\n"
        "Buat fungsi penjumlahan.\n\n"
        "## Konteks Project\n"
        "Modul kalkulator sederhana.\n\n"
        "## File yang Boleh Diubah\n"
        "- calc.py\n"
        "- tests/test_calc.py\n\n"
        "## Batasan Teknis\n"
        "- Hanya standard library\n\n"
        "## Acceptance Criteria\n"
        "- add(2, 3) == 5\n\n"
        "## Testing Requirements\n"
        "- Jalankan pytest\n",
        encoding="utf-8",
    )
    parsed = parse_instruction_file(md)
    assert "Buat fungsi penjumlahan." in parsed.objective
    assert "kalkulator" in parsed.context
    assert parsed.allowed_files == ["calc.py", "tests/test_calc.py"]
    assert parsed.constraints == ["Hanya standard library"]
    assert parsed.acceptance_criteria == ["add(2, 3) == 5"]
    assert parsed.testing_requirements == ["Jalankan pytest"]

    empty = tmp_path / "empty.txt"
    empty.write_text("   \n", encoding="utf-8")
    with pytest.raises(InstructionParseError, match="empty"):
        parse_instruction_file(empty)


def test_planner_uses_runtime_json_and_falls_back_cleanly(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("print('hi')\n", encoding="utf-8")
    instr_file = tmp_path / "task.txt"
    instr_file.write_text("Objective:\nAdd greet function.\n", encoding="utf-8")
    parsed = parse_instruction_file(instr_file)

    assert "app.py" in scan_workspace_files(tmp_path)

    # Valid JSON plan from runtime
    rt = FakeRuntime([json.dumps({"steps": [{"title": "Read app.py", "description": "Inspect app.py"}]})])
    plan = TaskPlanner(runtime=rt).plan(parsed, tmp_path)  # type: ignore[arg-type]
    assert len(plan.steps) == 1
    assert plan.steps[0].title == "Read app.py"

    # Malformed output -> deterministic fallback plan
    rt_bad = FakeRuntime(["not json at all"])
    fallback_plan = TaskPlanner(runtime=rt_bad).plan(parsed, tmp_path)  # type: ignore[arg-type]
    assert len(fallback_plan.steps) == 3


def test_validator_enforces_json_shell_safety_and_file_scope() -> None:
    validator = ActionValidator(allowed_files=["calc.py"])

    # Valid fenced JSON
    call = validator.validate('```json\n{"tool": "run_command", "arguments": {"command": "pytest -q"}}\n```')
    assert call.tool == "run_command"

    # Free-form non-JSON rejected
    with pytest.raises(ValidationError):
        validator.validate("Just run pytest in bash please")

    # Shell injection rejected
    for bad_cmd in ("ls; rm -rf /", "pwd && whoami", "cat a.py | grep x", "ls $(id)"):
        with pytest.raises(ValidationError, match="Shell operator"):
            validator.validate(json.dumps({"tool": "run_command", "arguments": {"command": bad_cmd}}))

    # Restricted command rejected with RestrictedCommandError
    for restricted in ("rm file.txt", "sudo ls", "git push origin main"):
        with pytest.raises(RestrictedCommandError):
            validator.validate(json.dumps({"tool": "run_command", "arguments": {"command": restricted}}))

    # Unlisted command rejected
    with pytest.raises(ValidationError, match="not in allowed_commands"):
        validator.validate(json.dumps({"tool": "run_command", "arguments": {"command": "curl https://x.com"}}))

    # Out-of-scope write rejected
    with pytest.raises(ValidationError, match="outside instruction allowed_files"):
        validator.validate(json.dumps({"tool": "write_file", "arguments": {"path": "other.py", "content": "x=1"}}))


def test_executor_workspace_boundaries_and_commands(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    validator = ActionValidator()
    executor = CommandExecutor(workspace=ws, validator=validator, max_output_bytes=200)

    # Write & read inside workspace
    w_res = executor.execute(validator.validate(json.dumps({
        "tool": "write_file",
        "arguments": {"path": "hello.txt", "content": "hello turtle"},
    })))
    assert w_res.success is True
    assert w_res.modified_file == "hello.txt"

    r_res = executor.execute(validator.validate(json.dumps({
        "tool": "read_file",
        "arguments": {"path": "hello.txt"},
    })))
    assert r_res.success is True
    assert r_res.output == "hello turtle"

    # Path traversal blocked
    esc_res = executor.execute(validator.validate(json.dumps({
        "tool": "read_file",
        "arguments": {"path": "../outside.txt"},
    })))
    assert esc_res.success is False
    assert "escapes workspace" in (esc_res.error or "")

    # Allowed command executed with shell=False
    cmd_res = executor.execute(validator.validate(json.dumps({
        "tool": "run_command",
        "arguments": {"command": "ls"},
    })))
    assert cmd_res.success is True
    assert "hello.txt" in cmd_res.output


def test_session_memory_roundtrip(tmp_path: Path) -> None:
    mem = SessionMemory(tmp_path / "session.json")
    assert mem.load() is None
    saved = mem.save(SessionRecord(
        session_id="abc123",
        instruction_path="task.md",
        raw_instruction="Do X",
        workspace=str(tmp_path),
    ))
    loaded = mem.load()
    assert loaded is not None
    assert loaded.session_id == saved.session_id


def test_controller_end_to_end_and_retry_limit(tmp_path: Path) -> None:
    ws = tmp_path / "project"
    ws.mkdir()
    instr = tmp_path / "task.md"
    instr.write_text(
        "# Objective\nCreate greet.py\n\n# Allowed Files\n- greet.py\n",
        encoding="utf-8",
    )

    cfg = TurtleConfig(
        logging={"log_dir": str(tmp_path / "logs")},
        paths={"state_file": str(tmp_path / "logs" / "state.json")},
        execution={"max_retries": 2, "max_iterations": 10},
    )

    # 1) Successful multi-step run: plan -> write_file -> ls -> finish
    rt_ok = FakeRuntime([
        json.dumps({"steps": [{"title": "Write greet.py", "description": "Create file"}]}),
        json.dumps({"tool": "write_file", "arguments": {"path": "greet.py", "content": "def hi(): return 'ok'\n"}}),
        json.dumps({"tool": "run_command", "arguments": {"command": "ls"}}),
        json.dumps({"tool": "finish", "arguments": {"summary": "Created greet.py successfully."}}),
    ])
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

    cool_guard = HardwareGuard(
        config=HardwareConfig(),
        configured_mode="eco",
        cpu_monitor=_CoolCPU(),  # type: ignore[arg-type]
        memory_monitor=_CoolMem(),  # type: ignore[arg-type]
        thermal_monitor=_CoolThermal(),  # type: ignore[arg-type]
        sleep_fn=lambda _: None,
    )

    controller = AgentController(
        config=cfg,
        runtime=rt_ok,  # type: ignore[arg-type]
        state_store=StateStore(tmp_path / "logs" / "state.json"),
        audit_logger=AuditLogger(tmp_path / "logs"),
        hardware_guard=cool_guard,
        sleep_fn=lambda _: None,
    )
    report = controller.run(instr, workspace=ws)
    assert report.status == "completed"
    assert report.modified_files == ["greet.py"]
    assert (ws / "greet.py").exists()
    assert "Created greet.py" in report.summary

    # 2) Repeated invalid outputs stop after max_retries=2
    rt_bad = FakeRuntime([
        json.dumps({"steps": [{"title": "Step 1", "description": "Do work"}]}),
        "not json 1",
        "not json 2",
    ])
    controller_bad = AgentController(
        config=cfg,
        runtime=rt_bad,  # type: ignore[arg-type]
        state_store=StateStore(tmp_path / "logs" / "state_bad.json"),
        audit_logger=AuditLogger(tmp_path / "logs"),
        hardware_guard=cool_guard,
        sleep_fn=lambda _: None,
    )
    report_bad = controller_bad.run(instr, workspace=ws)
    assert report_bad.status == "failed"
    assert "consecutive errors" in report_bad.summary


def test_read_file_line_range_and_edit_file(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "sample.go").write_text(
        "package main\n\nfunc Hello() string {\n\treturn \"old\"\n}\n",
        encoding="utf-8",
    )
    validator = ActionValidator(allowed_files=["sample.go"])
    executor = CommandExecutor(workspace=ws, validator=validator)

    # Line-range read
    r_slice = executor.execute(validator.validate(json.dumps({
        "tool": "read_file",
        "arguments": {"path": "sample.go", "start_line": 3, "end_line": 5},
    })))
    assert r_slice.success is True
    assert "[sample.go lines 3-5 of 5]" in r_slice.output
    assert "3: func Hello() string {" in r_slice.output

    # Invalid line range rejected by validator
    with pytest.raises(ValidationError, match="end_line"):
        validator.validate(json.dumps({
            "tool": "read_file",
            "arguments": {"path": "sample.go", "start_line": 5, "end_line": 2},
        }))

    # Targeted edit_file succeeds
    e_ok = executor.execute(validator.validate(json.dumps({
        "tool": "edit_file",
        "arguments": {"path": "sample.go", "old_text": 'return "old"', "new_text": 'return "new"'},
    })))
    assert e_ok.success is True
    assert e_ok.modified_file == "sample.go"
    assert 'return "new"' in (ws / "sample.go").read_text(encoding="utf-8")

    # Missing old_text returns error
    e_miss = executor.execute(validator.validate(json.dumps({
        "tool": "edit_file",
        "arguments": {"path": "sample.go", "old_text": "does not exist", "new_text": "x"},
    })))
    assert e_miss.success is False
    assert "not found" in (e_miss.error or "")

    # Out-of-scope edit rejected
    with pytest.raises(ValidationError, match="outside instruction allowed_files"):
        validator.validate(json.dumps({
            "tool": "edit_file",
            "arguments": {"path": "other.go", "old_text": "a", "new_text": "b"},
        }))

    # Missing file on edit_file suggests write_file
    validator_all = ActionValidator()
    exec_all = CommandExecutor(workspace=ws, validator=validator_all)
    e_new = exec_all.execute(validator_all.validate(json.dumps({
        "tool": "edit_file",
        "arguments": {"path": "missing.go", "old_text": "a", "new_text": "b"},
    })))
    assert e_new.success is False
    assert "write_file" in (e_new.error or "")

    # Validator extracts first valid tool JSON even with banner noise and trailing JSON
    noisy = (
        'Loading model... {not json}\n'
        '{"tool": "read_file", "arguments": {"path": "sample.go"}}\n'
        '{"tool": "finish", "arguments": {"summary": "extra"}}\n'
    )
    parsed_noisy = validator_all.validate(noisy)
    assert parsed_noisy.tool == "read_file"
    assert parsed_noisy.arguments["path"] == "sample.go"


def test_controller_go_prompt_loop_detection_and_step_progression(tmp_path: Path) -> None:
    ws = tmp_path / "goproj"
    ws.mkdir()
    (ws / "go.mod").write_text("module example.com/app\n\ngo 1.24\n", encoding="utf-8")
    (ws / "main.go").write_text("package main\n", encoding="utf-8")
    instr = tmp_path / "task.md"
    instr.write_text("# Objective\nRefactor main.go\n", encoding="utf-8")

    cfg = TurtleConfig(
        logging={"log_dir": str(tmp_path / "logs")},
        paths={"state_file": str(tmp_path / "logs" / "state.json")},
        execution={"max_retries": 2, "max_iterations": 10},
        safety={"allowed_commands": ["ls", "go test", "pytest"]},
    )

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

    cool_guard = HardwareGuard(
        config=HardwareConfig(),
        configured_mode="eco",
        cpu_monitor=_CoolCPU(),  # type: ignore[arg-type]
        memory_monitor=_CoolMem(),  # type: ignore[arg-type]
        thermal_monitor=_CoolThermal(),  # type: ignore[arg-type]
        sleep_fn=lambda _: None,
    )

    # Model loops calling read_file(main.go) repeatedly on an implementation step
    read_main = json.dumps({"tool": "read_file", "arguments": {"path": "main.go"}})
    rt_loop = FakeRuntime([
        json.dumps({"steps": [
            {"title": "Implement handler refactor", "description": "Edit main.go"},
            {"title": "Run verification tests", "description": "Run go test"},
        ]}),
        read_main,
        read_main,
        read_main,
        read_main,
    ])
    controller = AgentController(
        config=cfg,
        runtime=rt_loop,  # type: ignore[arg-type]
        state_store=StateStore(tmp_path / "logs" / "state_loop.json"),
        audit_logger=AuditLogger(tmp_path / "logs"),
        hardware_guard=cool_guard,
        sleep_fn=lambda _: None,
    )
    report = controller.run(instr, workspace=ws)

    # Stopped early by loop detection + max_retries instead of burning all 10 iterations
    assert report.status == "failed"
    assert report.iterations == 4
    assert "Loop detected" in report.summary

    # Step 1 prompt used go test ./... (not hardcoded pytest) and stayed on step 1/2
    first_step_prompt = rt_loop.calls[1]
    assert '"command": "go test ./..."' in first_step_prompt
    assert "Allowed commands: ls, go test, pytest" in first_step_prompt
    assert "Current step (1/2): Implement handler refactor" in rt_loop.calls[2]
    # After 2nd identical read_file, warning was injected into 3rd prompt
    assert "twice in a row" in rt_loop.calls[3]
