"""Unit tests for opt-in Gemini Assist (disabled by default, mock HTTP transport)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from turtleai.agent.context_extractor import extract_targeted_context
from turtleai.agent.controller import AgentController
from turtleai.agent.executor import CommandExecutor
from turtleai.agent.validator import ActionValidator
from turtleai.config import AssistConfig, HardwareConfig, TurtleConfig
from turtleai.hardware.thermal_monitor import HardwareGuard
from turtleai.logging_setup import AUDIT_LOG_FILENAME, AuditLogger
from turtleai.runtime.gemini_assist import GeminiAssistClient, GeminiAssistError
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


class _LocalRuntimeRecoversWithHint:
    """Local runtime that fails once, then succeeds when an advisor hint is injected."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def verify_offline_readiness(self) -> OfflineReadinessReport:
        return OfflineReadinessReport(
            ready=True,
            binary_path="/fake/llama-cli",
            binary_ok=True,
            model_path="/fake/model.gguf",
            model_ok=True,
        )

    def generate(self, prompt: str, **kwargs: Any) -> InferenceResult:
        self.calls.append(prompt)
        if len(self.calls) == 1:
            text = "not valid json from 3B model"
        elif len(self.calls) == 2:
            assert "Advisor hint" in prompt
            text = json.dumps({"tool": "write_file", "arguments": {"path": "helper.txt", "content": "ok"}})
        else:
            text = json.dumps({"tool": "finish", "arguments": {"summary": "Executed locally after hint."}})
        return InferenceResult(
            prompt=prompt,
            text=text,
            model_name="fake-local-3b",
            threads_used=1,
            duration_seconds=0.01,
            exit_code=0,
        )


def test_gemini_assist_disabled_by_default() -> None:
    client = GeminiAssistClient(AssistConfig())
    assert client.is_active is False
    with pytest.raises(GeminiAssistError, match="disabled"):
        client.ask("help")


def test_gemini_assist_requires_api_key_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    client = GeminiAssistClient(AssistConfig(enabled=True, provider="gemini"))
    with pytest.raises(GeminiAssistError, match="not configured"):
        client.ask("help")


def test_controller_uses_gemini_only_for_plan_and_hint_while_local_executes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-local")
    log_dir = tmp_path / "logs"
    ws = tmp_path / "ws"
    ws.mkdir()
    instr = tmp_path / "task.md"
    instr.write_text("# Objective\nCreate helper.txt\n", encoding="utf-8")

    gemini_replies = [
        json.dumps({"steps": [{"title": "Create helper.txt", "description": "Write file"}]}),
        "- Return a single valid JSON object with tool=write_file and path=helper.txt",
    ]

    sent_prompts: list[str] = []

    def fake_transport(url: str, body: dict[str, Any], timeout: int) -> dict[str, Any]:
        assert "gemini-2.5-flash:generateContent" in url
        sent_prompts.append(body["contents"][0]["parts"][0]["text"])
        text = gemini_replies.pop(0)
        return {"candidates": [{"content": {"parts": [{"text": text}]}}]}

    assist_cfg = AssistConfig(
        enabled=True,
        provider="gemini",
        use_for_planning=True,
        escalate_after_failures=1,
    )
    cfg = TurtleConfig(
        mode="rabbit",
        logging={"log_dir": str(log_dir)},
        paths={"state_file": str(log_dir / "state.json")},
        execution={"max_retries": 3, "max_iterations": 6},
        assist=assist_cfg,
    )
    audit = AuditLogger(log_dir)
    assist_client = GeminiAssistClient(assist_cfg, audit_logger=audit, transport=fake_transport)
    local_rt = _LocalRuntimeRecoversWithHint()
    guard = HardwareGuard(
        config=HardwareConfig(),
        configured_mode="rabbit",
        cpu_monitor=_CoolCPU(),  # type: ignore[arg-type]
        memory_monitor=_CoolMem(),  # type: ignore[arg-type]
        thermal_monitor=_CoolThermal(),  # type: ignore[arg-type]
        sleep_fn=lambda _: None,
    )

    controller = AgentController(
        config=cfg,
        runtime=local_rt,  # type: ignore[arg-type]
        state_store=StateStore(log_dir / "state.json"),
        audit_logger=audit,
        hardware_guard=guard,
        assist_client=assist_client,
        sleep_fn=lambda _: None,
    )
    report = controller.run(instr, workspace=ws)
    assert report.status == "completed"
    assert (ws / "helper.txt").read_text(encoding="utf-8") == "ok"
    # Local model ALWAYS executed every iteration (even in RABBIT mode)
    assert len(local_rt.calls) == 3
    assert "gemini_assist_call" in (log_dir / AUDIT_LOG_FILENAME).read_text(encoding="utf-8")
    # Hint prompt includes workspace files, allowed commands, and recent history
    assert len(sent_prompts) == 2
    assert "Workspace files:" in sent_prompts[1]
    assert "Allowed commands:" in sent_prompts[1]
    assert "Recent history:" in sent_prompts[1]


def test_search_code_and_targeted_context_extractor(tmp_path: Path) -> None:
    ws = tmp_path / "repo"
    ws.mkdir()
    # Create a large Go file (500 lines) with a specific symbol near line 250
    filler = [f"// padding line {i}" for i in range(1, 245)]
    target_fn = [
        "func (h *Handler) LoginPage(w http.ResponseWriter, r *http.Request) {",
        '    msg := "old login title"',
        "    _ = msg",
        "}",
    ]
    tail = [f"// trailing line {i}" for i in range(250, 500)]
    (ws / "handlers.go").write_text("\n".join(filler + target_fn + tail) + "\n", encoding="utf-8")

    validator = ActionValidator()
    executor = CommandExecutor(workspace=ws, validator=validator)
    res = executor.execute(validator.validate(json.dumps({
        "tool": "search_code",
        "arguments": {"query": "LoginPage", "path": "."},
    })))
    assert res.success is True
    assert "handlers.go:245:" in res.output

    # Context extractor pulls only compact snippet around LoginPage, never full 500-line file
    snippet = extract_targeted_context(
        workspace=ws,
        objective="Update `LoginPage` title in handlers.go",
        step_text="Edit LoginPage",
        allowed_files=["handlers.go"],
        max_chars=1200,
    )
    assert "LoginPage" in snippet
    assert 'msg := "old login title"' in snippet
    assert len(snippet) <= 1200
    assert "// padding line 1\n" not in snippet


def test_targeted_patch_mode_sends_only_extracted_snippet_and_applies_edit_locally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-local")
    log_dir = tmp_path / "logs"
    ws = tmp_path / "ws"
    ws.mkdir()
    filler = [f"// filler {i}" for i in range(1, 200)]
    code = [
        "package auth",
        "func ValidatePassword(p string) bool {",
        "    return len(p) >= 6",
        "}",
    ]
    (ws / "auth.go").write_text("\n".join(filler + code) + "\n", encoding="utf-8")
    instr = tmp_path / "task.md"
    instr.write_text(
        "# Objective\nChange `ValidatePassword` minimum length to 8.\n\n# Allowed Files\n- auth.go\n",
        encoding="utf-8",
    )

    sent_prompts: list[str] = []
    gemini_replies = [
        json.dumps({"steps": [{"title": "Update ValidatePassword", "description": "Set min length to 8"}]}),
        json.dumps({
            "tool": "edit_file",
            "arguments": {
                "path": "auth.go",
                "old_text": "return len(p) >= 6",
                "new_text": "return len(p) >= 8",
            },
            "reasoning": "Update password minimum length",
        }),
    ]

    def fake_transport(url: str, body: dict[str, Any], timeout: int) -> dict[str, Any]:
        sent_prompts.append(body["contents"][0]["parts"][0]["text"])
        return {"candidates": [{"content": {"parts": [{"text": gemini_replies.pop(0)}]}}]}

    class _LocalFailThenFinish:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def verify_offline_readiness(self) -> OfflineReadinessReport:
            return OfflineReadinessReport(
                ready=True,
                binary_path="/fake/llama-cli",
                binary_ok=True,
                model_path="/fake/model.gguf",
                model_ok=True,
            )

        def generate(self, prompt: str, **kwargs: Any) -> InferenceResult:
            self.calls.append(prompt)
            text = (
                "invalid json"
                if len(self.calls) == 1
                else json.dumps({"tool": "finish", "arguments": {"summary": "Updated auth.go"}})
            )
            return InferenceResult(
                prompt=prompt,
                text=text,
                model_name="fake-local-3b",
                threads_used=1,
                duration_seconds=0.01,
                exit_code=0,
            )

    assist_cfg = AssistConfig(
        enabled=True,
        provider="gemini",
        use_for_planning=True,
        use_for_targeted_patch=True,
        max_context_chars=1200,
        escalate_after_failures=1,
    )
    cfg = TurtleConfig(
        mode="rabbit",
        logging={"log_dir": str(log_dir)},
        paths={"state_file": str(log_dir / "state.json")},
        execution={"max_retries": 3, "max_iterations": 6},
        assist=assist_cfg,
    )
    audit = AuditLogger(log_dir)
    assist_client = GeminiAssistClient(assist_cfg, audit_logger=audit, transport=fake_transport)
    local_rt = _LocalFailThenFinish()
    guard = HardwareGuard(
        config=HardwareConfig(),
        configured_mode="rabbit",
        cpu_monitor=_CoolCPU(),  # type: ignore[arg-type]
        memory_monitor=_CoolMem(),  # type: ignore[arg-type]
        thermal_monitor=_CoolThermal(),  # type: ignore[arg-type]
        sleep_fn=lambda _: None,
    )

    controller = AgentController(
        config=cfg,
        runtime=local_rt,  # type: ignore[arg-type]
        state_store=StateStore(log_dir / "state.json"),
        audit_logger=audit,
        hardware_guard=guard,
        assist_client=assist_client,
        sleep_fn=lambda _: None,
    )
    report = controller.run(instr, workspace=ws)
    assert report.status == "completed"
    assert "return len(p) >= 8" in (ws / "auth.go").read_text(encoding="utf-8")
    # Patch prompt received extracted snippet around ValidatePassword, NOT full filler lines
    patch_prompt = sent_prompts[1]
    assert "ValidatePassword" in patch_prompt
    assert "// filler 1\n" not in patch_prompt
    # Local model only ran on iter 1 (failed) and iter 3 (finish); iter 2 used targeted cloud diff
    assert len(local_rt.calls) == 2


def test_antigravity_cli_assist_provider_no_api_key_needed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    log_dir = tmp_path / "logs"
    audit = AuditLogger(log_dir)

    seen_argv: list[list[str]] = []

    def fake_runner(argv: list[str], timeout_seconds: int) -> tuple[int, str, str]:
        seen_argv.append(argv)
        return 0, '{"tool":"write_file","arguments":{"path":"new.go","content":"package auth\\n"}}', ""

    cfg = AssistConfig(
        enabled=True,
        provider="antigravity",
        agy_binary="agy",
        agy_effort="low",
        timeout_seconds=90,
    )
    client = GeminiAssistClient(cfg, audit_logger=audit, subprocess_runner=fake_runner)
    assert client.is_active is True
    assert "Antigravity CLI" in client.provider_label

    reply = client.ask("Create new.go", reason="targeted_patch_iter_3")
    assert '"tool":"write_file"' in reply
    assert len(seen_argv) == 1
    assert "--print" in seen_argv[0]
    assert "--output-format" in seen_argv[0]
    assert "text" in seen_argv[0]
    assert "--disable-slash-commands" in seen_argv[0]
    assert "--effort" in seen_argv[0]
    assert "low" in seen_argv[0]
    assert "90s" in seen_argv[0]
    assert "antigravity_assist_call" in (log_dir / AUDIT_LOG_FILENAME).read_text(encoding="utf-8")

    # Senior read-only repo inspection passes --mode plan, --add-dir, and cwd=workspace
    seen_cwds: list[Any] = []
    ws = tmp_path / "repo"
    ws.mkdir()

    def fake_runner_with_cwd(argv: list[str], timeout_seconds: int, cwd: Any = None) -> tuple[int, str, str]:
        seen_argv.append(argv)
        seen_cwds.append(cwd)
        return 0, '{"subtasks": []}', ""

    client_senior = GeminiAssistClient(cfg, audit_logger=audit, subprocess_runner=fake_runner_with_cwd)
    client_senior.ask("Inspect repo", reason="decompose", workspace=ws, read_only_plan=True)
    senior_argv = seen_argv[-1]
    assert "--mode" not in senior_argv
    assert "--add-dir" in senior_argv
    assert str(ws.resolve()) in senior_argv
    assert seen_cwds[-1] == ws.resolve()
