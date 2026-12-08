"""Unit tests for Mandor-Tukang ForemanPipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from turtleai.agent.foreman import ForemanPipeline, _extract_raw_code, _load_repo_guidelines
from turtleai.agent.planner import _extract_json_block
from turtleai.config import AssistConfig, HardwareConfig, TurtleConfig
from turtleai.hardware.thermal_monitor import HardwareGuard
from turtleai.logging_setup import AuditLogger
from turtleai.runtime.gemini_assist import GeminiAssistClient
from turtleai.runtime.llama_runtime import InferenceResult, OfflineReadinessReport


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


class _LocalCodegenRuntime:
    def __init__(self, outputs: list[str]) -> None:
        self.outputs = list(outputs)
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
        return InferenceResult(
            prompt=prompt,
            text=self.outputs.pop(0),
            model_name="qwen2.5-coder-3b",
            threads_used=4,
            duration_seconds=0.01,
            exit_code=0,
        )


def test_extract_raw_code_strips_banner_and_fences() -> None:
    raw = "Loading model...\n```python\ndef add(a, b):\n    return a + b\n```\n"
    assert _extract_raw_code(raw) == "def add(a, b):\n    return a + b\n"


def test_extract_json_block_handles_inner_code_fences_in_spec() -> None:
    payload = {
        "stage_name": "Stage 2",
        "verify_command": "go test ./...",
        "files": [{"path": "a.go", "spec": "Example:\n```go\npackage auth\n```"}],
    }
    raw_json = json.dumps(payload, indent=2)
    assert _extract_json_block(raw_json) == payload
    fenced = f"```json\n{raw_json}\n```"
    assert _extract_json_block(fenced) == payload


def test_foreman_mandor_tukang_generates_verifies_and_fixes(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    log_dir = tmp_path / "logs"
    ai_dir = tmp_path / "AI"
    ai_dir.mkdir()
    instr = ai_dir / "001-calc.md"
    instr.write_text("# Objective\nBuild calc.py and test_calc.py.\n", encoding="utf-8")

    # Mandor gives blueprint on call 1, then fixes the bug on call 2 after pytest fails
    mandor_replies = [
        json.dumps({
            "stage_name": "Stage 1: calc",
            "verify_command": "pytest -q",
            "files": [
                {"path": "calc.py", "action": "create", "spec": "Define add(a, b) returning a + b."},
                {"path": "test_calc.py", "action": "create", "spec": "Test add(2, 3) == 5."},
            ],
        }),
        json.dumps({
            "fixes": [
                {"path": "calc.py", "old_text": "return a - b - 1", "new_text": "return a + b"},
            ]
        }),
    ]

    def fake_agy(argv: list[str], timeout_seconds: int, cwd: Any = None) -> tuple[int, str, str]:
        return 0, mandor_replies.pop(0), ""

    # Tukang (local 3B) writes buggy calc.py and valid test_calc.py
    local_rt = _LocalCodegenRuntime([
        "```python\ndef add(a, b):\n    return a - b - 1\n```\n",
        "```python\nfrom calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n```\n",
    ])

    assist_cfg = AssistConfig(enabled=True, provider="antigravity")
    cfg = TurtleConfig(
        mode="rabbit",
        logging={"log_dir": str(log_dir)},
        paths={"state_file": str(log_dir / "state.json")},
        safety={"allowed_commands": ["pytest", "git diff"]},
        assist=assist_cfg,
    )
    audit = AuditLogger(log_dir)
    assist_client = GeminiAssistClient(assist_cfg, audit_logger=audit, subprocess_runner=fake_agy)
    guard = HardwareGuard(
        config=HardwareConfig(),
        configured_mode="rabbit",
        cpu_monitor=_CoolCPU(),  # type: ignore[arg-type]
        memory_monitor=_CoolMem(),  # type: ignore[arg-type]
        thermal_monitor=_CoolThermal(),  # type: ignore[arg-type]
        sleep_fn=lambda _: None,
    )
    pipeline = ForemanPipeline(
        config=cfg,
        runtime=local_rt,  # type: ignore[arg-type]
        audit_logger=audit,
        hardware_guard=guard,
        assist_client=assist_client,
        sleep_fn=lambda _: None,
    )

    report = pipeline.run(instr, workspace=ws, review=False)
    assert report.status == "completed"
    assert set(report.modified_files) == {"calc.py", "test_calc.py"}
    assert "return a + b" in (ws / "calc.py").read_text(encoding="utf-8")
    assert len(local_rt.calls) == 2
    assert list((ai_dir / "turtleAi").glob("blueprint_*.json"))


def test_load_repo_guidelines_reads_agents_md_and_prioritizes_sections(tmp_path: Path) -> None:
    agents = tmp_path / "AGENTS.md"
    agents.write_text(
        "# AGENTS.md\n\n"
        "## Overview\n" + ("filler text " * 200) + "\n\n"
        "## Domain packages\nUse flat packages and apperr.Invalid.\n\n"
        "## Verification checklist\nRun gofmt and make test-db.\n",
        encoding="utf-8",
    )
    out = _load_repo_guidelines(tmp_path, max_chars=500)
    assert "Domain packages" in out
    assert "apperr.Invalid" in out
    assert "Verification checklist" in out


def test_foreman_multi_step_runs_sequentially_and_injects_agents_md(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "AGENTS.md").write_text("## Domain packages\nAlways keep helpers pure.\n", encoding="utf-8")
    log_dir = tmp_path / "logs"
    ai_dir = tmp_path / "AI"
    ai_dir.mkdir()
    instr = ai_dir / "001-math.md"
    instr.write_text("# Objective\nBuild add and mul modules.\n", encoding="utf-8")

    mandor_prompts: list[str] = []
    mandor_replies = [
        json.dumps({
            "stage_name": "Step 1: add",
            "verify_command": "pytest -q",
            "files": [
                {"path": "add.py", "action": "create", "spec": "Define add(a, b)."},
                {"path": "test_add.py", "action": "create", "spec": "Test add(1, 2) == 3."},
            ],
        }),
        json.dumps({
            "stage_name": "Step 2: mul",
            "verify_command": "pytest -q",
            "files": [
                {"path": "mul.py", "action": "create", "spec": "Define mul(a, b)."},
                {"path": "test_mul.py", "action": "create", "spec": "Test mul(2, 3) == 6."},
            ],
        }),
    ]

    def fake_agy(argv: list[str], timeout_seconds: int, cwd: Any = None) -> tuple[int, str, str]:
        mandor_prompts.append(argv[2])
        return 0, mandor_replies.pop(0), ""

    local_rt = _LocalCodegenRuntime([
        "```python\ndef add(a, b):\n    return a + b\n```\n",
        "```python\nfrom add import add\n\ndef test_add():\n    assert add(1, 2) == 3\n```\n",
        "```python\ndef mul(a, b):\n    return a * b\n```\n",
        "```python\nfrom mul import mul\n\ndef test_mul():\n    assert mul(2, 3) == 6\n```\n",
    ])

    assist_cfg = AssistConfig(enabled=True, provider="antigravity")
    cfg = TurtleConfig(
        mode="rabbit",
        logging={"log_dir": str(log_dir)},
        paths={"state_file": str(log_dir / "state.json")},
        safety={"allowed_commands": ["pytest", "git diff"]},
        assist=assist_cfg,
    )
    audit = AuditLogger(log_dir)
    assist_client = GeminiAssistClient(assist_cfg, audit_logger=audit, subprocess_runner=fake_agy)
    guard = HardwareGuard(
        config=HardwareConfig(),
        configured_mode="rabbit",
        cpu_monitor=_CoolCPU(),  # type: ignore[arg-type]
        memory_monitor=_CoolMem(),  # type: ignore[arg-type]
        thermal_monitor=_CoolThermal(),  # type: ignore[arg-type]
        sleep_fn=lambda _: None,
    )
    pipeline = ForemanPipeline(
        config=cfg,
        runtime=local_rt,  # type: ignore[arg-type]
        audit_logger=audit,
        hardware_guard=guard,
        assist_client=assist_client,
        sleep_fn=lambda _: None,
    )

    report = pipeline.run(instr, workspace=ws, review=False, steps=2)
    assert report.status == "completed"
    assert set(report.modified_files) == {"add.py", "test_add.py", "mul.py", "test_mul.py"}
    assert "2 step(s)" in report.summary
    assert len(mandor_prompts) == 2
    assert "Always keep helpers pure." in mandor_prompts[0]
    assert len(list((ai_dir / "turtleAi").glob("blueprint_*_s*.json"))) == 2
