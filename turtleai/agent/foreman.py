"""Mandor-Tukang pipeline: Cloud/Antigravity foreman specs + Local 3B direct codegen + auto test."""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from turtleai.agent.controller import RunReport
from turtleai.agent.decomposer import _build_repo_snapshot
from turtleai.agent.executor import CommandExecutor
from turtleai.agent.planner import _extract_json_block, parse_instruction_file
from turtleai.agent.validator import ActionValidator, ToolCall, ValidationError
from turtleai.config import TurtleConfig
from turtleai.hardware.thermal_monitor import HardwareGuard
from turtleai.logging_setup import AuditLogger
from turtleai.runtime.gemini_assist import GeminiAssistClient, GeminiAssistError
from turtleai.runtime.llama_runtime import InferenceError, LlamaRuntime
from turtleai.runtime.model_manager import OfflineVerificationError

_CODE_FENCE_RE = re.compile(r"```[a-zA-Z0-9_+-]*\s*\n([\s\S]*?)```")


class FileBlueprint(BaseModel):
    """Single file specification produced by the Foreman (Mandor)."""

    path: str
    action: str = "create"
    spec: str


class BuildBlueprint(BaseModel):
    """Ordered blueprint of files and verification command for one deliverable."""

    stage_name: str
    verify_command: str
    files: list[FileBlueprint] = Field(default_factory=list)


def _extract_raw_code(text: str) -> str:
    """Strip llama-cli banner noise and markdown code fences from local codegen output."""
    cleaned = text.strip()
    fence = _CODE_FENCE_RE.search(cleaned)
    if fence:
        return fence.group(1).strip() + "\n"

    # Drop leading llama.cpp banner lines if present
    lines = cleaned.splitlines()
    code_start = 0
    for idx, line in enumerate(lines):
        s = line.strip()
        if s.startswith(("package ", "import ", "from ", "def ", "class ", "#!", "//", "/*")):
            code_start = idx
            break
    return "\n".join(lines[code_start:]).strip() + "\n"


def _extract_code_signatures(path: str, code: str, max_chars: int = 1400) -> str:
    """Extract package, types, constants, vars, and function signatures for sibling codegen."""
    lines = code.splitlines()
    if len(code) <= max_chars:
        return f"// {path}\n{code}"

    sig_lines: list[str] = []
    for line in lines:
        s = line.strip()
        if s.startswith(("package ", "func ", "type ", "var ", "const ", "def ", "class ")):
            sig_lines.append(line)
    if sig_lines:
        return f"// {path} (signatures)\n" + "\n".join(sig_lines)[:max_chars]
    return f"// {path}\n{code[:max_chars]}"


def _load_repo_guidelines(workspace: Path, max_chars: int = 4500) -> str:
    """Load repo conventions from AGENTS.md (or CLAUDE.md) if present in workspace."""
    candidate: Path | None = None
    for name in ("AGENTS.md", "CLAUDE.md"):
        p = workspace / name
        if p.is_file():
            candidate = p
            break
    if candidate is None:
        return ""

    text = candidate.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return ""
    if len(text) <= max_chars:
        return f"({candidate.name})\n{text}"

    # Extract high-signal sections (domain packages, conventions, change guidance, verification)
    priority_keywords = (
        "domain",
        "convention",
        "architecture",
        "layout",
        "change",
        "verification",
        "test",
        "command",
    )
    sections = re.split(r"(?m)(?=^##\s+)", text)
    selected: list[str] = []
    used = 0
    for sec in sections:
        first_line = sec.splitlines()[0].lower() if sec.splitlines() else ""
        if any(kw in first_line for kw in priority_keywords):
            if used + len(sec) <= max_chars:
                selected.append(sec.strip())
                used += len(sec)
            elif used < max_chars - 200:
                selected.append(sec[: max_chars - used].strip() + "\n... [truncated]")
                used = max_chars
                break
    if selected:
        return f"({candidate.name}, key sections)\n" + "\n\n".join(selected)
    return f"({candidate.name})\n{text[:max_chars]}\n... [truncated]"


def _build_balanced_file_snippets(
    workspace: Path,
    rel_files: list[str],
    total_budget: int = 6000,
) -> str:
    """Include every modified file evenly within total_budget so no file is truncated away."""
    existing = [
        (mf, (workspace / mf).resolve())
        for mf in rel_files
        if (workspace / mf).resolve().is_file()
    ]
    if not existing:
        return ""
    per_file = max(600, total_budget // len(existing))
    blocks: list[str] = []
    for mf, path in existing:
        text = path.read_text(encoding="utf-8", errors="replace")
        if len(text) > per_file:
            text = text[:per_file] + "\n... [truncated]"
        blocks.append(f"=== {mf} ===\n{text}")
    return "\n\n".join(blocks)


class ForemanPipeline:
    """Orchestrates Mandor (Antigravity/Gemini) -> Tukang (local 3B) -> deterministic test gate."""

    def __init__(
        self,
        config: TurtleConfig,
        runtime: LlamaRuntime | None = None,
        audit_logger: AuditLogger | None = None,
        hardware_guard: HardwareGuard | None = None,
        assist_client: GeminiAssistClient | None = None,
        logger: logging.Logger | None = None,
        progress_callback: Callable[[str], None] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self.audit_logger = audit_logger or AuditLogger(config.logging.log_dir)
        self.runtime = runtime or LlamaRuntime(
            config=config.model,
            max_output_bytes=config.execution.max_output_bytes,
            default_timeout_seconds=config.execution.command_timeout_seconds,
            audit_logger=self.audit_logger,
        )
        self.hardware_guard = hardware_guard or HardwareGuard(
            config=config.hardware,
            configured_mode=config.mode,
            sleep_fn=sleep_fn,
        )
        self.logger = logger or logging.getLogger("turtleai")
        self.progress_callback = progress_callback
        self.sleep_fn = sleep_fn
        self.assist_client = assist_client or GeminiAssistClient(
            config=config.assist,
            audit_logger=self.audit_logger,
            emit_fn=self.progress_callback,
        )
        if self.assist_client.emit_fn is None and self.progress_callback is not None:
            self.assist_client.emit_fn = self.progress_callback

    def _emit(self, message: str, level: str = "info") -> None:
        log_fn = getattr(self.logger, level, self.logger.info)
        log_fn(message)
        if self.progress_callback is not None:
            self.progress_callback(message)

    def _ask_mandor_blueprint(
        self,
        raw_instruction: str,
        workspace: Path,
        allowed_commands: list[str],
    ) -> BuildBlueprint:
        snapshot = _build_repo_snapshot(workspace)
        guidelines = _load_repo_guidelines(workspace)
        guidelines_block = (
            f"\nRepository Conventions (MUST follow):\n{guidelines}\n"
            if guidelines
            else ""
        )
        prompt = (
            "You are the Mandor (Senior Architect) assigning a concrete coding deliverable "
            "to a Junior local 3B coder (qwen2.5-coder-3b).\n"
            "Do NOT edit any files yourself — ONLY output one valid JSON blueprint.\n"
            "Rules:\n"
            "- If the instruction has a progress/status table (✅ / selesai / done vs belum / pending), "
            "SKIP all completed stages and pick ONLY the FIRST pending stage.\n"
            "- Inspect Current Repo Snapshot carefully: if files for an earlier sub-part of that stage "
            "ALREADY exist (e.g., password.go and password_test.go already exist in internal/app/auth/), "
            "do NOT recreate them — design the NEXT missing layer/sub-part of that stage instead.\n"
            "- Follow any repository conventions (package layout, import grouping, error helpers, TDD order) "
            "described in Repository Conventions.\n"
            "- Produce a focused deliverable of 1 to 4 small/medium files (each <= 150 lines) that can be "
            "compiled and tested together cleanly (for example, the core entity/policy file + its unit test).\n"
            "- Order implementation files BEFORE their *_test.* files.\n"
            "- In each file's 'spec', write EXACT package name, imports, struct fields, method signatures, "
            "and step-by-step logic so the local 3B coder does not guess.\n"
            f"- 'verify_command' MUST use one of these allowed command prefixes: {', '.join(allowed_commands)}\n"
            "- Return ONLY valid JSON:\n"
            '  {"stage_name": "...", "verify_command": "go test ./...", '
            '"files": [{"path": "relative/path.go", "action": "create", "spec": "..."}]}\n'
            f"\nInstruction:\n{raw_instruction[:12000]}\n"
            + guidelines_block
            + f"\nCurrent Repo Snapshot:\n{snapshot}\n"
        )
        self._emit(f"[mandor] Asking {self.assist_client.provider_label} for file-by-file blueprint...")
        raw = self.assist_client.ask(
            prompt,
            reason="mandor_blueprint",
            workspace=workspace,
            read_only_plan=True,
        )
        parsed = _extract_json_block(raw)
        if not isinstance(parsed, dict) or not parsed.get("files"):
            raise ValueError(f"Mandor did not return a valid blueprint JSON: {raw[:200]}")
        return BuildBlueprint.model_validate(parsed)

    def _generate_file_locally(
        self,
        file_bp: FileBlueprint,
        stage_name: str,
        prior_context: str,
        existing_content: str,
        max_cores: int,
        duty_cycle: float,
    ) -> str:
        existing_block = (
            f"\nCurrent file content (update cleanly):\n{existing_content[:1200]}\n"
            if existing_content
            else ""
        )
        prior_block = (
            f"\nAlready generated sibling files in this deliverable (match exact signatures):\n{prior_context[:1800]}\n"
            if prior_context
            else ""
        )
        prompt = (
            "You are a focused coding assistant. Write ONLY the complete, valid source code "
            f"for `{file_bp.path}`.\n"
            "Do NOT wrap in JSON. Do NOT include explanations. Output ONLY the code (fenced or raw).\n"
            f"Deliverable: {stage_name}\n"
            f"Target file: {file_bp.path}\n"
            f"Detailed Specification:\n{file_bp.spec}\n"
            + existing_block
            + prior_block
            + "\nCode:\n"
        )
        inf = self.runtime.generate(
            prompt=prompt,
            max_tokens=1024,
            max_cores=max_cores,
            cpu_duty_cycle=duty_cycle,
        )
        return _extract_raw_code(inf.text)

    def _ask_mandor_fix(
        self,
        blueprint: BuildBlueprint,
        test_output: str,
        file_snippets: str,
        workspace: Path,
        attempt: int,
    ) -> list[dict[str, str]]:
        prompt = (
            "You are the Mandor (Senior Engineer) fixing a build/test failure in code written by a Junior 3B coder.\n"
            "Do NOT edit files directly — return ONLY valid JSON with targeted fixes.\n"
            "Each item in 'fixes' must be EITHER:\n"
            '  {"path": "file.go", "old_text": "exact snippet", "new_text": "fixed snippet"}\n'
            "OR (only if full rewrite is simpler for a small file):\n"
            '  {"path": "file.go", "content": "full corrected file content"}\n'
            'Return ONLY valid JSON: {"fixes": [...]}\n'
            f"\nStage: {blueprint.stage_name}\n"
            f"Failed command: {blueprint.verify_command}\n"
            f"Error output:\n{test_output[-1200:]}\n"
            f"\nRelevant files (all modified files shown):\n{file_snippets}\n"
        )
        self._emit(
            f"[mandor] Test failed; asking {self.assist_client.provider_label} for targeted fix (attempt {attempt})..."
        )
        raw = self.assist_client.ask(
            prompt,
            reason=f"mandor_fix_{attempt}",
            workspace=workspace,
            read_only_plan=True,
        )
        parsed = _extract_json_block(raw)
        if not isinstance(parsed, dict) or not isinstance(parsed.get("fixes"), list):
            raise ValueError(f"Mandor did not return valid fixes JSON: {raw[:200]}")
        return [f for f in parsed["fixes"] if isinstance(f, dict) and f.get("path")]

    def run(
        self,
        instruction_file: str | Path,
        workspace: str | Path | None = None,
        review: bool = False,
        steps: int = 1,
    ) -> RunReport:
        """Execute Mandor -> Tukang -> Test -> (optional Mandor fix/review) for 1..steps deliverables."""
        total_steps = max(1, int(steps))
        session_id = uuid.uuid4().hex[:12]
        self.audit_logger.session_id = session_id

        if not self.assist_client.is_active:
            return RunReport(
                session_id=session_id,
                status="failed",
                objective=str(instruction_file),
                iterations=0,
                errors=["Foreman mode requires an active assist provider (--assist antigravity or --assist gemini)."],
                summary="Enable --assist antigravity or --assist gemini to use Mandor-Tukang build mode.",
            )

        instruction = parse_instruction_file(instruction_file)
        workspace_path = Path(
            workspace if workspace is not None else self.config.sandbox.workspace_dir
        ).resolve()
        workspace_path.mkdir(parents=True, exist_ok=True)

        readiness = self.runtime.verify_offline_readiness()
        if not readiness.ready:
            raise OfflineVerificationError(
                "Offline readiness check failed: " + "; ".join(readiness.errors)
            )

        validator = ActionValidator(
            safety_config=self.config.safety,
            allowed_files=instruction.allowed_files,
        )
        executor = CommandExecutor(
            workspace=workspace_path,
            validator=validator,
            command_timeout_seconds=self.config.execution.command_timeout_seconds,
            max_output_bytes=self.config.execution.max_output_bytes,
            audit_logger=self.audit_logger,
        )

        all_modified: list[str] = []
        all_errors: list[str] = []
        total_iterations = 0
        completed_stages: list[str] = []
        last_stage = instruction.objective
        last_test_output = ""
        final_status: Literal["completed", "failed", "paused"] = "completed"

        for step_idx in range(1, total_steps + 1):
            hw = self.hardware_guard.evaluate()
            if not hw.can_execute:
                hw = self.hardware_guard.wait_until_safe()
                if not hw.can_execute:
                    final_status = "paused"
                    all_errors.append("Hardware thresholds exceeded.")
                    break

            duty_cycle = (
                self.config.hardware.rabbit_cpu_duty_cycle
                if hw.active_mode == "RABBIT"
                else (
                    self.config.hardware.eco_cpu_duty_cycle
                    if hw.active_mode == "ECO"
                    else self.config.hardware.balanced_cpu_duty_cycle
                )
            )
            step_tag = f" step {step_idx}/{total_steps}" if total_steps > 1 else ""
            self._emit(
                f"[build {session_id}{step_tag}] Mandor={self.assist_client.provider_label} | "
                f"Tukang={self.config.model.model_name} ({hw.active_mode}, cores={hw.max_cores})"
            )

            # 1) Mandor creates file-by-file blueprint (1 assist call)
            try:
                blueprint = self._ask_mandor_blueprint(
                    raw_instruction=instruction.raw_text,
                    workspace=workspace_path,
                    allowed_commands=self.config.safety.allowed_commands,
                )
            except (GeminiAssistError, ValueError) as exc:
                self._emit(f"[mandor] Blueprint failed: {exc}", level="warning")
                all_errors.append(str(exc))
                final_status = "failed"
                break

            last_stage = blueprint.stage_name
            bp_dir = Path(instruction_file).resolve().parent / "turtleAi"
            bp_dir.mkdir(parents=True, exist_ok=True)
            bp_suffix = f"_{session_id}_s{step_idx}" if total_steps > 1 else f"_{session_id}"
            bp_file = bp_dir / f"blueprint{bp_suffix}.json"
            bp_file.write_text(blueprint.model_dump_json(indent=2), encoding="utf-8")
            self._emit(
                f"[mandor] Blueprint ready: {blueprint.stage_name} "
                f"({len(blueprint.files)} file(s), verify='{blueprint.verify_command}') -> {bp_file}"
            )

            step_modified: list[str] = []
            prior_summaries: list[str] = []

            # 2) Tukang (local 3B) writes each file directly (0 assist quota!)
            for idx, file_bp in enumerate(blueprint.files, start=1):
                total_iterations += 1
                self._emit(f"[tukang {idx}/{len(blueprint.files)}] Generating {file_bp.path} locally...")
                target_existing = ""
                candidate = (workspace_path / file_bp.path.lstrip("./")).resolve()
                if candidate.is_relative_to(workspace_path) and candidate.is_file():
                    target_existing = candidate.read_text(encoding="utf-8", errors="replace")

                try:
                    code = self._generate_file_locally(
                        file_bp=file_bp,
                        stage_name=blueprint.stage_name,
                        prior_context="\n\n".join(prior_summaries),
                        existing_content=target_existing,
                        max_cores=hw.max_cores,
                        duty_cycle=duty_cycle,
                    )
                except InferenceError as exc:
                    all_errors.append(str(exc))
                    self._emit(f"[tukang] Local generation failed for {file_bp.path}: {exc}", level="warning")
                    continue

                write_res = executor.execute(
                    ToolCall(tool="write_file", arguments={"path": file_bp.path, "content": code})
                )
                if write_res.success:
                    n_lines = len(code.splitlines())
                    self._emit(f"[tukang {idx}/{len(blueprint.files)}] Wrote {file_bp.path} ({n_lines} lines) -> OK")
                    if write_res.modified_file:
                        if write_res.modified_file not in step_modified:
                            step_modified.append(write_res.modified_file)
                        if write_res.modified_file not in all_modified:
                            all_modified.append(write_res.modified_file)
                    if file_bp.path.endswith(".go"):
                        try:
                            validator.validate_command_string(f"gofmt -w {file_bp.path}")
                            executor.execute(
                                ToolCall(tool="run_command", arguments={"command": f"gofmt -w {file_bp.path}"})
                            )
                        except ValidationError:
                            pass
                    prior_summaries.append(_extract_code_signatures(file_bp.path, code))
                else:
                    all_errors.append(write_res.error or f"Failed writing {file_bp.path}")
                    self._emit(f"[tukang] Write failed: {write_res.error}", level="warning")

            # 3) Deterministic verification + optional Mandor fix loop (capped at 2 fixes to save quota)
            max_fix_attempts = max(1, min(self.config.execution.max_retries, 2))
            verify_ok = False
            last_test_output = ""

            for attempt in range(0, max_fix_attempts + 1):
                total_iterations += 1
                self._emit(f"[verify] Running `{blueprint.verify_command}`...")
                try:
                    validator.validate_command_string(blueprint.verify_command)
                except ValidationError as exc:
                    all_errors.append(str(exc))
                    self._emit(f"[verify] Invalid verify_command: {exc}", level="warning")
                    break

                test_res = executor.execute(
                    ToolCall(tool="run_command", arguments={"command": blueprint.verify_command})
                )
                last_test_output = test_res.output or test_res.error or ""
                if test_res.success:
                    verify_ok = True
                    self._emit(f"[verify] `{blueprint.verify_command}` -> PASS")
                    break

                self._emit(
                    f"[verify] `{blueprint.verify_command}` -> FAIL ({test_res.error})",
                    level="warning",
                )
                all_errors.append(f"{test_res.error}: {last_test_output[-300:]}")
                if attempt >= max_fix_attempts:
                    break

                # Share budget evenly across all modified files so none is truncated away
                fix_budget = max(self.config.assist.max_context_chars, 6000)
                balanced_snippets = _build_balanced_file_snippets(
                    workspace=workspace_path,
                    rel_files=step_modified,
                    total_budget=fix_budget,
                )
                try:
                    fixes = self._ask_mandor_fix(
                        blueprint=blueprint,
                        test_output=last_test_output,
                        file_snippets=balanced_snippets,
                        workspace=workspace_path,
                        attempt=attempt + 1,
                    )
                except (GeminiAssistError, ValueError) as exc:
                    all_errors.append(str(exc))
                    self._emit(f"[mandor] Fix failed: {exc}", level="warning")
                    break

                for fix in fixes:
                    fpath = str(fix["path"])
                    if "old_text" in fix and "new_text" in fix:
                        f_res = executor.execute(
                            ToolCall(
                                tool="edit_file",
                                arguments={
                                    "path": fpath,
                                    "old_text": str(fix["old_text"]),
                                    "new_text": str(fix["new_text"]),
                                },
                            )
                        )
                    elif "content" in fix:
                        f_res = executor.execute(
                            ToolCall(
                                tool="write_file",
                                arguments={"path": fpath, "content": str(fix["content"])},
                            )
                        )
                    else:
                        continue
                    self._emit(
                        f"[mandor] Applied fix to {fpath} -> {'OK' if f_res.success else f_res.error}",
                        level="info" if f_res.success else "warning",
                    )
                    if f_res.success and f_res.modified_file:
                        if f_res.modified_file not in step_modified:
                            step_modified.append(f_res.modified_file)
                        if f_res.modified_file not in all_modified:
                            all_modified.append(f_res.modified_file)

            if not verify_ok:
                final_status = "failed"
                if total_steps > 1:
                    self._emit(
                        f"[build {session_id}] Stopping at step {step_idx}/{total_steps} due to verification failure.",
                        level="warning",
                    )
                break

            completed_stages.append(blueprint.stage_name)

        # 4) Optional single Mandor diff review at the end of all completed steps
        review_note = ""
        if final_status == "completed" and review and all_modified:
            diff_res = executor.execute(ToolCall(tool="run_command", arguments={"command": "git diff"}))
            diff_text = (diff_res.output or "").strip()
            review_budget = max(self.config.assist.max_context_chars, 5000)
            if not diff_text:
                diff_text = _build_balanced_file_snippets(
                    workspace=workspace_path,
                    rel_files=all_modified,
                    total_budget=review_budget,
                )
            else:
                diff_text = diff_text[:review_budget]
            try:
                self._emit(f"[mandor] Asking {self.assist_client.provider_label} for concise code review...")
                review_note = self.assist_client.ask(
                    "Give a concise 3-bullet code review of this verified deliverable. "
                    "Do NOT edit files.\n"
                    f"Stages: {', '.join(completed_stages)}\n"
                    f"Modified files: {all_modified}\n"
                    f"Code / Diff:\n{diff_text}\n",
                    reason="mandor_review",
                    workspace=workspace_path,
                    read_only_plan=True,
                )
                self._emit(f"[mandor review]\n{review_note}")
            except GeminiAssistError as exc:
                self._emit(f"[mandor] Review skipped ({exc})", level="warning")

        if final_status == "paused":
            summary = f"Paused after {len(completed_stages)}/{total_steps} step(s) (COOL DOWN)."
        elif final_status == "completed":
            stage_label = (
                f"{len(completed_stages)} step(s): " + " -> ".join(completed_stages)
                if len(completed_stages) > 1
                else last_stage
            )
            summary = f"Completed '{stage_label}' ({len(all_modified)} file(s), verify PASS)."
        else:
            prefix = (
                f"Completed {len(completed_stages)}/{total_steps} step(s); failed on '{last_stage}'"
                if total_steps > 1
                else f"Build failed verification for '{last_stage}'"
            )
            detail = last_test_output[-250:] if last_test_output else (all_errors[-1] if all_errors else "")
            summary = f"{prefix}: {detail}"

        if review_note:
            summary += f"\nReview: {review_note[:300]}"

        return RunReport(
            session_id=session_id,
            status=final_status,
            objective=last_stage,
            iterations=total_iterations,
            modified_files=all_modified,
            errors=all_errors,
            summary=summary,
        )
