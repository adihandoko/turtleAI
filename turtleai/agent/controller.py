"""Autonomous execution loop controller (Phase 3)."""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel, Field

from turtleai.agent.context_extractor import extract_targeted_context
from turtleai.agent.decomposer import (
    TaskDecomposer,
    assess_instruction_for_split,
    is_subtask_done,
    load_existing_queue,
    mark_subtask_done,
    save_queue_state,
)
from turtleai.agent.executor import CommandExecutor
from turtleai.agent.memory import (
    SessionMemory,
    SessionRecord,
    StepRecord,
    analyze_recovery,
)
from turtleai.agent.planner import (
    ExecutionPlan,
    ParsedInstruction,
    PlanStep,
    TaskPlanner,
    parse_instruction_file,
)
from turtleai.agent.safety import CommandSafetyPolicy
from turtleai.agent.validator import ActionValidator, RestrictedCommandError, ValidationError
from turtleai.config import TurtleConfig
from turtleai.hardware.thermal_monitor import HardwareGuard
from turtleai.logging_setup import AuditLogger
from turtleai.runtime.gemini_assist import GeminiAssistClient, GeminiAssistError
from turtleai.runtime.llama_runtime import InferenceError, LlamaRuntime
from turtleai.runtime.model_manager import OfflineVerificationError
from turtleai.state import RuntimeState, StateStore


class RunReport(BaseModel):
    """Final report produced at the end of a TurtleAI run."""

    session_id: str
    status: str
    objective: str
    iterations: int
    modified_files: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    summary: str = ""


class AgentController:
    """Orchestrates instruction parsing, planning, and step-by-step tool execution."""

    def __init__(
        self,
        config: TurtleConfig,
        runtime: LlamaRuntime | None = None,
        state_store: StateStore | None = None,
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
        self.state_store = state_store or StateStore(config.paths.state_file)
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
        """Log progress to turtleai.log and optional CLI callback."""
        log_fn = getattr(self.logger, level, self.logger.info)
        log_fn(message)
        if self.progress_callback is not None:
            self.progress_callback(message)

    @staticmethod
    def _detect_test_command(workspace_files: list[str], allowed_commands: list[str]) -> str:
        """Pick a project-appropriate example command for run_command based on workspace files."""
        allowed_lower = [c.strip().lower() for c in allowed_commands]
        has_go = any(f == "go.mod" or f.endswith(".go") for f in workspace_files)
        has_py = any(
            f in ("pyproject.toml", "pytest.ini", "requirements.txt") or f.endswith(".py")
            for f in workspace_files
        )
        if has_go:
            if any(c.startswith("go test") for c in allowed_lower):
                return "go test ./..."
            if any(c.startswith("make test") for c in allowed_lower):
                return next(c for c in allowed_commands if c.strip().lower().startswith("make test"))
        if has_py and any(c.startswith("pytest") for c in allowed_lower):
            return "pytest"
        for preferred in ("go test", "pytest", "git status", "ls"):
            if any(c.startswith(preferred) for c in allowed_lower):
                return "go test ./..." if preferred == "go test" else preferred
        return allowed_commands[0] if allowed_commands else "ls"

    @staticmethod
    def _should_advance_step(tool_name: str, step: PlanStep) -> bool:
        """Avoid advancing past implementation steps on read-only exploration calls."""
        if tool_name in ("write_file", "edit_file", "run_command"):
            return True
        if tool_name in ("read_file", "list_files", "search_code"):
            text = f"{step.title} {step.description}".lower()
            read_keywords = (
                "inspect",
                "review",
                "read",
                "analyze",
                "examine",
                "explore",
                "understand",
                "check",
                "struktur",
                "baca",
                "tinjau",
            )
            return any(kw in text for kw in read_keywords)
        return False

    @staticmethod
    def _format_history_lines(history: list[StepRecord], limit: int = 5) -> list[str]:
        recent = history[-limit:]
        lines: list[str] = []
        for idx, h in enumerate(recent):
            snippet_len = 500 if idx == len(recent) - 1 else 250
            detail = (h.output or h.error or "")[:snippet_len]
            lines.append(
                f"- iter {h.iteration}: {h.tool}({h.arguments}) -> "
                f"{'OK' if h.success else 'ERR'}: {detail}"
            )
        return lines

    def _build_step_prompt(
        self,
        instruction: ParsedInstruction,
        plan: ExecutionPlan,
        current_step_idx: int,
        history: list[StepRecord],
        last_error: str | None = None,
        loop_warning: str | None = None,
        finish_hint: str | None = None,
    ) -> str:
        step = plan.steps[min(current_step_idx, len(plan.steps) - 1)]
        history_lines = self._format_history_lines(history, limit=5)
        example_cmd = self._detect_test_command(
            plan.workspace_files, self.config.safety.allowed_commands
        )
        allowed_cmds_str = ", ".join(self.config.safety.allowed_commands)
        error_hint = f"\nPrevious validation/execution error: {last_error}\n" if last_error else ""
        loop_hint = f"\nWARNING: {loop_warning}\n" if loop_warning else ""
        done_hint = f"\nHINT: {finish_hint}\n" if finish_hint else ""
        return (
            "You are TurtleAI, a local offline autonomous coding agent.\n"
            "Execute ONLY ONE next action as a single valid JSON object.\n"
            "Allowed tools:\n"
            '  {"tool": "list_files", "arguments": {"path": "."}, "reasoning": "..."}\n'
            '  {"tool": "search_code", "arguments": {"query": "SymbolName", "path": "."}, "reasoning": "..."}\n'
            '  {"tool": "read_file", "arguments": {"path": "file", "start_line": 1, "end_line": 120}, "reasoning": "..."}\n'
            '  {"tool": "write_file", "arguments": {"path": "file", "content": "..."}, "reasoning": "..."}\n'
            '  {"tool": "edit_file", "arguments": {"path": "file", "old_text": "...", "new_text": "..."}, "reasoning": "..."}\n'
            f'  {{"tool": "run_command", "arguments": {{"command": "{example_cmd}"}}, "reasoning": "..."}}\n'
            '  {"tool": "finish", "arguments": {"summary": "..."}, "reasoning": "..."}\n'
            f"Allowed commands: {allowed_cmds_str}\n"
            "Do NOT repeat the exact same tool call and arguments twice in a row. "
            "Use search_code to locate symbols first, then read_file with start_line/end_line and edit_file for targeted edits.\n"
            f"\nObjective:\n{instruction.objective[:1500]}\n"
            f"Current step ({step.step_id}/{len(plan.steps)}): {step.title} - {step.description[:250]}\n"
            f"Allowed files: {instruction.allowed_files[:15] or 'any inside workspace'}\n"
            f"Workspace files: {plan.workspace_files[:20]}\n"
            "Recent history:\n"
            + ("\n".join(history_lines) if history_lines else "- none")
            + error_hint
            + loop_hint
            + done_hint
            + "\nReturn ONLY valid JSON."
        )

    def run(
        self,
        instruction_file: str | Path,
        workspace: str | Path | None = None,
        allow_auto_split: bool = True,
    ) -> RunReport:
        """Execute an instruction file step-by-step within configured safety bounds."""
        session_id = uuid.uuid4().hex[:12]
        self.audit_logger.session_id = session_id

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

        # Preflight instruction size & complexity check (0 LLM tokens)
        if allow_auto_split:
            assessment = assess_instruction_for_split(
                instruction=instruction,
                workspace=workspace_path,
                max_chars=self.config.execution.split_char_threshold,
                max_allowed_files=self.config.execution.split_max_files,
            )
            reason_str = "; ".join(assessment.reasons) if assessment.reasons else "within single-task bounds"
            self._emit(
                f"[preflight] Instruction check: chars={assessment.char_count}, "
                f"lines={assessment.line_count}, allowed_files={assessment.allowed_files_count} "
                f"-> split={'yes' if (assessment.should_split and self.config.execution.auto_split) else 'no'} "
                f"({reason_str})"
            )
            self.audit_logger.record(
                event_type="preflight_split_assessment",
                phase="preflight",
                payload=assessment.model_dump(),
            )
            if self.config.execution.auto_split and assessment.should_split:
                pre_split_hw = self.hardware_guard.evaluate()
                if pre_split_hw.can_execute:
                    src_instruction_path = Path(instruction_file).resolve()
                    subtasks_dir = src_instruction_path.parent / "turtleAi"
                    existing_entries = load_existing_queue(subtasks_dir, src_instruction_path)
                    queue_entries: list[dict[str, object]] = []
                    subtask_files: list[Path] = []

                    if existing_entries is not None:
                        queue_entries = existing_entries
                        subtask_files = [subtasks_dir / str(e["file"]) for e in queue_entries]
                        self._emit(
                            f"[split] Resuming {len(subtask_files)} micro-task(s) in {subtasks_dir}:"
                        )
                    else:
                        decomposer = TaskDecomposer(
                            assist_client=self.assist_client,
                            runtime=self.runtime,
                            max_cores=pre_split_hw.max_cores,
                            cpu_duty_cycle=self.config.hardware.eco_cpu_duty_cycle,
                            emit_fn=self._emit,
                        )
                        subtask_files = decomposer.decompose(
                            instruction=instruction,
                            workspace=workspace_path,
                            output_dir=subtasks_dir,
                        )
                        if len(subtask_files) > 1:
                            queue_entries = [
                                {"file": sf.name, "status": "pending", "session_id": "", "modified_files": []}
                                for sf in subtask_files
                            ]
                            save_queue_state(subtasks_dir, src_instruction_path, queue_entries)
                            self._emit(
                                f"[split] Decomposed into {len(subtask_files)} micro-task(s) in {subtasks_dir}:"
                            )

                    if len(subtask_files) > 1:
                        for idx, sf in enumerate(subtask_files, start=1):
                            done_flag = " [DONE]" if is_subtask_done(sf) else ""
                            self._emit(f"[split]   {idx}. {sf.name}{done_flag}")
                        all_modified: list[str] = []
                        all_errors: list[str] = []
                        total_iters = 0
                        for idx, sf in enumerate(subtask_files, start=1):
                            if is_subtask_done(sf):
                                self._emit(
                                    f"[queue {idx}/{len(subtask_files)}] Skipping already completed: {sf.name}"
                                )
                                continue
                            self._emit(
                                f"[queue {idx}/{len(subtask_files)}] Running micro-task: {sf.name}"
                            )
                            sub_report = self.run(
                                instruction_file=sf,
                                workspace=workspace_path,
                                allow_auto_split=False,
                            )
                            total_iters += sub_report.iterations
                            for mf in sub_report.modified_files:
                                if mf not in all_modified:
                                    all_modified.append(mf)
                            all_errors.extend(sub_report.errors)
                            if sub_report.status != "completed":
                                queue_entries[idx - 1] = {
                                    "file": sf.name,
                                    "status": sub_report.status,
                                    "session_id": sub_report.session_id,
                                    "modified_files": sub_report.modified_files,
                                }
                                save_queue_state(subtasks_dir, src_instruction_path, queue_entries)
                                summary = (
                                    f"Stopped at micro-task {idx}/{len(subtask_files)} ({sf.name}): "
                                    f"{sub_report.summary}. Remaining subtasks saved in {subtasks_dir}"
                                )
                                return RunReport(
                                    session_id=session_id,
                                    status=sub_report.status,
                                    objective=instruction.objective,
                                    iterations=total_iters,
                                    modified_files=all_modified,
                                    errors=all_errors,
                                    summary=summary,
                                )

                            done_path = mark_subtask_done(
                                sf,
                                session_id=sub_report.session_id,
                                modified_files=sub_report.modified_files,
                            )
                            queue_entries[idx - 1] = {
                                "file": done_path.name,
                                "status": "done",
                                "session_id": sub_report.session_id,
                                "modified_files": sub_report.modified_files,
                            }
                            save_queue_state(subtasks_dir, src_instruction_path, queue_entries)
                            self._emit(
                                f"[queue {idx}/{len(subtask_files)}] Marked done: {done_path.name}"
                            )
                        return RunReport(
                            session_id=session_id,
                            status="completed",
                            objective=instruction.objective,
                            iterations=total_iters,
                            modified_files=all_modified,
                            errors=all_errors,
                            summary=(
                                f"Completed all {len(subtask_files)} micro-task(s) "
                                f"in {subtasks_dir}."
                            ),
                        )

        # Pre-flight hardware protection BEFORE any inference (including planning)
        pre_hw = self.hardware_guard.evaluate()
        if not pre_hw.can_execute:
            warn_msg = "; ".join(pre_hw.warnings) or "Hardware thresholds exceeded."
            self._emit(f"[COOL_DOWN] {warn_msg}", level="warning")
            self.state_store.save(
                RuntimeState(
                    current_task=str(instruction_file),
                    current_phase="cooling_down",
                    current_model=self.config.model.model_name,
                    mode=self.config.mode,
                    cpu_usage=pre_hw.cpu_usage,
                    ram_usage=pre_hw.ram_usage,
                    temperature_c=pre_hw.temperature_c,
                    iteration_count=0,
                    test_status="not_run",
                    execution_status="cooling_down",
                )
            )
            pre_hw = self.hardware_guard.wait_until_safe(
                on_poll=lambda snap, n: self._emit(
                    f"[COOL_DOWN poll {n}] temp={snap.temperature_c}°C ram={snap.ram_usage}% "
                    f"(target <= {self.config.hardware.resume_temp_c}°C)"
                )
            )
            if not pre_hw.can_execute:
                summary = (
                    "Paused before planning (COOL DOWN): hardware did not return to safe limits. "
                    + ("; ".join(pre_hw.warnings))
                )
                self._emit(f"[paused] {summary}", level="warning")
                self.state_store.save(
                    RuntimeState(
                        current_task=str(instruction_file),
                        current_phase="cooling_down",
                        current_model=self.config.model.model_name,
                        mode=self.config.mode,
                        cpu_usage=pre_hw.cpu_usage,
                        ram_usage=pre_hw.ram_usage,
                        temperature_c=pre_hw.temperature_c,
                        iteration_count=0,
                        test_status="not_run",
                        execution_status="paused",
                    )
                )
                self.audit_logger.record(
                    event_type="run_paused_hardware",
                    phase="preflight",
                    payload={"summary": summary, "temperature_c": pre_hw.temperature_c, "ram_usage": pre_hw.ram_usage},
                )
                return RunReport(
                    session_id=session_id,
                    status="paused",
                    objective=instruction.objective,
                    iterations=0,
                    errors=[summary],
                    summary=summary,
                )

        max_cores = pre_hw.max_cores
        delay_seconds = pre_hw.delay_seconds
        duty_cycle = (
            self.config.hardware.rabbit_cpu_duty_cycle
            if pre_hw.active_mode == "RABBIT"
            else (
                self.config.hardware.eco_cpu_duty_cycle
                if pre_hw.active_mode == "ECO"
                else self.config.hardware.balanced_cpu_duty_cycle
            )
        )
        temp_label = f"{pre_hw.temperature_c:.1f}°C" if pre_hw.temperature_c is not None else "unavailable"
        ram_label = f"{pre_hw.ram_usage:.1f}%" if pre_hw.ram_usage is not None else "unavailable"
        self._emit(
            f"[session {session_id}] Starting in {pre_hw.active_mode} mode "
            f"(cores={max_cores}, duty={int(duty_cycle * 100)}%, temp={temp_label}, ram={ram_label})"
        )
        self._emit("[planning] Analyzing workspace and generating execution plan...")

        planner = TaskPlanner(
            runtime=self.runtime,
            max_cores=max_cores,
            cpu_duty_cycle=duty_cycle,
            assist_client=self.assist_client,
            emit_fn=self._emit,
        )
        plan = planner.plan(instruction, workspace_path)
        self._emit(f"[planning] Plan ready with {len(plan.steps)} step(s).")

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

        memory = SessionMemory(Path(self.config.logging.log_dir) / f"session_{session_id}.json")
        record = SessionRecord(
            session_id=session_id,
            instruction_path=str(instruction_file),
            raw_instruction=instruction.raw_text,
            workspace=str(workspace_path),
            plan_steps=[s.model_dump() for s in plan.steps],
        )
        memory.save(record)

        self.audit_logger.record(
            event_type="plan_created",
            phase="planning",
            payload={"objective": plan.objective, "steps": record.plan_steps},
        )

        self.state_store.save(
            RuntimeState(
                current_task=str(instruction_file),
                current_phase="executing",
                current_model=self.config.model.model_name,
                mode=self.config.mode,
                iteration_count=0,
                test_status="not_run",
                execution_status="running",
            )
        )

        deadline = time.monotonic() + (self.config.execution.task_timeout_minutes * 60)
        consecutive_errors = 0
        last_error: str | None = None
        loop_warning: str | None = None
        finish_hint: str | None = None
        last_call_sig: str | None = None
        same_call_streak = 0
        recent_call_sigs: list[str] = []
        current_step_idx = 0
        final_status = "failed"
        final_summary = "Reached maximum iterations without finishing."

        for iteration in range(1, self.config.execution.max_iterations + 1):
            live_state = self.state_store.load(
                default_model=self.config.model.model_name,
                default_mode=self.config.mode,
            )
            if live_state.execution_status == "stopped":
                final_status = "stopped"
                final_summary = "Execution stopped by user request."
                break

            if time.monotonic() >= deadline:
                final_status = "failed"
                final_summary = (
                    f"Task timed out after {self.config.execution.task_timeout_minutes} minutes."
                )
                record.errors.append(final_summary)
                break

            hw_snap = self.hardware_guard.evaluate()
            if not hw_snap.can_execute:
                self._emit(
                    "[COOL_DOWN] " + ("; ".join(hw_snap.warnings) or "Waiting for hardware recovery."),
                    level="warning",
                )
                self.state_store.save(
                    RuntimeState(
                        current_task=str(instruction_file),
                        current_phase="cooling_down",
                        current_model=self.config.model.model_name,
                        mode=self.config.mode,
                        cpu_usage=hw_snap.cpu_usage,
                        ram_usage=hw_snap.ram_usage,
                        temperature_c=hw_snap.temperature_c,
                        iteration_count=iteration - 1,
                        test_status="not_run",
                        execution_status="cooling_down",
                    )
                )
                hw_snap = self.hardware_guard.wait_until_safe(
                    on_poll=lambda snap, n: self._emit(
                        f"[COOL_DOWN poll {n}] temp={snap.temperature_c}°C ram={snap.ram_usage}% "
                        f"(target <= {self.config.hardware.resume_temp_c}°C)"
                    )
                )
                if not hw_snap.can_execute:
                    final_status = "paused"
                    final_summary = (
                        "Paused in COOL DOWN: hardware resources did not return to safe limits."
                    )
                    self._emit(f"[paused] {final_summary}", level="warning")
                    record.errors.append(final_summary)
                    break

            max_cores = hw_snap.max_cores
            delay_seconds = hw_snap.delay_seconds
            duty_cycle = (
                self.config.hardware.rabbit_cpu_duty_cycle
                if hw_snap.active_mode == "RABBIT"
                else (
                    self.config.hardware.eco_cpu_duty_cycle
                    if hw_snap.active_mode == "ECO"
                    else self.config.hardware.balanced_cpu_duty_cycle
                )
            )
            self._emit(
                f"[iter {iteration}/{self.config.execution.max_iterations}] "
                f"mode={hw_snap.active_mode} cores={max_cores} duty={int(duty_cycle * 100)}% thinking..."
            )

            prompt = self._build_step_prompt(
                instruction=instruction,
                plan=plan,
                current_step_idx=current_step_idx,
                history=record.history,
                last_error=last_error,
                loop_warning=loop_warning,
                finish_hint=finish_hint,
            )

            advisor_hint = ""
            cloud_tool_call = None
            if (
                self.assist_client.is_active
                and consecutive_errors >= self.config.assist.escalate_after_failures
            ):
                active_step = plan.steps[min(current_step_idx, len(plan.steps) - 1)]
                targeted_context = extract_targeted_context(
                    workspace=workspace_path,
                    objective=instruction.objective,
                    step_text=f"{active_step.title} {active_step.description}",
                    allowed_files=instruction.allowed_files,
                    last_error=last_error,
                    max_chars=self.config.assist.max_context_chars,
                )
                context_block = (
                    f"Extracted local code snippets (0-token local retrieval):\n{targeted_context}\n"
                    if targeted_context
                    else ""
                )
                recent_for_hint = "\n".join(self._format_history_lines(record.history, limit=5)) or "- none"

                if self.config.assist.use_for_targeted_patch:
                    self._emit(
                        f"[iter {iteration}/{self.config.execution.max_iterations}] "
                        f"Asking {self.assist_client.provider_label} for targeted patch/action "
                        f"(local snippets: {len(targeted_context)} chars)..."
                    )
                    example_cmd = self._detect_test_command(
                        plan.workspace_files, self.config.safety.allowed_commands
                    )
                    patch_prompt = (
                        "You are TurtleAI's targeted cloud assistant. "
                        "Return ONLY ONE valid JSON tool call (prefer edit_file for targeted changes, "
                        "search_code/read_file with line ranges, or run_command).\n"
                        "Allowed tools:\n"
                        '  {"tool": "search_code", "arguments": {"query": "...", "path": "."}, "reasoning": "..."}\n'
                        '  {"tool": "read_file", "arguments": {"path": "file", "start_line": 1, "end_line": 120}, "reasoning": "..."}\n'
                        '  {"tool": "edit_file", "arguments": {"path": "file", "old_text": "...", "new_text": "..."}, "reasoning": "..."}\n'
                        '  {"tool": "write_file", "arguments": {"path": "file", "content": "..."}, "reasoning": "..."}\n'
                        f'  {{"tool": "run_command", "arguments": {{"command": "{example_cmd}"}}, "reasoning": "..."}}\n'
                        '  {"tool": "finish", "arguments": {"summary": "..."}, "reasoning": "..."}\n'
                        f"Objective: {instruction.objective[:800]}\n"
                        f"Current step ({active_step.step_id}/{len(plan.steps)}): {active_step.title} - {active_step.description[:250]}\n"
                        f"Allowed files: {instruction.allowed_files[:15] or 'any inside workspace'}\n"
                        f"Allowed commands: {', '.join(self.config.safety.allowed_commands)}\n"
                        f"Workspace files: {plan.workspace_files[:15]}\n"
                        f"Recent history:\n{recent_for_hint}\n"
                        f"Last error: {last_error}\n"
                        + context_block
                        + "Return ONLY valid JSON."
                    )
                    try:
                        raw_cloud = self.assist_client.ask(
                            patch_prompt, reason=f"targeted_patch_iter_{iteration}"
                        )
                        cloud_tool_call = validator.validate(raw_cloud)
                        cloud_target = (
                            cloud_tool_call.arguments.get("path")
                            or cloud_tool_call.arguments.get("query")
                            or cloud_tool_call.arguments.get("command")
                            or ""
                        )
                        cloud_label = f"({cloud_target})" if cloud_target else ""
                        self._emit(
                            f"[iter {iteration}/{self.config.execution.max_iterations}] "
                            f"[assist] {self.assist_client.provider_label} -> "
                            f"tool={cloud_tool_call.tool}{cloud_label}"
                        )
                    except (GeminiAssistError, RestrictedCommandError, ValidationError) as exc:
                        self._emit(
                            f"[assist] {self.assist_client.provider_label} targeted patch failed ({exc}); falling back to local model.",
                            level="warning",
                        )
                        cloud_tool_call = None
                else:
                    self._emit(
                        f"[iter {iteration}/{self.config.execution.max_iterations}] "
                        f"Asking {self.assist_client.provider_label} for guidance hint (execution stays local)..."
                    )
                    hint_prompt = (
                        "You are an advisor for a local 3B coding agent. "
                        "Do NOT write full code or tool JSON. Give 2-3 concise bullet hints "
                        "to fix the error or break out of the loop so the local agent can execute the next step.\n"
                        f"Objective: {instruction.objective[:600]}\n"
                        f"Workspace files: {plan.workspace_files[:15]}\n"
                        f"Allowed commands: {', '.join(self.config.safety.allowed_commands)}\n"
                        f"Recent history:\n{recent_for_hint}\n"
                        f"Last error: {last_error}\n"
                        + context_block
                    )
                    try:
                        hint_text = self.assist_client.ask(hint_prompt, reason=f"hint_iter_{iteration}")
                        preview_hint = hint_text.replace("\n", " ")[:180]
                        self._emit(
                            f"[iter {iteration}/{self.config.execution.max_iterations}] "
                            f"[assist] Hint received ({len(hint_text)} chars): {preview_hint}"
                        )
                        advisor_hint = f"\nAdvisor hint (apply using one valid JSON tool call):\n{hint_text[:600]}\n"
                    except GeminiAssistError as exc:
                        self._emit(
                            f"[assist] {self.assist_client.provider_label} hint failed ({exc}); continuing locally.",
                            level="warning",
                        )

            raw_local_output: str | None = None
            try:
                if cloud_tool_call is not None:
                    tool_call = cloud_tool_call
                else:
                    inf = self.runtime.generate(
                        prompt=prompt + advisor_hint,
                        max_tokens=512,
                        max_cores=max_cores,
                        cpu_duty_cycle=duty_cycle,
                    )
                    raw_local_output = inf.text
                    tool_call = validator.validate(inf.text)
            except (InferenceError, RestrictedCommandError, ValidationError) as exc:
                consecutive_errors += 1
                last_error = str(exc)
                self._emit(
                    f"[iter {iteration}/{self.config.execution.max_iterations}] "
                    f"Local AI gagal ({type(exc).__name__}): {last_error}",
                    level="warning",
                )
                if raw_local_output is not None:
                    preview = raw_local_output.replace("\n", " ")[:200]
                    self._emit(
                        f"[iter {iteration}/{self.config.execution.max_iterations}] "
                        f"Output lokal: {preview!r}",
                        level="warning",
                    )
                record.errors.append(last_error)
                record.retries.append({"iteration": iteration, "reason": last_error})
                record.history.append(
                    StepRecord(
                        iteration=iteration,
                        step_id=plan.steps[min(current_step_idx, len(plan.steps) - 1)].step_id,
                        tool="invalid",
                        success=False,
                        error=last_error,
                    )
                )
                memory.save(record)
                if consecutive_errors >= self.config.execution.max_retries:
                    final_status = "failed"
                    final_summary = (
                        f"Stopped after {consecutive_errors} consecutive errors: {last_error}"
                    )
                    break
                if delay_seconds > 0:
                    self.sleep_fn(delay_seconds)
                continue

            call_sig = f"{tool_call.tool}:{json.dumps(tool_call.arguments, sort_keys=True)}"
            if call_sig == last_call_sig:
                same_call_streak += 1
            else:
                last_call_sig = call_sig
                same_call_streak = 1
            recent_call_sigs.append(call_sig)
            if len(recent_call_sigs) > 6:
                recent_call_sigs.pop(0)
            window_repeats = recent_call_sigs.count(call_sig)

            if same_call_streak >= 3 or window_repeats >= 4:
                loop_msg = (
                    f"Loop detected: repeated identical call {tool_call.tool}({tool_call.arguments}) "
                    f"(streak={same_call_streak}, recent={window_repeats}/6). "
                    "Choose a different tool, call finish if tests already passed, or change arguments."
                )
                self._emit(
                    f"[iter {iteration}/{self.config.execution.max_iterations}] {loop_msg}",
                    level="warning",
                )
                consecutive_errors += 1
                last_error = loop_msg
                loop_warning = loop_msg
                record.errors.append(loop_msg)
                record.retries.append({"iteration": iteration, "reason": loop_msg})
                record.history.append(
                    StepRecord(
                        iteration=iteration,
                        step_id=plan.steps[min(current_step_idx, len(plan.steps) - 1)].step_id,
                        tool=tool_call.tool,
                        arguments=tool_call.arguments,
                        success=False,
                        error=loop_msg,
                    )
                )
                memory.save(record)
                if consecutive_errors >= self.config.execution.max_retries:
                    final_status = "failed"
                    final_summary = (
                        f"Stopped after {consecutive_errors} consecutive failures: {last_error}"
                    )
                    break
                if delay_seconds > 0:
                    self.sleep_fn(delay_seconds)
                continue

            if (
                tool_call.tool == "finish"
                and not record.modified_files
                and len(plan.steps) > 1
            ):
                premature_msg = (
                    "Cannot call finish yet: no files have been created or modified. "
                    "Implement the requested changes and run verification tests first."
                )
                self._emit(
                    f"[iter {iteration}/{self.config.execution.max_iterations}] {premature_msg}",
                    level="warning",
                )
                consecutive_errors += 1
                last_error = premature_msg
                record.errors.append(premature_msg)
                record.retries.append({"iteration": iteration, "reason": premature_msg})
                record.history.append(
                    StepRecord(
                        iteration=iteration,
                        step_id=plan.steps[min(current_step_idx, len(plan.steps) - 1)].step_id,
                        tool="finish",
                        arguments=tool_call.arguments,
                        success=False,
                        error=premature_msg,
                    )
                )
                memory.save(record)
                if consecutive_errors >= self.config.execution.max_retries:
                    final_status = "failed"
                    final_summary = (
                        f"Stopped after {consecutive_errors} consecutive failures: {last_error}"
                    )
                    break
                if delay_seconds > 0:
                    self.sleep_fn(delay_seconds)
                continue

            exec_result = executor.execute(tool_call)
            target_arg = (
                tool_call.arguments.get("path")
                or tool_call.arguments.get("query")
                or tool_call.arguments.get("command")
                or ""
            )
            target_label = f"({target_arg})" if target_arg else ""
            status_detail = "OK" if exec_result.success else f"ERR: {exec_result.error}"
            source_tag = "[assist] " if cloud_tool_call is not None else ""
            self._emit(
                f"[iter {iteration}/{self.config.execution.max_iterations}] "
                f"{source_tag}tool={tool_call.tool}{target_label} -> {status_detail}",
                level="info" if exec_result.success else "warning",
            )
            step_record = StepRecord(
                iteration=iteration,
                step_id=plan.steps[min(current_step_idx, len(plan.steps) - 1)].step_id,
                tool=tool_call.tool,
                arguments=tool_call.arguments,
                success=exec_result.success,
                output=exec_result.output,
                error=exec_result.error,
            )
            record.history.append(step_record)

            if exec_result.modified_file and exec_result.modified_file not in record.modified_files:
                record.modified_files.append(exec_result.modified_file)

            if same_call_streak == 2:
                loop_warning = (
                    f"You already ran {tool_call.tool}({tool_call.arguments}) twice in a row. "
                    "Do NOT repeat it again; pick a different line range, edit a file, or try another command."
                )
            else:
                loop_warning = None

            if exec_result.success:
                consecutive_errors = 0
                last_error = None
                current_step = plan.steps[min(current_step_idx, len(plan.steps) - 1)]
                if (
                    current_step_idx < len(plan.steps) - 1
                    and self._should_advance_step(tool_call.tool, current_step)
                ):
                    current_step_idx += 1
                cmd_str = str(tool_call.arguments.get("command", "")).lower()
                is_test_cmd = tool_call.tool == "run_command" and any(
                    tok in cmd_str for tok in ("go test", "pytest", "make test", "go build")
                )
                if (
                    is_test_cmd
                    and record.modified_files
                    and current_step_idx == len(plan.steps) - 1
                ):
                    finish_hint = (
                        "Verification command passed and target files have been modified. "
                        'Call {"tool": "finish", "arguments": {"summary": "..."}} now unless more edits are strictly needed.'
                    )
                else:
                    finish_hint = None
            else:
                consecutive_errors += 1
                finish_hint = None
                err_head = exec_result.error or "Tool execution failed."
                if exec_result.output:
                    # Include tail of command output so compiler/test file:line errors
                    # reach both the next prompt and extract_targeted_context().
                    out_tail = exec_result.output[-800:].strip()
                    last_error = f"{err_head}\n{out_tail}"
                else:
                    last_error = err_head
                record.errors.append(last_error)
                record.retries.append({"iteration": iteration, "reason": last_error})

            self.state_store.save(
                RuntimeState(
                    current_task=str(instruction_file),
                    current_phase=f"step_{current_step_idx + 1}/{len(plan.steps)}",
                    current_model=self.config.model.model_name,
                    mode=self.config.mode,
                    iteration_count=iteration,
                    test_status="not_run",
                    execution_status="running",
                )
            )
            memory.save(record)

            if tool_call.tool == "finish":
                final_status = "completed"
                final_summary = exec_result.output
                break

            if consecutive_errors >= self.config.execution.max_retries:
                final_status = "failed"
                final_summary = (
                    f"Stopped after {consecutive_errors} consecutive failures: {last_error}"
                )
                break

            if delay_seconds > 0:
                self.sleep_fn(delay_seconds)

        record.final_status = final_status
        record.summary = final_summary
        memory.save(record)

        self.state_store.save(
            RuntimeState(
                current_task=str(instruction_file),
                current_phase="done",
                current_model=self.config.model.model_name,
                mode=self.config.mode,
                iteration_count=len(record.history),
                test_status="not_run",
                execution_status=final_status,  # type: ignore[arg-type]
            )
        )
        self.audit_logger.record(
            event_type="run_finished",
            phase="report",
            payload={
                "status": final_status,
                "iterations": len(record.history),
                "modified_files": record.modified_files,
                "summary": final_summary,
            },
        )

        return RunReport(
            session_id=session_id,
            status=final_status,
            objective=instruction.objective,
            iterations=len(record.history),
            modified_files=record.modified_files,
            errors=record.errors,
            summary=final_summary,
        )

    def recover(self, session_file: str | Path) -> RunReport:
        """Recover an interrupted session without ever auto-replaying destructive commands."""
        memory = SessionMemory(session_file)
        previous = memory.load()
        if previous is None:
            raise FileNotFoundError(f"Session file not found: {session_file}")

        policy = CommandSafetyPolicy(self.config.safety)
        recovery_info = analyze_recovery(previous, safety_policy=policy)
        self.audit_logger.record(
            event_type="session_recovery_started",
            phase="recovery",
            payload=recovery_info.model_dump(),
        )
        return self.run(
            instruction_file=previous.instruction_path,
            workspace=previous.workspace,
        )
