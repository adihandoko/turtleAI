"""Validated structured tool-call and command executor (Phase 3)."""

from __future__ import annotations

import subprocess
from pathlib import Path

from pydantic import BaseModel

from turtleai.agent.context_extractor import search_workspace
from turtleai.agent.validator import ActionValidator, ToolCall, ValidationError
from turtleai.logging_setup import AuditLogger


class ExecutionError(Exception):
    """Raised when a tool execution fails due to boundary or runtime errors."""


class ExecutionResult(BaseModel):
    """Structured result of executing a single validated ToolCall."""

    tool: str
    success: bool
    output: str = ""
    error: str | None = None
    exit_code: int | None = None
    modified_file: str | None = None
    truncated: bool = False


class CommandExecutor:
    """Executes validated structured tool calls strictly inside the workspace."""

    def __init__(
        self,
        workspace: str | Path,
        validator: ActionValidator,
        command_timeout_seconds: int = 120,
        max_output_bytes: int = 65536,
        audit_logger: AuditLogger | None = None,
    ) -> None:
        self.workspace = Path(workspace).resolve()
        self.validator = validator
        self.command_timeout_seconds = command_timeout_seconds
        self.max_output_bytes = max_output_bytes
        self.audit_logger = audit_logger

    def _resolve_workspace_path(self, rel_path: str) -> Path:
        candidate = Path(rel_path)
        if candidate.is_absolute():
            raise ExecutionError(f"Absolute paths are forbidden: '{rel_path}'")
        resolved = (self.workspace / candidate).resolve()
        if not resolved.is_relative_to(self.workspace):
            raise ExecutionError(f"Path escapes workspace boundary: '{rel_path}'")
        return resolved

    def _truncate(self, raw: bytes) -> tuple[str, bool]:
        truncated = len(raw) > self.max_output_bytes
        clipped = raw[: self.max_output_bytes] if truncated else raw
        return clipped.decode("utf-8", errors="replace"), truncated

    def execute(self, call: ToolCall) -> ExecutionResult:
        """Execute a validated ToolCall and return structured ExecutionResult."""
        self.workspace.mkdir(parents=True, exist_ok=True)

        if call.tool == "read_file":
            result = self._exec_read_file(
                str(call.arguments["path"]),
                start_line=call.arguments.get("start_line"),
                end_line=call.arguments.get("end_line"),
            )
        elif call.tool == "list_files":
            result = self._exec_list_files(str(call.arguments.get("path", ".")))
        elif call.tool == "search_code":
            result = self._exec_search_code(
                str(call.arguments["query"]),
                rel_path=str(call.arguments.get("path", ".")),
                max_results=int(call.arguments.get("max_results", 20)),
            )
        elif call.tool == "write_file":
            result = self._exec_write_file(
                str(call.arguments["path"]),
                str(call.arguments["content"]),
            )
        elif call.tool == "edit_file":
            result = self._exec_edit_file(
                str(call.arguments["path"]),
                str(call.arguments["old_text"]),
                str(call.arguments["new_text"]),
            )
        elif call.tool == "run_command":
            result = self._exec_run_command(str(call.arguments["command"]))
        elif call.tool == "finish":
            result = ExecutionResult(
                tool="finish",
                success=True,
                output=str(call.arguments["summary"]).strip(),
            )
        else:
            result = ExecutionResult(
                tool=call.tool,
                success=False,
                error=f"Unsupported tool: {call.tool}",
            )

        if self.audit_logger is not None:
            self.audit_logger.record(
                event_type="tool_executed",
                phase="execution",
                payload={
                    "tool": call.tool,
                    "arguments": (
                        {"path": call.arguments.get("path")}
                        if call.tool in ("write_file", "edit_file")
                        else call.arguments
                    ),
                    "success": result.success,
                    "exit_code": result.exit_code,
                    "modified_file": result.modified_file,
                    "error": result.error,
                    "truncated": result.truncated,
                },
            )
        return result

    def _exec_read_file(
        self,
        rel_path: str,
        start_line: int | None = None,
        end_line: int | None = None,
    ) -> ExecutionResult:
        try:
            target = self._resolve_workspace_path(rel_path)
            if not target.exists() or not target.is_file():
                return ExecutionResult(
                    tool="read_file",
                    success=False,
                    error=(
                        f"File not found: {rel_path}. "
                        "It does not exist yet — use write_file to create it, "
                        "or search_code/list_files to locate existing files."
                    ),
                )
            raw_bytes = target.read_bytes()
            if start_line is None and end_line is None:
                text, truncated = self._truncate(raw_bytes)
                return ExecutionResult(
                    tool="read_file",
                    success=True,
                    output=text,
                    truncated=truncated,
                )

            full_text = raw_bytes.decode("utf-8", errors="replace")
            lines = full_text.splitlines()
            total_lines = len(lines)
            s_idx = (start_line or 1) - 1
            e_idx = min(end_line if end_line is not None else total_lines, total_lines)
            if s_idx >= total_lines and total_lines > 0:
                return ExecutionResult(
                    tool="read_file",
                    success=False,
                    error=f"start_line {start_line} exceeds total lines ({total_lines}) in {rel_path}",
                )
            selected = [
                f"{line_no}: {lines[line_no - 1]}"
                for line_no in range(s_idx + 1, e_idx + 1)
            ]
            header = f"[{rel_path} lines {s_idx + 1}-{e_idx} of {total_lines}]\n"
            sliced_bytes = (header + "\n".join(selected)).encode("utf-8")
            text, truncated = self._truncate(sliced_bytes)
            return ExecutionResult(
                tool="read_file",
                success=True,
                output=text,
                truncated=truncated,
            )
        except ExecutionError as exc:
            return ExecutionResult(tool="read_file", success=False, error=str(exc))

    def _exec_list_files(self, rel_path: str) -> ExecutionResult:
        try:
            target = self._resolve_workspace_path(rel_path)
            if not target.exists() or not target.is_dir():
                return ExecutionResult(
                    tool="list_files",
                    success=False,
                    error=f"Directory not found: {rel_path}",
                )
            entries = sorted(
                str(p.relative_to(self.workspace))
                for p in target.iterdir()
                if p.name != ".git"
            )
            return ExecutionResult(
                tool="list_files",
                success=True,
                output="\n".join(entries),
            )
        except ExecutionError as exc:
            return ExecutionResult(tool="list_files", success=False, error=str(exc))

    def _exec_search_code(
        self,
        query: str,
        rel_path: str = ".",
        max_results: int = 20,
    ) -> ExecutionResult:
        try:
            target = self._resolve_workspace_path(rel_path)
            if not target.exists():
                return ExecutionResult(
                    tool="search_code",
                    success=False,
                    error=f"Path not found: {rel_path}",
                )
            hits = search_workspace(
                workspace=self.workspace,
                query=query,
                rel_path=rel_path,
                max_results=max_results,
            )
            if not hits:
                return ExecutionResult(
                    tool="search_code",
                    success=True,
                    output=f"No matches for '{query}' under '{rel_path}'.",
                )
            text, truncated = self._truncate("\n".join(hits).encode("utf-8"))
            return ExecutionResult(
                tool="search_code",
                success=True,
                output=text,
                truncated=truncated,
            )
        except ExecutionError as exc:
            return ExecutionResult(tool="search_code", success=False, error=str(exc))

    def _exec_write_file(self, rel_path: str, content: str) -> ExecutionResult:
        try:
            target = self._resolve_workspace_path(rel_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            rel_normalized = str(target.relative_to(self.workspace))
            return ExecutionResult(
                tool="write_file",
                success=True,
                output=f"Wrote {len(content)} bytes to {rel_normalized}",
                modified_file=rel_normalized,
            )
        except ExecutionError as exc:
            return ExecutionResult(tool="write_file", success=False, error=str(exc))

    def _exec_edit_file(self, rel_path: str, old_text: str, new_text: str) -> ExecutionResult:
        try:
            target = self._resolve_workspace_path(rel_path)
            if not target.exists() or not target.is_file():
                return ExecutionResult(
                    tool="edit_file",
                    success=False,
                    error=(
                        f"File not found: {rel_path}. "
                        "It does not exist yet — use write_file to create it."
                    ),
                )
            original = target.read_text(encoding="utf-8")
            count = original.count(old_text)
            if count == 0:
                return ExecutionResult(
                    tool="edit_file",
                    success=False,
                    error=f"old_text not found in {rel_path}. Read the relevant line range first.",
                )
            if count > 1:
                return ExecutionResult(
                    tool="edit_file",
                    success=False,
                    error=(
                        f"old_text matched {count} locations in {rel_path}; "
                        "include more surrounding context to make it unique."
                    ),
                )
            updated = original.replace(old_text, new_text, 1)
            target.write_text(updated, encoding="utf-8")
            rel_normalized = str(target.relative_to(self.workspace))
            return ExecutionResult(
                tool="edit_file",
                success=True,
                output=f"Edited {rel_normalized} (replaced {len(old_text)} chars with {len(new_text)} chars)",
                modified_file=rel_normalized,
            )
        except ExecutionError as exc:
            return ExecutionResult(tool="edit_file", success=False, error=str(exc))

    def _exec_run_command(self, command: str) -> ExecutionResult:
        try:
            argv = self.validator.validate_command_string(command)
        except ValidationError as exc:
            return ExecutionResult(tool="run_command", success=False, error=str(exc))

        try:
            proc = subprocess.run(
                argv,
                shell=False,
                cwd=self.workspace,
                capture_output=True,
                stdin=subprocess.DEVNULL,
                timeout=self.command_timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return ExecutionResult(
                tool="run_command",
                success=False,
                error=f"Command timed out after {self.command_timeout_seconds}s.",
            )
        except OSError as exc:
            return ExecutionResult(
                tool="run_command",
                success=False,
                error=f"Failed to run command '{argv[0]}': {exc}",
            )

        combined = proc.stdout + (b"\n" + proc.stderr if proc.stderr else b"")
        output, truncated = self._truncate(combined)
        return ExecutionResult(
            tool="run_command",
            success=(proc.returncode == 0),
            output=output.strip(),
            error=None if proc.returncode == 0 else f"Command exited with code {proc.returncode}",
            exit_code=proc.returncode,
            truncated=truncated,
        )
