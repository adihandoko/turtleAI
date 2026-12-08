"""Structured JSON tool-call parser and validator (Phase 3)."""

from __future__ import annotations

import json
import re
import shlex
from typing import Any, Literal

from pydantic import BaseModel, Field

from turtleai.config import SafetyConfig

ToolName = Literal["read_file", "list_files", "search_code", "write_file", "edit_file", "run_command", "finish"]

FORBIDDEN_SHELL_TOKENS = (";", "&&", "||", "|", "`", "$(", ">", "<", "\n", "\r")


class ValidationError(Exception):
    """Raised when model output is not a valid or safe structured tool call."""


class RestrictedCommandError(ValidationError):
    """Raised when a command is restricted and requires explicit user approval."""


class ToolCall(BaseModel):
    """Validated structured tool call emitted by the local model."""

    tool: ToolName
    arguments: dict[str, Any] = Field(default_factory=dict)
    reasoning: str = ""


def _parse_json_object(raw_text: str) -> dict[str, Any]:
    stripped = raw_text.strip()
    if not stripped:
        raise ValidationError("Model returned empty response instead of JSON tool call.")

    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", stripped)
    candidate = fence.group(1).strip() if fence else stripped

    try:
        parsed = json.loads(candidate)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Scan for valid JSON objects using raw_decode so trailing text, banners,
    # or multiple JSON objects do not fail with "Extra data".
    decoder = json.JSONDecoder()
    found_dicts: list[dict[str, Any]] = []
    pos = 0
    while True:
        idx = candidate.find("{", pos)
        if idx == -1:
            break
        try:
            obj, end_idx = decoder.raw_decode(candidate, idx)
            if isinstance(obj, dict):
                if "tool" in obj:
                    return obj
                found_dicts.append(obj)
            pos = end_idx
        except json.JSONDecodeError:
            pos = idx + 1

    if found_dicts:
        return found_dicts[0]

    raise ValidationError("Model output does not contain a valid JSON object.")


class ActionValidator:
    """Validates JSON tool calls and enforces command & file-scope policies."""

    def __init__(
        self,
        safety_config: SafetyConfig | None = None,
        allowed_files: list[str] | None = None,
    ) -> None:
        self.safety_config = safety_config or SafetyConfig()
        self.allowed_files = [f.strip().lstrip("./") for f in (allowed_files or []) if f.strip()]

    def validate_command_string(self, command: str) -> list[str]:
        """Validate a command string against injection tokens and safety policy."""
        cleaned = command.strip()
        if not cleaned:
            raise ValidationError("Command cannot be empty.")

        for token in FORBIDDEN_SHELL_TOKENS:
            if token in cleaned:
                raise ValidationError(
                    f"Shell operator '{token}' is forbidden in autonomous commands."
                )

        try:
            argv = shlex.split(cleaned)
        except ValueError as exc:
            raise ValidationError(f"Malformed command syntax: {exc}") from exc

        if not argv:
            raise ValidationError("Command produced empty argument list.")

        # Check restricted prefixes first (e.g., 'git push', 'rm', 'sudo')
        lowered_cmd = " ".join(argv).lower()
        for restricted in self.safety_config.restricted_commands:
            r_norm = restricted.strip().lower()
            if lowered_cmd == r_norm or lowered_cmd.startswith(r_norm + " "):
                raise RestrictedCommandError(
                    f"Restricted command '{restricted}' requires explicit approval."
                )

        # Check allowlist prefixes (e.g., 'pytest', 'git status', 'ls')
        for allowed in self.safety_config.allowed_commands:
            a_norm = allowed.strip().lower()
            if lowered_cmd == a_norm or lowered_cmd.startswith(a_norm + " "):
                return argv

        raise ValidationError(
            f"Command '{argv[0]}' is not in allowed_commands policy."
        )

    def _validate_write_scope(self, rel_path: str) -> None:
        if not self.allowed_files:
            return
        normalized = rel_path.strip().lstrip("./")
        permitted = any(
            normalized == allowed or (allowed.endswith("/") and normalized.startswith(allowed))
            for allowed in self.allowed_files
        )
        if not permitted:
            raise ValidationError(
                f"Write to '{normalized}' is outside instruction allowed_files: {self.allowed_files}"
            )

    def validate(self, raw_model_output: str) -> ToolCall:
        """Parse and strictly validate a JSON tool call from model output."""
        data = _parse_json_object(raw_model_output)
        try:
            call = ToolCall.model_validate(data)
        except Exception as exc:
            raise ValidationError(f"Tool call schema validation failed: {exc}") from exc

        args = call.arguments
        if call.tool == "read_file":
            if not isinstance(args.get("path"), str) or not args["path"].strip():
                raise ValidationError("read_file requires a non-empty string 'path'.")
            start_line = args.get("start_line")
            end_line = args.get("end_line")
            if start_line is not None:
                if isinstance(start_line, bool) or not isinstance(start_line, int) or start_line < 1:
                    raise ValidationError("read_file 'start_line' must be an integer >= 1.")
            if end_line is not None:
                if isinstance(end_line, bool) or not isinstance(end_line, int) or end_line < 1:
                    raise ValidationError("read_file 'end_line' must be an integer >= 1.")
            if start_line is not None and end_line is not None and end_line < start_line:
                raise ValidationError("read_file 'end_line' must be >= 'start_line'.")
        elif call.tool == "list_files":
            if "path" in args and not isinstance(args["path"], str):
                raise ValidationError("list_files 'path' must be a string.")
        elif call.tool == "search_code":
            if not isinstance(args.get("query"), str) or not args["query"].strip():
                raise ValidationError("search_code requires a non-empty string 'query'.")
            if "path" in args and not isinstance(args["path"], str):
                raise ValidationError("search_code 'path' must be a string.")
            if "max_results" in args:
                mr = args["max_results"]
                if isinstance(mr, bool) or not isinstance(mr, int) or mr < 1 or mr > 50:
                    raise ValidationError("search_code 'max_results' must be an integer between 1 and 50.")
        elif call.tool == "write_file":
            if not isinstance(args.get("path"), str) or not args["path"].strip():
                raise ValidationError("write_file requires a non-empty string 'path'.")
            if not isinstance(args.get("content"), str):
                raise ValidationError("write_file requires a string 'content'.")
            self._validate_write_scope(args["path"])
        elif call.tool == "edit_file":
            if not isinstance(args.get("path"), str) or not args["path"].strip():
                raise ValidationError("edit_file requires a non-empty string 'path'.")
            if not isinstance(args.get("old_text"), str) or not args["old_text"]:
                raise ValidationError("edit_file requires a non-empty string 'old_text'.")
            if not isinstance(args.get("new_text"), str):
                raise ValidationError("edit_file requires a string 'new_text'.")
            self._validate_write_scope(args["path"])
        elif call.tool == "run_command":
            if not isinstance(args.get("command"), str) or not args["command"].strip():
                raise ValidationError("run_command requires a non-empty string 'command'.")
            self.validate_command_string(args["command"])
        elif call.tool == "finish":
            if not isinstance(args.get("summary"), str) or not args["summary"].strip():
                raise ValidationError("finish requires a non-empty string 'summary'.")

        return call
