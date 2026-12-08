"""Command safety policy, approval gate, and destructive command classification (Phase 5)."""

from __future__ import annotations

import shlex
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel

from turtleai.config import SafetyConfig

FORBIDDEN_SHELL_TOKENS = (";", "&&", "||", "|", "`", "$(", ">", "<", "\n", "\r")

DESTRUCTIVE_PREFIXES = (
    "rm",
    "sudo",
    "chmod",
    "chown",
    "dnf",
    "yum",
    "pip",
    "git push",
    "git reset --hard",
    "git clean",
    "dropdb",
    "psql",
    "alembic",
    "mkfs",
    "dd",
)

PolicyDecision = Literal["allow", "require_approval", "deny"]


class CommandCheckResult(BaseModel):
    """Structured result of evaluating a command against CommandSafetyPolicy."""

    command: str
    argv: list[str]
    decision: PolicyDecision
    is_destructive: bool
    reason: str


class CommandSafetyPolicy:
    """Enforces allowed/restricted command policies and explicit approval gates."""

    def __init__(self, config: SafetyConfig | None = None) -> None:
        self.config = config or SafetyConfig()

    def is_destructive(self, command: str) -> bool:
        """Return True if a command is classified as destructive or system-modifying."""
        lowered = " ".join(command.strip().split()).lower()
        for prefix in DESTRUCTIVE_PREFIXES:
            if lowered == prefix or lowered.startswith(prefix + " "):
                return True
        for restricted in self.config.restricted_commands:
            r_norm = restricted.strip().lower()
            if lowered == r_norm or lowered.startswith(r_norm + " "):
                return True
        return False

    def check(
        self,
        command: str,
        approval_callback: Callable[[str], bool] | None = None,
    ) -> CommandCheckResult:
        """Evaluate a command string and return allow, require_approval, or deny."""
        cleaned = command.strip()
        if not cleaned:
            return CommandCheckResult(
                command=command,
                argv=[],
                decision="deny",
                is_destructive=False,
                reason="Command cannot be empty.",
            )

        for token in FORBIDDEN_SHELL_TOKENS:
            if token in cleaned:
                return CommandCheckResult(
                    command=command,
                    argv=[],
                    decision="deny",
                    is_destructive=True,
                    reason=f"Shell operator '{token}' is forbidden.",
                )

        try:
            argv = shlex.split(cleaned)
        except ValueError as exc:
            return CommandCheckResult(
                command=command,
                argv=[],
                decision="deny",
                is_destructive=False,
                reason=f"Malformed command syntax: {exc}",
            )

        lowered_cmd = " ".join(argv).lower()
        destructive = self.is_destructive(lowered_cmd)

        for restricted in self.config.restricted_commands:
            r_norm = restricted.strip().lower()
            if lowered_cmd == r_norm or lowered_cmd.startswith(r_norm + " "):
                if not self.config.require_approval_for_restricted:
                    return CommandCheckResult(
                        command=command,
                        argv=argv,
                        decision="allow",
                        is_destructive=True,
                        reason=f"Restricted command '{restricted}' allowed by config override.",
                    )
                if approval_callback is not None and approval_callback(cleaned):
                    return CommandCheckResult(
                        command=command,
                        argv=argv,
                        decision="allow",
                        is_destructive=True,
                        reason=f"Restricted command '{restricted}' explicitly approved.",
                    )
                return CommandCheckResult(
                    command=command,
                    argv=argv,
                    decision="require_approval",
                    is_destructive=True,
                    reason=f"Restricted command '{restricted}' requires explicit user approval.",
                )

        for allowed in self.config.allowed_commands:
            a_norm = allowed.strip().lower()
            if lowered_cmd == a_norm or lowered_cmd.startswith(a_norm + " "):
                return CommandCheckResult(
                    command=command,
                    argv=argv,
                    decision="allow",
                    is_destructive=destructive,
                    reason=f"Allowed by policy prefix '{allowed}'.",
                )

        return CommandCheckResult(
            command=command,
            argv=argv,
            decision="deny",
            is_destructive=destructive,
            reason=f"Command '{argv[0]}' is not in allowed_commands.",
        )
