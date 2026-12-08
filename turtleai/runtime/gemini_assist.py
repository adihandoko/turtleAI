"""Opt-in Gemini Assist client for planning and stuck-task escalation (disabled by default)."""

from __future__ import annotations

import inspect
import json
import logging
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from turtleai.config import AssistConfig
from turtleai.logging_setup import AuditLogger

logger = logging.getLogger("turtleai")


class GeminiAssistError(Exception):
    """Raised when opt-in Gemini assist is misconfigured or fails."""


TransportFn = Callable[[str, dict[str, Any], int], dict[str, Any]]
SubprocessRunnerFn = Callable[..., tuple[int, str, str]]


def _default_subprocess_runner(
    argv: list[str],
    timeout_seconds: int,
    cwd: str | Path | None = None,
) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            argv,
            shell=False,
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            stdin=subprocess.DEVNULL,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise GeminiAssistError(
            f"Antigravity CLI ({argv[0]}) timed out after {timeout_seconds}s."
        ) from exc
    except OSError as exc:
        raise GeminiAssistError(f"Failed to invoke Antigravity CLI '{argv[0]}': {exc}") from exc
    return proc.returncode, proc.stdout, proc.stderr


def _default_http_post(url: str, body: dict[str, Any], timeout_seconds: int) -> dict[str, Any]:
    encoded = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url=url,
        data=encoded,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise GeminiAssistError(f"Gemini API HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise GeminiAssistError(f"Gemini API request failed: {exc}") from exc


class GeminiAssistClient:
    """Calls Gemini REST API only when explicitly opted in via config or `--assist gemini`."""

    def __init__(
        self,
        config: AssistConfig,
        audit_logger: AuditLogger | None = None,
        transport: TransportFn | None = None,
        subprocess_runner: SubprocessRunnerFn | None = None,
        emit_fn: Callable[[str], None] | None = None,
    ) -> None:
        self.config = config
        self.audit_logger = audit_logger
        self.transport = transport or _default_http_post
        self.subprocess_runner = subprocess_runner or _default_subprocess_runner
        self.emit_fn = emit_fn

    def _emit(self, message: str, level: str = "info") -> None:
        log_fn = getattr(logger, level, logger.info)
        log_fn(message)
        if self.emit_fn is not None:
            self.emit_fn(message)

    @property
    def is_active(self) -> bool:
        return self.config.enabled and self.config.provider in ("gemini", "antigravity")

    @property
    def provider_label(self) -> str:
        if self.config.provider == "antigravity":
            model_suffix = f" ({self.config.agy_model})" if self.config.agy_model.strip() else ""
            return f"Antigravity CLI{model_suffix}"
        return f"Gemini ({self.config.gemini_model})"

    def _invoke_subprocess(
        self,
        argv: list[str],
        timeout_seconds: int,
        cwd: Path | None = None,
    ) -> tuple[int, str, str]:
        sig = inspect.signature(self.subprocess_runner)
        if "cwd" in sig.parameters or len(sig.parameters) >= 3:
            return self.subprocess_runner(argv, timeout_seconds, cwd=cwd)
        return self.subprocess_runner(argv, timeout_seconds)

    def _ask_antigravity(
        self,
        prompt: str,
        reason: str,
        workspace: str | Path | None = None,
        read_only_plan: bool = False,
    ) -> str:
        binary = self.config.agy_binary.strip() or "agy"
        resolved = shutil.which(binary)
        if resolved is None and self.subprocess_runner is _default_subprocess_runner:
            raise GeminiAssistError(
                f"Antigravity CLI '{binary}' not found in PATH."
            )

        resolved_ws = Path(workspace).resolve() if workspace is not None else None
        argv = [
            resolved or binary,
            "--print",
            prompt,
            "--output-format",
            "text",
            "--disable-slash-commands",
            "--effort",
            self.config.agy_effort,
            "--print-timeout",
            f"{self.config.timeout_seconds}s",
        ]
        # Note: Do not pass `--mode plan` with `--print`, as agy print+plan
        # can return empty stdout while waiting for interactive plan approval.
        # Read-only behavior is enforced by the prompt instead.
        if resolved_ws is not None:
            argv.extend(["--add-dir", str(resolved_ws)])
        if self.config.agy_model.strip():
            argv.extend(["--model", self.config.agy_model.strip()])

        mode_label = " read_only=true" if read_only_plan else ""
        ws_label = f" ws={resolved_ws.name}" if resolved_ws is not None else ""
        self._emit(
            f"[assist:antigravity] call reason={reason} "
            f"model={self.config.agy_model.strip() or 'default'} "
            f"effort={self.config.agy_effort}{mode_label}{ws_label} input_chars={len(prompt)}"
        )
        started = time.monotonic()
        try:
            returncode, stdout, stderr = self._invoke_subprocess(
                argv, self.config.timeout_seconds + 15, cwd=resolved_ws
            )
        except GeminiAssistError as exc:
            self._emit(
                f"[assist:antigravity] error reason={reason} "
                f"duration={time.monotonic() - started:.2f}s detail={exc}",
                level="warning",
            )
            raise
        duration = time.monotonic() - started
        if returncode != 0:
            detail = (stderr or stdout).strip()[:300]
            self._emit(
                f"[assist:antigravity] error reason={reason} "
                f"duration={duration:.2f}s exit_code={returncode} detail={detail}",
                level="warning",
            )
            raise GeminiAssistError(
                f"Antigravity CLI exited with code {returncode}: {detail}"
            )
        text = stdout.strip()
        if not text:
            self._emit(
                f"[assist:antigravity] empty response reason={reason} duration={duration:.2f}s",
                level="warning",
            )
            raise GeminiAssistError("Antigravity CLI returned empty text.")

        self._emit(
            f"[assist:antigravity] ok reason={reason} "
            f"duration={duration:.2f}s output_chars={len(text)}"
        )
        if self.audit_logger is not None:
            self.audit_logger.record(
                event_type="antigravity_assist_call",
                phase="assist",
                payload={
                    "provider": "antigravity",
                    "model": self.config.agy_model.strip() or "default",
                    "effort": self.config.agy_effort,
                    "reason": reason,
                    "input_chars": len(prompt),
                    "output_chars": len(text),
                    "duration_seconds": round(duration, 2),
                },
            )
        return text

    def ask(
        self,
        prompt: str,
        reason: str = "assist",
        workspace: str | Path | None = None,
        read_only_plan: bool = False,
    ) -> str:
        """Send a focused prompt to the configured assist provider and return the response text."""
        if not self.is_active:
            raise GeminiAssistError(
                "Assist is disabled. Enable via config.yaml (assist.enabled: true) "
                "or --assist gemini / --assist antigravity."
            )

        if self.config.provider == "antigravity":
            return self._ask_antigravity(
                prompt,
                reason=reason,
                workspace=workspace,
                read_only_plan=read_only_plan,
            )

        api_key = self.config.api_key.strip() or os.environ.get(self.config.api_key_env, "").strip()
        if not api_key:
            raise GeminiAssistError(
                f"Gemini API key not configured (set assist.api_key in config.yaml or env '{self.config.api_key_env}')."
            )

        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.config.gemini_model}:generateContent?key={api_key}"
        )
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.1},
        }
        self._emit(
            f"[assist:gemini] call reason={reason} "
            f"model={self.config.gemini_model} input_chars={len(prompt)}"
        )
        started = time.monotonic()
        try:
            data = self.transport(url, payload, self.config.timeout_seconds)
        except GeminiAssistError as exc:
            self._emit(
                f"[assist:gemini] error reason={reason} "
                f"duration={time.monotonic() - started:.2f}s detail={exc}",
                level="warning",
            )
            raise
        duration = time.monotonic() - started

        candidates = data.get("candidates") or []
        if not candidates:
            raise GeminiAssistError("Gemini API returned no candidates.")
        parts = (candidates[0].get("content") or {}).get("parts") or []
        text = "".join(str(p.get("text", "")) for p in parts).strip()
        if not text:
            raise GeminiAssistError("Gemini API returned empty text.")

        self._emit(
            f"[assist:gemini] ok reason={reason} "
            f"duration={duration:.2f}s output_chars={len(text)}"
        )
        if self.audit_logger is not None:
            self.audit_logger.record(
                event_type="gemini_assist_call",
                phase="assist",
                payload={
                    "provider": "gemini",
                    "model": self.config.gemini_model,
                    "reason": reason,
                    "input_chars": len(prompt),
                    "output_chars": len(text),
                    "duration_seconds": round(duration, 2),
                },
            )
        return text
