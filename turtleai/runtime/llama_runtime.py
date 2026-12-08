"""Local llama.cpp CPU inference runtime and offline verification (Phase 2)."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path

from pydantic import BaseModel, Field

from turtleai.config import ModelConfig
from turtleai.logging_setup import AuditLogger
from turtleai.runtime.model_manager import (
    ModelError,
    ModelManager,
    OfflineVerificationError,
    ensure_local_path,
)

# Cloud / proxy variables stripped from inference subprocess environment.
FORBIDDEN_ENV_KEYS = (
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "ANTHROPIC_API_KEY",
    "CLAUDE_API_KEY",
    "HUGGING_FACE_HUB_TOKEN",
    "HF_TOKEN",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)


class InferenceError(Exception):
    """Raised when local llama.cpp inference fails."""


class InferenceTimeoutError(InferenceError):
    """Raised when local inference exceeds the configured timeout."""


class ParallelInferenceError(InferenceError):
    """Raised if concurrent inference is attempted (forbidden by TurtleAI rules)."""


class OfflineReadinessReport(BaseModel):
    """Result of startup offline readiness verification."""

    ready: bool
    binary_path: str | None = None
    binary_ok: bool = False
    model_path: str
    model_ok: bool = False
    model_size_bytes: int | None = None
    gguf_version: int | None = None
    errors: list[str] = Field(default_factory=list)


class InferenceResult(BaseModel):
    """Structured output of a single local inference call."""

    prompt: str
    text: str
    model_name: str
    threads_used: int
    duration_seconds: float
    exit_code: int
    truncated: bool = False


def extract_response_text(raw_output: str, prompt: str) -> str:
    """Strip llama-cli interactive banner/footer while preserving plain outputs."""
    text = raw_output.replace("\r\n", "\n").strip()
    marker = f"> {prompt.strip()}"
    if "Loading model..." in text and marker in text:
        text = text.split(marker, 1)[1]
    if text.endswith("Exiting..."):
        text = text[: -len("Exiting...")]
    return text.strip()


class LlamaRuntime:
    """Runs single-stream, CPU-only local inference via llama.cpp."""

    _global_inference_lock = threading.Lock()

    def __init__(
        self,
        config: ModelConfig,
        max_output_bytes: int = 65536,
        default_timeout_seconds: int = 120,
        audit_logger: AuditLogger | None = None,
    ) -> None:
        self.config = config
        self.max_output_bytes = max_output_bytes
        self.default_timeout_seconds = default_timeout_seconds
        self.audit_logger = audit_logger
        self.model_manager = ModelManager(config)

    def resolve_binary(self) -> Path:
        """Resolve and verify the local llama.cpp binary path without network."""
        raw = self.config.binary_path
        local_candidate = ensure_local_path(raw, label="binary_path")

        resolved: Path | None = None
        if local_candidate.exists() and local_candidate.is_file():
            resolved = local_candidate.resolve()
        else:
            which_hit = shutil.which(raw)
            if which_hit:
                resolved = Path(which_hit).resolve()
            else:
                project_bin = Path("./bin") / local_candidate.name
                if project_bin.exists() and project_bin.is_file():
                    resolved = project_bin.resolve()

        if resolved is None:
            raise OfflineVerificationError(
                f"llama.cpp binary '{raw}' not found locally or in PATH."
            )
        if not os.access(resolved, os.X_OK):
            raise OfflineVerificationError(
                f"llama.cpp binary '{resolved}' is not executable."
            )
        return resolved

    def verify_offline_readiness(self) -> OfflineReadinessReport:
        """Startup verification ensuring runtime and model work strictly offline."""
        errors: list[str] = []
        binary_path: str | None = None
        binary_ok = False
        model_ok = False
        model_size_bytes: int | None = None
        gguf_version: int | None = None

        try:
            resolved_bin = self.resolve_binary()
            binary_path = str(resolved_bin)
            binary_ok = True
        except (OfflineVerificationError, ModelError) as exc:
            errors.append(str(exc))

        try:
            info = self.model_manager.verify_model()
            model_ok = True
            model_size_bytes = info.size_bytes
            gguf_version = info.gguf_version
        except (OfflineVerificationError, ModelError) as exc:
            errors.append(str(exc))

        return OfflineReadinessReport(
            ready=(binary_ok and model_ok and not errors),
            binary_path=binary_path,
            binary_ok=binary_ok,
            model_path=self.config.model_path,
            model_ok=model_ok,
            model_size_bytes=model_size_bytes,
            gguf_version=gguf_version,
            errors=errors,
        )

    def _build_sanitized_env(self, binary_path: Path) -> dict[str, str]:
        """Create a minimal offline subprocess environment without cloud keys or proxies."""
        env = dict(os.environ)
        for key in FORBIDDEN_ENV_KEYS:
            env.pop(key, None)

        env["NO_PROXY"] = "*"
        env["no_proxy"] = "*"
        env["LLAMA_OFFLINE"] = "1"

        bin_dir = str(binary_path.parent)
        existing_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{bin_dir}:{existing_ld}" if existing_ld else bin_dir
        return env

    def build_command(
        self,
        binary_path: Path,
        model_path: Path,
        prompt: str,
        max_tokens: int = 512,
        system_prompt: str | None = None,
        max_cores: int | None = None,
    ) -> tuple[list[str], int]:
        """Construct a safe argv list for CPU-only single-turn llama.cpp inference."""
        threads = self.config.threads
        if max_cores is not None:
            threads = max(1, min(threads, max_cores))

        argv = [
            str(binary_path),
            "-m",
            str(model_path),
            "-t",
            str(threads),
            "-tb",
            str(threads),
            "-c",
            str(self.config.context_size),
            "-b",
            "256",
            "-ub",
            "128",
            "-ngl",
            "0",
            "--poll",
            "0",
            "--poll-batch",
            "0",
            "--no-warmup",
            "--temp",
            str(self.config.temperature),
            "-n",
            str(max_tokens),
            "--offline",
            "--simple-io",
            "--log-disable",
            "--log-colors",
            "off",
            "--no-show-timings",
            "--no-display-prompt",
            "--single-turn",
            "-p",
            prompt,
        ]
        if system_prompt:
            argv.extend(["-sys", system_prompt])
        return argv, threads

    def _run_subprocess_throttled(
        self,
        argv: list[str],
        env: dict[str, str],
        timeout_seconds: int,
        cpu_duty_cycle: float,
    ) -> tuple[int, bytes, bytes]:
        """Run llama.cpp subprocess with optional SIGSTOP/SIGCONT CPU duty-cycle pacing."""
        if cpu_duty_cycle >= 0.99:
            proc = subprocess.run(
                argv,
                shell=False,
                capture_output=True,
                stdin=subprocess.DEVNULL,
                timeout=timeout_seconds,
                env=env,
                check=False,
            )
            return proc.returncode, proc.stdout, proc.stderr

        proc = subprocess.Popen(
            argv,
            shell=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        stdout_chunks: list[bytes] = []
        stderr_chunks: list[bytes] = []

        def _drain(stream: object, bucket: list[bytes]) -> None:
            if stream is not None:
                data = stream.read()  # type: ignore[union-attr]
                if data:
                    bucket.append(data)

        t_out = threading.Thread(target=_drain, args=(proc.stdout, stdout_chunks), daemon=True)
        t_err = threading.Thread(target=_drain, args=(proc.stderr, stderr_chunks), daemon=True)
        t_out.start()
        t_err.start()

        slice_period = 0.20
        run_slice = max(0.02, slice_period * cpu_duty_cycle)
        pause_slice = max(0.02, slice_period - run_slice)
        deadline = time.monotonic() + timeout_seconds
        stopped = False

        try:
            while proc.poll() is None:
                if time.monotonic() >= deadline:
                    if stopped:
                        try:
                            os.kill(proc.pid, signal.SIGCONT)
                        except ProcessLookupError:
                            pass
                        stopped = False
                    proc.kill()
                    proc.wait(timeout=5)
                    raise subprocess.TimeoutExpired(argv, timeout_seconds)

                time.sleep(min(run_slice, max(0.01, deadline - time.monotonic())))
                if proc.poll() is not None:
                    break

                try:
                    os.kill(proc.pid, signal.SIGSTOP)
                    stopped = True
                except ProcessLookupError:
                    break

                time.sleep(min(pause_slice, max(0.01, deadline - time.monotonic())))
                try:
                    os.kill(proc.pid, signal.SIGCONT)
                    stopped = False
                except ProcessLookupError:
                    stopped = False
                    break
        finally:
            if stopped:
                try:
                    os.kill(proc.pid, signal.SIGCONT)
                except ProcessLookupError:
                    pass
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
            t_out.join(timeout=2)
            t_err.join(timeout=2)

        return proc.returncode or 0, b"".join(stdout_chunks), b"".join(stderr_chunks)

    def generate(
        self,
        prompt: str,
        max_tokens: int = 512,
        system_prompt: str | None = None,
        timeout_seconds: int | None = None,
        max_cores: int | None = None,
        cpu_duty_cycle: float = 1.0,
    ) -> InferenceResult:
        """Execute a single synchronous CPU-only local inference call."""
        if not prompt or not prompt.strip():
            raise InferenceError("Prompt cannot be empty.")
        if max_tokens <= 0:
            raise InferenceError("max_tokens must be positive.")

        if not self._global_inference_lock.acquire(blocking=False):
            raise ParallelInferenceError(
                "Parallel inference is forbidden. Wait for active inference to complete."
            )

        try:
            report = self.verify_offline_readiness()
            if not report.ready or report.binary_path is None:
                raise OfflineVerificationError(
                    "Offline readiness check failed: " + "; ".join(report.errors)
                )

            binary_path = Path(report.binary_path)
            model_path = Path(self.config.model_path).resolve()
            argv, threads = self.build_command(
                binary_path=binary_path,
                model_path=model_path,
                prompt=prompt,
                max_tokens=max_tokens,
                system_prompt=system_prompt,
                max_cores=max_cores,
            )
            env = self._build_sanitized_env(binary_path)
            effective_timeout = (
                timeout_seconds
                if timeout_seconds is not None
                else self.default_timeout_seconds
            )

            started = time.monotonic()
            try:
                returncode, raw_stdout, raw_stderr = self._run_subprocess_throttled(
                    argv=argv,
                    env=env,
                    timeout_seconds=effective_timeout,
                    cpu_duty_cycle=cpu_duty_cycle,
                )
            except subprocess.TimeoutExpired as exc:
                raise InferenceTimeoutError(
                    f"Local inference timed out after {effective_timeout}s."
                ) from exc
            except OSError as exc:
                raise InferenceError(f"Failed to launch llama.cpp binary: {exc}") from exc

            duration = time.monotonic() - started

            if returncode != 0:
                stderr_preview = raw_stderr.decode("utf-8", errors="replace").strip()[:500]
                raise InferenceError(
                    f"llama.cpp exited with code {returncode}: {stderr_preview}"
                )

            truncated = False
            if len(raw_stdout) > self.max_output_bytes:
                raw_stdout = raw_stdout[: self.max_output_bytes]
                truncated = True

            output_text = extract_response_text(
                raw_stdout.decode("utf-8", errors="replace"),
                prompt=prompt,
            )

            result = InferenceResult(
                prompt=prompt,
                text=output_text,
                model_name=self.config.model_name,
                threads_used=threads,
                duration_seconds=round(duration, 3),
                exit_code=returncode,
                truncated=truncated,
            )

            if self.audit_logger is not None:
                self.audit_logger.record(
                    event_type="local_inference",
                    phase="inference",
                    payload={
                        "model_name": result.model_name,
                        "threads_used": result.threads_used,
                        "duration_seconds": result.duration_seconds,
                        "output_chars": len(result.text),
                        "truncated": result.truncated,
                    },
                )
            return result
        finally:
            self._global_inference_lock.release()
