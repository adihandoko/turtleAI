"""Rootless, network-isolated Podman sandbox runner (Phase 5)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from pydantic import BaseModel

from turtleai.config import SandboxConfig
from turtleai.sandbox.filesystem import FilesystemGuard, FilesystemSecurityError

FORBIDDEN_MOUNTS = (
    "/var/run/docker.sock",
    "/run/docker.sock",
    "/run/podman/podman.sock",
    ".ssh",
    ".gnupg",
    ".aws",
)


class SandboxSecurityError(Exception):
    """Raised when a sandbox invocation violates offline or isolation guarantees."""


class SandboxResult(BaseModel):
    """Structured result of running a command inside the Podman sandbox."""

    command: list[str]
    podman_argv: list[str]
    exit_code: int
    stdout: str = ""
    stderr: str = ""
    truncated: bool = False


class PodmanSandbox:
    """Executes commands in a --network=none non-privileged Podman container."""

    def __init__(
        self,
        config: SandboxConfig,
        workspace: str | Path | None = None,
        max_cores: int = 1,
        memory_limit: str = "2g",
        timeout_seconds: int = 120,
        max_output_bytes: int = 65536,
        podman_binary: str = "podman",
    ) -> None:
        self.config = config
        self.workspace = Path(workspace if workspace is not None else config.workspace_dir).resolve()
        self.guard = FilesystemGuard(self.workspace)
        self.max_cores = max(1, max_cores)
        self.memory_limit = memory_limit
        self.timeout_seconds = timeout_seconds
        self.max_output_bytes = max_output_bytes
        self.podman_binary = podman_binary

    def _validate_security_invariants(self) -> None:
        if self.config.network != "none":
            raise SandboxSecurityError("Podman sandbox must enforce --network=none.")
        if self.config.privileged:
            raise SandboxSecurityError("Privileged containers are strictly forbidden.")
        try:
            self.guard.validate_workspace_root()
        except FilesystemSecurityError as exc:
            raise SandboxSecurityError(str(exc)) from exc

        ws_str = str(self.workspace)
        for bad in FORBIDDEN_MOUNTS:
            if bad in ws_str:
                raise SandboxSecurityError(f"Forbidden host path in workspace mount: '{bad}'")

    def build_podman_command(self, inner_argv: list[str]) -> list[str]:
        """Construct hardened rootless Podman argv with strict offline & privilege isolation."""
        self._validate_security_invariants()
        if not inner_argv:
            raise SandboxSecurityError("Inner command argv cannot be empty.")

        return [
            self.podman_binary,
            "run",
            "--rm",
            "--network=none",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges:true",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=256m",
            "--pids-limit=128",
            f"--cpus={self.max_cores}",
            f"--memory={self.memory_limit}",
            "--workdir",
            "/workspace",
            "-v",
            f"{self.workspace}:/workspace:Z",
            "-e",
            "HOME=/tmp",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "NO_PROXY=*",
            self.config.image,
            *inner_argv,
        ]

    def is_available(self) -> bool:
        """Check whether the podman binary exists locally."""
        return shutil.which(self.podman_binary) is not None

    def run_command(self, inner_argv: list[str]) -> SandboxResult:
        """Execute `inner_argv` inside an isolated offline Podman container."""
        podman_argv = self.build_podman_command(inner_argv)
        if not self.is_available() and not Path(self.podman_binary).exists():
            raise SandboxSecurityError(f"Podman binary '{self.podman_binary}' not found locally.")

        # Minimal host env passed to podman CLI itself (no host secrets inherited by container)
        clean_env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "HOME": str(Path.home()),
            "XDG_RUNTIME_DIR": f"/run/user/{Path.home().stat().st_uid}",
        }

        try:
            proc = subprocess.run(
                podman_argv,
                shell=False,
                capture_output=True,
                stdin=subprocess.DEVNULL,
                timeout=self.timeout_seconds,
                env=clean_env,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise SandboxSecurityError(
                f"Sandboxed command timed out after {self.timeout_seconds}s."
            ) from exc

        raw_out = proc.stdout
        raw_err = proc.stderr
        truncated = len(raw_out) > self.max_output_bytes or len(raw_err) > self.max_output_bytes
        return SandboxResult(
            command=inner_argv,
            podman_argv=podman_argv,
            exit_code=proc.returncode,
            stdout=raw_out[: self.max_output_bytes].decode("utf-8", errors="replace"),
            stderr=raw_err[: self.max_output_bytes].decode("utf-8", errors="replace"),
            truncated=truncated,
        )
