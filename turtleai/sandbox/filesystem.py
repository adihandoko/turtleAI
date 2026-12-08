"""Workspace filesystem boundary enforcement (Phase 5)."""

from __future__ import annotations

from pathlib import Path

FORBIDDEN_PATH_SEGMENTS = (
    ".ssh",
    ".gnupg",
    ".aws",
    ".kube",
    "docker.sock",
    "podman.sock",
)


class FilesystemSecurityError(Exception):
    """Raised when a file operation attempts to cross workspace or security boundaries."""


class FilesystemGuard:
    """Restricts file reads and writes strictly inside the configured workspace."""

    def __init__(self, workspace: str | Path) -> None:
        self.workspace = Path(workspace).resolve()

    def validate_workspace_root(self) -> Path:
        """Ensure the workspace root itself is not a sensitive host directory."""
        if self.workspace == Path("/"):
            raise FilesystemSecurityError("Workspace root cannot be '/'.")
        home = Path.home().resolve()
        if self.workspace == home:
            raise FilesystemSecurityError("Workspace root cannot be the entire host home directory.")
        for seg in FORBIDDEN_PATH_SEGMENTS:
            if seg in self.workspace.parts:
                raise FilesystemSecurityError(f"Workspace path contains forbidden segment '{seg}'.")
        return self.workspace

    def resolve_safe_path(self, rel_path: str | Path) -> Path:
        """Resolve a relative path and guarantee it remains strictly inside workspace."""
        self.validate_workspace_root()
        candidate = Path(rel_path)
        if candidate.is_absolute():
            raise FilesystemSecurityError(f"Absolute paths are forbidden: '{rel_path}'")

        for part in candidate.parts:
            if part in FORBIDDEN_PATH_SEGMENTS:
                raise FilesystemSecurityError(f"Access to sensitive path segment '{part}' is forbidden.")

        # Check intermediate symlinks as well as final resolved destination
        joined = self.workspace / candidate
        resolved = joined.resolve()
        if not resolved.is_relative_to(self.workspace):
            raise FilesystemSecurityError(
                f"Path '{rel_path}' escapes workspace boundary '{self.workspace}'."
            )
        return resolved
