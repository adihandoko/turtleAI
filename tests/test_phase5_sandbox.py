"""Unit tests for Phase 5: Podman sandbox, filesystem isolation, and command safety policy."""

from __future__ import annotations

import stat
from pathlib import Path

import pytest

from turtleai.agent.safety import CommandSafetyPolicy
from turtleai.config import SandboxConfig
from turtleai.sandbox.filesystem import FilesystemGuard, FilesystemSecurityError
from turtleai.sandbox.podman import PodmanSandbox, SandboxSecurityError


def test_filesystem_guard_blocks_traversal_symlinks_and_sensitive_paths(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("secret", encoding="utf-8")
    link = ws / "escape_link"
    link.symlink_to(outside)

    guard = FilesystemGuard(ws)

    # Valid path inside workspace
    safe = guard.resolve_safe_path("src/app.py")
    assert safe == (ws / "src" / "app.py").resolve()

    # Absolute path rejected
    with pytest.raises(FilesystemSecurityError, match="Absolute paths"):
        guard.resolve_safe_path("/etc/passwd")

    # Traversal rejected
    with pytest.raises(FilesystemSecurityError, match="escapes workspace"):
        guard.resolve_safe_path("../secret.txt")

    # Symlink escaping workspace rejected
    with pytest.raises(FilesystemSecurityError, match="escapes workspace"):
        guard.resolve_safe_path("escape_link")

    # Sensitive segment rejected
    with pytest.raises(FilesystemSecurityError, match="sensitive path segment"):
        guard.resolve_safe_path(".ssh/id_rsa")


def test_command_safety_policy_allow_restrict_approve_and_deny() -> None:
    policy = CommandSafetyPolicy()

    assert policy.check("pytest -q").decision == "allow"
    assert policy.check("git status").decision == "allow"
    assert policy.check("rm -rf build").decision == "require_approval"
    assert policy.check("git push origin main").decision == "require_approval"
    assert policy.check("rm temp.txt", approval_callback=lambda _: True).decision == "allow"
    assert policy.check("ls && rm -rf /").decision == "deny"
    assert policy.check("curl https://example.com").decision == "deny"
    assert policy.is_destructive("rm -rf foo") is True
    assert policy.is_destructive("pytest") is False


def test_podman_sandbox_builds_hardened_offline_command_and_runs_mock(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    cfg = SandboxConfig(workspace_dir=str(ws))

    fake_podman = tmp_path / "fake-podman"
    fake_podman.write_text(
        "#!/usr/bin/python3\nimport sys\nprint(' '.join(sys.argv[1:]))\n",
        encoding="utf-8",
    )
    fake_podman.chmod(fake_podman.stat().st_mode | stat.S_IXUSR)

    sandbox = PodmanSandbox(
        config=cfg,
        workspace=ws,
        max_cores=1,
        podman_binary=str(fake_podman),
    )
    argv = sandbox.build_podman_command(["pytest", "-q"])

    assert "--network=none" in argv
    assert "--cap-drop=ALL" in argv
    assert "--security-opt=no-new-privileges:true" in argv
    assert "--read-only" in argv
    assert "--privileged" not in argv
    assert "--cpus=1" in argv
    assert all("docker.sock" not in a and "podman.sock" not in a for a in argv)

    res = sandbox.run_command(["pytest", "-q"])
    assert res.exit_code == 0
    assert "--network=none" in res.stdout


def test_podman_sandbox_rejects_home_root_mount() -> None:
    cfg = SandboxConfig(workspace_dir=str(Path.home()))
    sandbox = PodmanSandbox(config=cfg, workspace=Path.home())
    with pytest.raises(SandboxSecurityError, match="home directory"):
        sandbox.build_podman_command(["ls"])
