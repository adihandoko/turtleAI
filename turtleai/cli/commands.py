"""TurtleAI CLI interface (`turtle`)."""

from __future__ import annotations

import platform
import shutil
import signal
import sys
from pathlib import Path
from typing import Literal

import click
import yaml

from turtleai import __version__
from turtleai.agent.controller import AgentController
from turtleai.agent.foreman import ForemanPipeline
from turtleai.agent.planner import InstructionParseError
from turtleai.config import ConfigError, TurtleConfig, load_config
from turtleai.logging_setup import (
    APP_LOG_FILENAME,
    AUDIT_LOG_FILENAME,
    AuditLogger,
    read_log_tail,
    setup_logging,
)
from turtleai.hardware.cpu_monitor import clamp_cores
from turtleai.hardware.thermal_monitor import HardwareGuard
from turtleai.runtime.llama_runtime import LlamaRuntime
from turtleai.runtime.model_manager import ModelManager, OfflineVerificationError
from turtleai.state import StateStore


def _handle_sigint(signum: int, frame: object) -> None:
    """Gracefully terminate on Ctrl+C without leaving corrupted output."""
    click.echo("\n[TurtleAI] Interrupted by user (Ctrl+C). Shutting down safely.", err=True)
    raise SystemExit(130)


def _load_or_fail(config_path: str | None) -> TurtleConfig:
    try:
        return load_config(config_path)
    except ConfigError as exc:
        raise click.ClickException(str(exc)) from exc


def _format_metric(value: float | None, suffix: str) -> str:
    if value is None:
        return "unavailable"
    return f"{value:.1f}{suffix}"


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(version=__version__, prog_name="turtle")
@click.option(
    "--config",
    "config_path",
    type=click.Path(dir_okay=False, path_type=str),
    default=None,
    help="Path to config.yaml (defaults to ./config.yaml if present).",
)
@click.pass_context
def cli(ctx: click.Context, config_path: str | None) -> None:
    """TurtleAI - Local Offline Autonomous Coding Agent.

    Think locally. Work steadily.
    """
    ctx.ensure_object(dict)
    ctx.obj["config_path"] = config_path


@cli.command()
@click.argument("instruction_file", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--workspace",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Target workspace directory (defaults to sandbox.workspace_dir in config).",
)
@click.option(
    "--mode",
    type=click.Choice(["eco", "balanced", "rabbit"], case_sensitive=False),
    default=None,
    help="Operating mode override (eco, balanced, or rabbit).",
)
@click.option(
    "--cores",
    type=int,
    default=None,
    help="Override CPU core count (auto-clamped to max_core_percent fail-safe, default 70%).",
)
@click.option(
    "--assist",
    type=click.Choice(["none", "gemini", "antigravity"], case_sensitive=False),
    default=None,
    help="Optional assist escalation: none (strict offline), gemini (API), or antigravity (agy CLI).",
)
@click.option(
    "--no-split",
    is_flag=True,
    default=False,
    help="Disable automatic preflight decomposition for large/multi-file instructions.",
)
@click.pass_context
def run(
    ctx: click.Context,
    instruction_file: Path,
    workspace: Path | None,
    mode: Literal["eco", "balanced", "rabbit"] | None,
    cores: int | None,
    assist: Literal["none", "gemini", "antigravity"] | None,
    no_split: bool,
) -> None:
    """Run TurtleAI on a TXT or Markdown instruction file."""
    config = _load_or_fail(ctx.obj.get("config_path"))
    effective_mode: Literal["eco", "balanced", "rabbit"] = mode.lower() if mode else config.mode  # type: ignore[assignment]
    effective_workspace = workspace if workspace is not None else Path(config.sandbox.workspace_dir)
    if assist is not None:
        assist_lower = assist.lower()
        assist_cfg = config.assist.model_copy(
            update={"enabled": assist_lower in ("gemini", "antigravity"), "provider": assist_lower}
        )
    else:
        assist_cfg = config.assist

    hw_cfg = config.hardware
    model_cfg = config.model
    if cores is not None:
        if cores < 1:
            raise click.ClickException("--cores must be >= 1.")
        safe_cores, was_clamped, cap = clamp_cores(cores, max_core_percent=hw_cfg.max_core_percent)
        if was_clamped:
            click.echo(
                f"[WARN] Requested --cores {cores} exceeds {hw_cfg.max_core_percent:.0f}% fail-safe "
                f"(max {cap}). Clamped to {safe_cores}.",
                err=True,
            )
        core_field = f"{effective_mode}_max_cores"
        hw_cfg = hw_cfg.model_copy(update={core_field: safe_cores})
        model_cfg = model_cfg.model_copy(update={"threads": max(model_cfg.threads, safe_cores)})

    if instruction_file.suffix.lower() not in {".txt", ".md"}:
        raise click.ClickException(
            f"Unsupported instruction format '{instruction_file.suffix}'. Expected .txt or .md."
        )

    logger = setup_logging(config.logging)
    audit = AuditLogger(config.logging.log_dir)
    logger.info(
        "Received run request: instruction=%s workspace=%s mode=%s",
        instruction_file,
        effective_workspace,
        effective_mode,
    )
    audit.record(
        event_type="run_requested",
        phase="cli",
        payload={
            "instruction_file": str(instruction_file),
            "workspace": str(effective_workspace),
            "mode": effective_mode,
        },
    )

    exec_cfg = config.execution.model_copy(
        update={"auto_split": False if no_split else config.execution.auto_split}
    )
    active_config = config.model_copy(
        update={
            "mode": effective_mode,
            "execution": exec_cfg,
            "hardware": hw_cfg,
            "model": model_cfg,
            "assist": assist_cfg,
        }
    )
    controller = AgentController(
        config=active_config,
        audit_logger=audit,
        logger=logger,
        progress_callback=click.echo,
    )
    try:
        report = controller.run(instruction_file=instruction_file, workspace=effective_workspace)
    except (InstructionParseError, OfflineVerificationError) as exc:
        raise click.ClickException(str(exc)) from exc

    click.echo(f"Session : {report.session_id}")
    click.echo(f"Status  : {report.status}")
    click.echo(f"Steps   : {report.iterations}")
    click.echo(f"Modified: {', '.join(report.modified_files) if report.modified_files else 'none'}")
    click.echo(f"Summary : {report.summary}")


@cli.command()
@click.argument("instruction_file", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--workspace",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Target workspace directory (defaults to sandbox.workspace_dir in config).",
)
@click.option(
    "--mode",
    type=click.Choice(["eco", "balanced", "rabbit"], case_sensitive=False),
    default=None,
    help="Operating mode override (eco, balanced, or rabbit).",
)
@click.option(
    "--cores",
    type=int,
    default=None,
    help="Override CPU core count (auto-clamped to max_core_percent fail-safe).",
)
@click.option(
    "--assist",
    type=click.Choice(["gemini", "antigravity"], case_sensitive=False),
    default="antigravity",
    help="Mandor (foreman) provider: antigravity (agy CLI, default) or gemini (API).",
)
@click.option(
    "--review",
    is_flag=True,
    default=False,
    help="Ask Mandor for a brief code review after verification passes (extra 1 assist call).",
)
@click.option(
    "--steps",
    type=int,
    default=1,
    help="Number of sequential deliverables/layers to build in one run (stops on first failure).",
)
@click.pass_context
def build(
    ctx: click.Context,
    instruction_file: Path,
    workspace: Path | None,
    mode: Literal["eco", "balanced", "rabbit"] | None,
    cores: int | None,
    assist: Literal["gemini", "antigravity"],
    review: bool,
    steps: int,
) -> None:
    """Mandor-Tukang mode: Mandor (agy/gemini) designs specs -> local 3B writes files -> auto test."""
    if steps < 1:
        raise click.ClickException("--steps must be >= 1.")
    config = _load_or_fail(ctx.obj.get("config_path"))
    effective_mode: Literal["eco", "balanced", "rabbit"] = mode.lower() if mode else config.mode  # type: ignore[assignment]
    effective_workspace = workspace if workspace is not None else Path(config.sandbox.workspace_dir)
    assist_lower = assist.lower()
    assist_cfg = config.assist.model_copy(
        update={"enabled": True, "provider": assist_lower}
    )

    hw_cfg = config.hardware
    model_cfg = config.model
    if cores is not None:
        if cores < 1:
            raise click.ClickException("--cores must be >= 1.")
        safe_cores, was_clamped, cap = clamp_cores(cores, max_core_percent=hw_cfg.max_core_percent)
        if was_clamped:
            click.echo(
                f"[WARN] Requested --cores {cores} exceeds {hw_cfg.max_core_percent:.0f}% fail-safe "
                f"(max {cap}). Clamped to {safe_cores}.",
                err=True,
            )
        core_field = f"{effective_mode}_max_cores"
        hw_cfg = hw_cfg.model_copy(update={core_field: safe_cores})
        model_cfg = model_cfg.model_copy(update={"threads": max(model_cfg.threads, safe_cores)})

    logger = setup_logging(config.logging)
    audit = AuditLogger(config.logging.log_dir)
    active_config = config.model_copy(
        update={
            "mode": effective_mode,
            "hardware": hw_cfg,
            "model": model_cfg,
            "assist": assist_cfg,
        }
    )
    pipeline = ForemanPipeline(
        config=active_config,
        audit_logger=audit,
        logger=logger,
        progress_callback=click.echo,
    )
    try:
        report = pipeline.run(
            instruction_file=instruction_file,
            workspace=effective_workspace,
            review=review,
            steps=steps,
        )
    except (InstructionParseError, OfflineVerificationError) as exc:
        raise click.ClickException(str(exc)) from exc

    click.echo(f"Session : {report.session_id}")
    click.echo(f"Status  : {report.status}")
    click.echo(f"Steps   : {report.iterations}")
    click.echo(f"Modified: {', '.join(report.modified_files) if report.modified_files else 'none'}")
    click.echo(f"Summary : {report.summary}")
    if report.status != "completed":
        raise SystemExit(1)


@cli.command()
@click.pass_context
def status(ctx: click.Context) -> None:
    """Display current TurtleAI execution and hardware status."""
    config = _load_or_fail(ctx.obj.get("config_path"))
    store = StateStore(config.paths.state_file)
    state = store.load(default_model=config.model.model_name, default_mode=config.mode)
    hw_snap = HardwareGuard(config.hardware, configured_mode=config.mode).evaluate(sample_cpu_interval_s=0.02)

    cpu_val = hw_snap.cpu_usage if hw_snap.cpu_usage is not None else state.cpu_usage
    ram_val = hw_snap.ram_usage if hw_snap.ram_usage is not None else state.ram_usage
    temp_val = hw_snap.temperature_c if hw_snap.temperature_c is not None else state.temperature_c

    click.echo("TurtleAI Status")
    click.echo("---------------")
    click.echo(f"Current task     : {state.current_task}")
    click.echo(f"Current phase    : {state.current_phase}")
    click.echo(f"Current model    : {state.current_model}")
    click.echo(f"Mode             : {hw_snap.active_mode}")
    click.echo(f"CPU usage        : {_format_metric(cpu_val, '%')}")
    click.echo(f"RAM usage        : {_format_metric(ram_val, '%')}")
    click.echo(f"Temperature      : {_format_metric(temp_val, '°C')}")
    click.echo(f"Iteration count  : {state.iteration_count}")
    click.echo(f"Test status      : {state.test_status}")
    click.echo(f"Execution status : {state.execution_status}")
    for warn in hw_snap.warnings:
        click.echo(f"Warning          : {warn}")


@cli.command()
@click.pass_context
def pause(ctx: click.Context) -> None:
    """Request TurtleAI to pause execution safely."""
    config = _load_or_fail(ctx.obj.get("config_path"))
    logger = setup_logging(config.logging)
    audit = AuditLogger(config.logging.log_dir)
    store = StateStore(config.paths.state_file)
    state = store.transition("paused", default_model=config.model.model_name, default_mode=config.mode)
    logger.info("Execution status transitioned to paused.")
    audit.record("control_pause", {"execution_status": state.execution_status}, phase="control")
    click.echo(f"TurtleAI status set to: {state.execution_status}")


@cli.command()
@click.pass_context
def resume(ctx: click.Context) -> None:
    """Request TurtleAI to resume paused execution."""
    config = _load_or_fail(ctx.obj.get("config_path"))
    logger = setup_logging(config.logging)
    audit = AuditLogger(config.logging.log_dir)
    store = StateStore(config.paths.state_file)
    current = store.load(default_model=config.model.model_name, default_mode=config.mode)
    if current.execution_status != "paused":
        raise click.ClickException(
            f"Cannot resume: current execution status is '{current.execution_status}' (expected 'paused')."
        )
    state = store.transition("running", default_model=config.model.model_name, default_mode=config.mode)
    logger.info("Execution status transitioned to running.")
    audit.record("control_resume", {"execution_status": state.execution_status}, phase="control")
    click.echo(f"TurtleAI status set to: {state.execution_status}")


@cli.command()
@click.pass_context
def stop(ctx: click.Context) -> None:
    """Request TurtleAI to stop execution safely."""
    config = _load_or_fail(ctx.obj.get("config_path"))
    logger = setup_logging(config.logging)
    audit = AuditLogger(config.logging.log_dir)
    store = StateStore(config.paths.state_file)
    state = store.transition("stopped", default_model=config.model.model_name, default_mode=config.mode)
    logger.info("Execution status transitioned to stopped.")
    audit.record("control_stop", {"execution_status": state.execution_status}, phase="control")
    click.echo(f"TurtleAI status set to: {state.execution_status}")


@cli.command("config")
@click.option("--validate", is_flag=True, help="Validate configuration and exit without printing full YAML.")
@click.pass_context
def show_config(ctx: click.Context, validate: bool) -> None:
    """Display or validate active TurtleAI configuration."""
    cfg = _load_or_fail(ctx.obj.get("config_path"))
    if validate:
        click.echo("Configuration is valid.")
        return
    dumped = cfg.model_dump()
    if dumped.get("assist", {}).get("api_key"):
        dumped["assist"]["api_key"] = "***"
    rendered = yaml.safe_dump(dumped, sort_keys=False)
    click.echo(rendered.rstrip())


@cli.command()
@click.option("--lines", default=50, show_default=True, type=int, help="Number of trailing lines to show.")
@click.option("--audit", "use_audit", is_flag=True, help="Show structured audit.jsonl instead of turtleai.log.")
@click.pass_context
def logs(ctx: click.Context, lines: int, use_audit: bool) -> None:
    """View TurtleAI application or audit logs."""
    cfg = _load_or_fail(ctx.obj.get("config_path"))
    filename = AUDIT_LOG_FILENAME if use_audit else APP_LOG_FILENAME
    target = Path(cfg.logging.log_dir) / filename
    tail = read_log_tail(target, lines=lines)
    if not tail:
        click.echo(f"No log entries found in {target}.")
        return
    for line in tail:
        click.echo(line)


@cli.command()
@click.pass_context
def doctor(ctx: click.Context) -> None:
    """Run local environment and offline readiness diagnostics."""
    cfg = _load_or_fail(ctx.obj.get("config_path"))

    checks: list[tuple[str, str, str]] = []
    checks.append(("Python", "OK", platform.python_version()))
    checks.append(("OS", "OK", f"{platform.system()} {platform.release()}"))
    checks.append(("Config", "OK", f"mode={cfg.mode}, network={cfg.sandbox.network}, privileged={cfg.sandbox.privileged}"))

    for tool in ("git", "podman", "pytest"):
        found = shutil.which(tool)
        if found:
            checks.append((tool, "OK", found))
        else:
            checks.append((tool, "MISSING", "Not found in PATH"))

    runtime = LlamaRuntime(
        config=cfg.model,
        max_output_bytes=cfg.execution.max_output_bytes,
        default_timeout_seconds=cfg.execution.command_timeout_seconds,
    )
    readiness = runtime.verify_offline_readiness()

    if readiness.binary_ok and readiness.binary_path:
        checks.append(("llama.cpp", "OK", readiness.binary_path))
    else:
        checks.append(("llama.cpp", "MISSING", f"'{cfg.model.binary_path}' not ready for offline inference"))

    if readiness.model_ok:
        size_mb = (readiness.model_size_bytes or 0) / (1024 * 1024)
        checks.append((
            "GGUF model",
            "OK",
            f"{cfg.model.model_path} (GGUF v{readiness.gguf_version}, {size_mb:.1f} MB)",
        ))
    else:
        checks.append(("GGUF model", "MISSING", f"'{cfg.model.model_path}' missing or invalid GGUF"))

    checks.append((
        "Offline ready",
        "OK" if readiness.ready else "WARN",
        "Local inference ready" if readiness.ready else "; ".join(readiness.errors),
    ))

    thermal_dir = Path("/sys/class/thermal")
    hwmon_dir = Path("/sys/class/hwmon")
    thermal_zones = list(thermal_dir.glob("thermal_zone*")) if thermal_dir.exists() else []
    hwmon_nodes = list(hwmon_dir.glob("hwmon*")) if hwmon_dir.exists() else []
    if thermal_zones or hwmon_nodes:
        checks.append((
            "Thermal sensors",
            "OK",
            f"{len(thermal_zones)} thermal_zone(s), {len(hwmon_nodes)} hwmon device(s)",
        ))
    else:
        checks.append(("Thermal sensors", "WARN", "No thermal sensors found; conservative mode required"))

    click.echo("TurtleAI Doctor")
    click.echo("---------------")
    for name, level, detail in checks:
        click.echo(f"[{level:<7}] {name:<16}: {detail}")


@cli.command("models")
@click.option("--dir", "models_dir", default="./models", show_default=True, help="Directory to scan for local GGUF models.")
@click.pass_context
def list_models(ctx: click.Context, models_dir: str) -> None:
    """List and validate local GGUF models."""
    cfg = _load_or_fail(ctx.obj.get("config_path"))
    manager = ModelManager(cfg.model, models_dir=models_dir)
    found = manager.list_local_models()
    if not found:
        click.echo(f"No local GGUF models found in {models_dir}.")
        return
    click.echo("Local GGUF Models")
    click.echo("-----------------")
    for item in found:
        status_label = f"VALID (v{item.gguf_version})" if item.is_valid_gguf else "INVALID"
        size_mb = item.size_bytes / (1024 * 1024)
        click.echo(f"- {item.name}: {status_label}, {size_mb:.1f} MB ({item.path})")


def main() -> None:
    """CLI entry point with safe Ctrl+C handling."""
    signal.signal(signal.SIGINT, _handle_sigint)
    cli()


if __name__ == "__main__":
    main()
