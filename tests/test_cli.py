"""Unit tests for TurtleAI CLI commands."""

from pathlib import Path

from click.testing import CliRunner

from turtleai.cli.commands import cli


def _write_temp_config(tmp_path: Path) -> Path:
    cfg_path = tmp_path / "config.yaml"
    log_dir = tmp_path / "logs"
    state_file = log_dir / "runtime_state.json"
    cfg_path.write_text(
        f"mode: eco\n"
        f"logging:\n"
        f"  log_dir: {log_dir}\n"
        f"paths:\n"
        f"  state_file: {state_file}\n",
        encoding="utf-8",
    )
    return cfg_path


def test_cli_status_displays_all_required_fields(tmp_path: Path) -> None:
    cfg_path = _write_temp_config(tmp_path)
    runner = CliRunner()
    result = runner.invoke(cli, ["--config", str(cfg_path), "status"])
    assert result.exit_code == 0
    for expected in (
        "Current task",
        "Current phase",
        "Current model",
        "CPU usage",
        "RAM usage",
        "Temperature",
        "Iteration count",
        "Test status",
        "Execution status",
    ):
        assert expected in result.output


def test_cli_config_validate_and_print(tmp_path: Path) -> None:
    cfg_path = _write_temp_config(tmp_path)
    runner = CliRunner()

    res_validate = runner.invoke(cli, ["--config", str(cfg_path), "config", "--validate"])
    assert res_validate.exit_code == 0
    assert "Configuration is valid." in res_validate.output

    res_print = runner.invoke(cli, ["--config", str(cfg_path), "config"])
    assert res_print.exit_code == 0
    assert "mode: eco" in res_print.output
    assert "network: none" in res_print.output


def test_cli_pause_resume_stop_flow(tmp_path: Path) -> None:
    cfg_path = _write_temp_config(tmp_path)
    runner = CliRunner()

    # Cannot resume from idle
    res_bad_resume = runner.invoke(cli, ["--config", str(cfg_path), "resume"])
    assert res_bad_resume.exit_code != 0

    # Pause -> Resume -> Stop
    res_pause = runner.invoke(cli, ["--config", str(cfg_path), "pause"])
    assert res_pause.exit_code == 0
    assert "paused" in res_pause.output

    res_resume = runner.invoke(cli, ["--config", str(cfg_path), "resume"])
    assert res_resume.exit_code == 0
    assert "running" in res_resume.output

    res_stop = runner.invoke(cli, ["--config", str(cfg_path), "stop"])
    assert res_stop.exit_code == 0
    assert "stopped" in res_stop.output


def test_cli_logs_app_and_audit(tmp_path: Path) -> None:
    cfg_path = _write_temp_config(tmp_path)
    runner = CliRunner()

    # Trigger an event so both logs have entries
    runner.invoke(cli, ["--config", str(cfg_path), "pause"])

    res_app = runner.invoke(cli, ["--config", str(cfg_path), "logs", "--lines", "10"])
    assert res_app.exit_code == 0
    assert "paused" in res_app.output

    res_audit = runner.invoke(cli, ["--config", str(cfg_path), "logs", "--audit", "--lines", "10"])
    assert res_audit.exit_code == 0
    assert "control_pause" in res_audit.output


def test_cli_doctor(tmp_path: Path) -> None:
    cfg_path = _write_temp_config(tmp_path)
    runner = CliRunner()
    result = runner.invoke(cli, ["--config", str(cfg_path), "doctor"])
    assert result.exit_code == 0
    assert "TurtleAI Doctor" in result.output
    assert "Python" in result.output
    assert "Config" in result.output


def test_cli_run_rejects_unsupported_extension_and_checks_offline_readiness(tmp_path: Path) -> None:
    cfg_path = _write_temp_config(tmp_path)
    runner = CliRunner()

    bad_file = tmp_path / "task.json"
    bad_file.write_text("{}", encoding="utf-8")
    res_bad = runner.invoke(cli, ["--config", str(cfg_path), "run", str(bad_file)])
    assert res_bad.exit_code != 0
    assert "Unsupported instruction format" in res_bad.output

    # Config with missing model path must fail offline readiness cleanly
    bad_model_cfg = tmp_path / "missing_model.yaml"
    bad_model_cfg.write_text(
        f"mode: eco\n"
        f"model:\n"
        f"  binary_path: {tmp_path / 'no-bin'}\n"
        f"  model_path: {tmp_path / 'no-model.gguf'}\n"
        f"logging:\n"
        f"  log_dir: {tmp_path / 'logs'}\n"
        f"paths:\n"
        f"  state_file: {tmp_path / 'logs' / 'state.json'}\n",
        encoding="utf-8",
    )
    good_file = tmp_path / "task.md"
    good_file.write_text("# Objective\nDo something.\n", encoding="utf-8")
    res_offline = runner.invoke(cli, ["--config", str(bad_model_cfg), "run", str(good_file), "--mode", "eco"])
    assert res_offline.exit_code != 0
    assert "Offline readiness check failed" in res_offline.output
