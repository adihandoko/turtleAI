"""Unit tests for configuration loading and safety invariants."""

from pathlib import Path

import pytest

from turtleai.config import ConfigError, TurtleConfig, load_config


def test_default_config_values() -> None:
    cfg = TurtleConfig()
    assert cfg.mode == "eco"
    assert cfg.hardware.warning_temp_c == 65.0
    assert cfg.hardware.pause_temp_c == 78.0
    assert cfg.hardware.resume_temp_c == 60.0
    assert cfg.hardware.max_ram_percent == 70.0
    assert cfg.execution.max_retries == 3
    assert cfg.execution.max_iterations == 20
    assert cfg.execution.task_timeout_minutes == 30
    assert cfg.sandbox.network == "none"
    assert cfg.sandbox.privileged is False
    assert cfg.effective_max_cores() == 1
    assert cfg.effective_delay_seconds() == 2.0


def test_load_project_config_yaml() -> None:
    cfg = load_config(Path("config.yaml"))
    assert cfg.model.runtime == "llama.cpp"
    assert cfg.model.model_name == "qwen2.5-coder-3b-q4_k_m"
    assert cfg.sandbox.engine == "podman"
    assert cfg.sandbox.network == "none"
    assert cfg.sandbox.privileged is False


def test_missing_explicit_config_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "does-not-exist.yaml")


def test_invalid_thermal_hysteresis_rejected(tmp_path: Path) -> None:
    bad_cfg = tmp_path / "bad_temp.yaml"
    bad_cfg.write_text(
        "hardware:\n"
        "  resume_temp_c: 70.0\n"
        "  warning_temp_c: 65.0\n"
        "  pause_temp_c: 78.0\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="resume_temp_c < warning_temp_c < pause_temp_c"):
        load_config(bad_cfg)


def test_non_offline_network_rejected(tmp_path: Path) -> None:
    bad_cfg = tmp_path / "bad_net.yaml"
    bad_cfg.write_text("sandbox:\n  network: bridge\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(bad_cfg)


def test_privileged_sandbox_rejected(tmp_path: Path) -> None:
    bad_cfg = tmp_path / "bad_priv.yaml"
    bad_cfg.write_text("sandbox:\n  privileged: true\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(bad_cfg)


def test_balanced_mode_effective_limits(tmp_path: Path) -> None:
    cfg_file = tmp_path / "balanced.yaml"
    cfg_file.write_text("mode: balanced\n", encoding="utf-8")
    cfg = load_config(cfg_file)
    assert cfg.mode == "balanced"
    assert cfg.effective_max_cores() == 2
    assert cfg.effective_delay_seconds() == 0.5


def test_invalid_core_hierarchy_rejected(tmp_path: Path) -> None:
    bad_cfg = tmp_path / "bad_cores.yaml"
    bad_cfg.write_text(
        "hardware:\n"
        "  eco_max_cores: 4\n"
        "  balanced_max_cores: 2\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="balanced_max_cores"):
        load_config(bad_cfg)
