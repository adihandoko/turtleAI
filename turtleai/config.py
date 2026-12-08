"""Configuration schema, validation, and loader for TurtleAI."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

DEFAULT_CONFIG_PATH = Path("config.yaml")
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class HardwareConfig(BaseModel):
    """Hardware protection thresholds and mode resource limits."""

    warning_temp_c: float = Field(default=65.0, gt=0, le=100)
    pause_temp_c: float = Field(default=78.0, gt=0, le=105)
    resume_temp_c: float = Field(default=60.0, gt=0, le=100)
    max_ram_percent: float = Field(default=70.0, gt=0, le=95)
    max_core_percent: float = Field(default=70.0, gt=0, le=100)
    eco_max_cores: int = Field(default=1, ge=1)
    balanced_max_cores: int = Field(default=2, ge=1)
    rabbit_max_cores: int = Field(default=4, ge=1)
    eco_delay_seconds: float = Field(default=2.0, ge=0.0)
    balanced_delay_seconds: float = Field(default=0.5, ge=0.0)
    rabbit_delay_seconds: float = Field(default=0.0, ge=0.0)
    eco_cpu_duty_cycle: float = Field(default=0.45, gt=0.1, le=1.0)
    balanced_cpu_duty_cycle: float = Field(default=0.75, gt=0.1, le=1.0)
    rabbit_cpu_duty_cycle: float = Field(default=1.0, gt=0.1, le=1.0)
    cooldown_poll_seconds: float = Field(default=5.0, ge=1.0)

    @model_validator(mode="after")
    def validate_thermal_hysteresis_and_cores(self) -> "HardwareConfig":
        if not (self.resume_temp_c < self.warning_temp_c < self.pause_temp_c):
            raise ValueError(
                "Thermal thresholds must satisfy resume_temp_c < warning_temp_c < pause_temp_c "
                f"(got resume={self.resume_temp_c}, warning={self.warning_temp_c}, pause={self.pause_temp_c})"
            )
        if self.balanced_max_cores < self.eco_max_cores:
            raise ValueError(
                "balanced_max_cores must be >= eco_max_cores "
                f"(got balanced={self.balanced_max_cores}, eco={self.eco_max_cores})"
            )
        return self


class ExecutionConfig(BaseModel):
    """Execution bounds and safety timeouts."""

    max_retries: int = Field(default=3, ge=1, le=20)
    max_iterations: int = Field(default=20, ge=1, le=200)
    task_timeout_minutes: int = Field(default=30, ge=1, le=480)
    command_timeout_seconds: int = Field(default=120, ge=1, le=1800)
    max_output_bytes: int = Field(default=65536, ge=1024, le=10485760)
    auto_split: bool = True
    split_char_threshold: int = Field(default=1500, ge=200, le=50000)
    split_max_files: int = Field(default=1, ge=1, le=20)


class ModelConfig(BaseModel):
    """Local llama.cpp GGUF model configuration."""

    runtime: Literal["llama.cpp"] = "llama.cpp"
    binary_path: str = "llama-cli"
    model_name: str = "qwen2.5-coder-3b-q4_k_m"
    model_path: str = "./models/qwen2.5-coder-3b-instruct-q4_k_m.gguf"
    context_size: int = Field(default=4096, ge=512, le=32768)
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    threads: int = Field(default=1, ge=1, le=16)


class SandboxConfig(BaseModel):
    """Strict offline Podman sandbox configuration."""

    engine: Literal["podman"] = "podman"
    image: str = "turtleai-sandbox:local"
    network: Literal["none"] = "none"
    privileged: Literal[False] = False
    workspace_dir: str = "./workspace"


class SafetyConfig(BaseModel):
    """Command allowlist/restriction policy."""

    allowed_commands: list[str] = Field(
        default_factory=lambda: [
            "pwd",
            "ls",
            "cat",
            "grep",
            "find",
            "git status",
            "git diff",
            "pytest",
        ]
    )
    restricted_commands: list[str] = Field(
        default_factory=lambda: [
            "rm",
            "sudo",
            "chmod",
            "chown",
            "dnf",
            "yum",
            "pip",
            "git push",
        ]
    )
    require_approval_for_restricted: bool = True


class LoggingConfig(BaseModel):
    """Application and audit logging settings."""

    log_dir: str = "./logs"
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    max_bytes: int = Field(default=10_485_760, ge=1024)
    backup_count: int = Field(default=5, ge=1, le=50)


class PathsConfig(BaseModel):
    """Workspace and state file paths."""

    instructions_dir: str = "./instructions"
    state_file: str = "./logs/runtime_state.json"


class AssistConfig(BaseModel):
    """Opt-in cloud/CLI escalation assistant (disabled by default for strict offline mode)."""

    enabled: bool = False
    provider: Literal["none", "gemini", "antigravity"] = "none"
    gemini_model: str = "gemini-2.5-flash"
    api_key: str = ""
    api_key_env: str = "GEMINI_API_KEY"
    agy_binary: str = "agy"
    agy_model: str = ""
    agy_effort: Literal["low", "medium", "high", "xhigh", "max"] = "low"
    timeout_seconds: int = Field(default=60, ge=5, le=300)
    use_for_planning: bool = True
    use_for_targeted_patch: bool = False
    max_context_chars: int = Field(default=3500, ge=500, le=20000)
    escalate_after_failures: int = Field(default=2, ge=1, le=10)


class TurtleConfig(BaseModel):
    """Top-level TurtleAI configuration."""

    mode: Literal["eco", "balanced", "rabbit"] = "eco"
    hardware: HardwareConfig = Field(default_factory=HardwareConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)
    safety: SafetyConfig = Field(default_factory=SafetyConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    assist: AssistConfig = Field(default_factory=AssistConfig)

    def effective_max_cores(self) -> int:
        """Return active CPU core limit for the configured operating mode."""
        if self.mode == "eco":
            return self.hardware.eco_max_cores
        if self.mode == "rabbit":
            return self.hardware.rabbit_max_cores
        return self.hardware.balanced_max_cores

    def effective_delay_seconds(self) -> float:
        """Return active inter-step delay for the configured operating mode."""
        if self.mode == "eco":
            return self.hardware.eco_delay_seconds
        if self.mode == "rabbit":
            return self.hardware.rabbit_delay_seconds
        return self.hardware.balanced_delay_seconds


class ConfigError(Exception):
    """Raised when configuration cannot be loaded or fails validation."""


def _resolve_relative_to_config(raw: str, base_dir: Path) -> str:
    """Resolve relative config paths against config directory when not a bare command name."""
    if not raw or "://" in raw:
        return raw
    p = Path(raw)
    if p.is_absolute():
        return raw
    # Keep bare executable names like 'llama-cli' unchanged for PATH lookup
    if len(p.parts) == 1 and not raw.startswith("."):
        return raw
    return str((base_dir / p).resolve())


def load_config(path: str | Path | None = None) -> TurtleConfig:
    """Load and validate TurtleAI configuration from YAML.

    If `path` is None, checks `./config.yaml` first, then falls back to the
    installed TurtleAI project's `config.yaml`, then validated defaults.
    If an explicit `path` is given and does not exist, raises ConfigError.
    """
    if path is None:
        if DEFAULT_CONFIG_PATH.exists():
            candidate = DEFAULT_CONFIG_PATH.resolve()
        elif (PROJECT_ROOT / "config.yaml").exists():
            candidate = (PROJECT_ROOT / "config.yaml").resolve()
        else:
            return TurtleConfig()
    else:
        candidate = Path(path)
        if not candidate.exists():
            raise ConfigError(f"Configuration file not found: {candidate}")
        candidate = candidate.resolve()

    try:
        raw_text = candidate.read_text(encoding="utf-8")
        data = yaml.safe_load(raw_text)
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"Failed to read YAML config '{candidate}': {exc}") from exc

    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"Configuration root in '{candidate}' must be a YAML mapping.")

    try:
        cfg = TurtleConfig.model_validate(data)
    except Exception as exc:
        raise ConfigError(f"Configuration validation failed for '{candidate}': {exc}") from exc

    base_dir = candidate.parent
    cfg = cfg.model_copy(
        update={
            "model": cfg.model.model_copy(
                update={
                    "binary_path": _resolve_relative_to_config(cfg.model.binary_path, base_dir),
                    "model_path": _resolve_relative_to_config(cfg.model.model_path, base_dir),
                }
            ),
            "logging": cfg.logging.model_copy(
                update={"log_dir": _resolve_relative_to_config(cfg.logging.log_dir, base_dir)}
            ),
            "paths": cfg.paths.model_copy(
                update={
                    "instructions_dir": _resolve_relative_to_config(cfg.paths.instructions_dir, base_dir),
                    "state_file": _resolve_relative_to_config(cfg.paths.state_file, base_dir),
                }
            ),
        }
    )
    return cfg
