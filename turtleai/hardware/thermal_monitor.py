"""Thermal monitoring, hysteresis state machine, and ECO/BALANCED/COOL DOWN guard (Phase 6)."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from turtleai.config import HardwareConfig
from turtleai.hardware.cpu_monitor import CPUMonitor, clamp_cores
from turtleai.hardware.memory_monitor import MemoryMonitor

OperatingMode = Literal["ECO", "BALANCED", "RABBIT", "COOL_DOWN"]


class HardwareSnapshot(BaseModel):
    """Point-in-time hardware health and active protection mode."""

    cpu_usage: float | None = None
    ram_usage: float | None = None
    process_rss_mb: float | None = None
    temperature_c: float | None = None
    active_mode: OperatingMode = "ECO"
    max_cores: int = 1
    delay_seconds: float = 2.0
    can_execute: bool = True
    warnings: list[str] = Field(default_factory=list)


class ThermalMonitor:
    """Reads Linux thermal sensors (/sys/class/hwmon and /sys/class/thermal) conservatively."""

    def __init__(
        self,
        hwmon_root: str | Path = "/sys/class/hwmon",
        thermal_root: str | Path = "/sys/class/thermal",
    ) -> None:
        self.hwmon_root = Path(hwmon_root)
        self.thermal_root = Path(thermal_root)

    def read_all_sensors_c(self) -> list[float]:
        """Read all valid temperature readings in Celsius from sysfs."""
        temps: list[float] = []
        candidates: list[Path] = []

        if self.hwmon_root.exists():
            candidates.extend(sorted(self.hwmon_root.glob("hwmon*/temp*_input")))
        if self.thermal_root.exists():
            candidates.extend(sorted(self.thermal_root.glob("thermal_zone*/temp")))

        for sensor in candidates:
            try:
                raw = int(sensor.read_text(encoding="utf-8").strip())
                celsius = raw / 1000.0 if abs(raw) > 200 else float(raw)
                # Filter out obviously bogus disconnected sensor values
                if -20.0 < celsius < 150.0:
                    temps.append(round(celsius, 1))
            except (OSError, ValueError):
                continue
        return temps

    def read_temperature_c(self) -> float | None:
        """Return the highest valid sensor temperature in Celsius, or None if unavailable."""
        readings = self.read_all_sensors_c()
        if not readings:
            return None
        return max(readings)


class HardwareGuard:
    """Enforces ECO, BALANCED, and COOL DOWN protection with thermal hysteresis."""

    def __init__(
        self,
        config: HardwareConfig,
        configured_mode: Literal["eco", "balanced", "rabbit"] = "eco",
        cpu_monitor: CPUMonitor | None = None,
        memory_monitor: MemoryMonitor | None = None,
        thermal_monitor: ThermalMonitor | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self.configured_mode = configured_mode
        self.cpu_monitor = cpu_monitor or CPUMonitor()
        self.memory_monitor = memory_monitor or MemoryMonitor()
        self.thermal_monitor = thermal_monitor or ThermalMonitor()
        self.sleep_fn = sleep_fn
        self._in_cooldown = False

    def _safe_cores(self, requested: int, warnings: list[str]) -> int:
        effective, clamped, cap = clamp_cores(
            requested,
            max_core_percent=self.config.max_core_percent,
            total_cores=self.cpu_monitor.logical_cores() if hasattr(self.cpu_monitor, "logical_cores") else None,
        )
        if clamped:
            warnings.append(
                f"Requested {requested} core(s) exceeds fail-safe limit "
                f"({self.config.max_core_percent:.0f}% -> max {cap}). Clamped to {effective}."
            )
        return effective

    def evaluate(self, sample_cpu_interval_s: float = 0.0) -> HardwareSnapshot:
        """Sample hardware state and apply hysteresis + conservative fallback rules."""
        cpu = self.cpu_monitor.read_usage_percent(sample_interval_s=sample_cpu_interval_s)
        ram = self.memory_monitor.read_usage_percent()
        rss = self.memory_monitor.read_process_rss_mb()
        temp = self.thermal_monitor.read_temperature_c()

        if self.configured_mode == "rabbit":
            rabbit_warnings = ["RABBIT mode active: thermal cooldown & CPU duty throttling bypassed."]
            safe_rabbit_cores = self._safe_cores(self.config.rabbit_max_cores, rabbit_warnings)
            return HardwareSnapshot(
                cpu_usage=cpu,
                ram_usage=ram,
                process_rss_mb=rss,
                temperature_c=temp,
                active_mode="RABBIT",
                max_cores=safe_rabbit_cores,
                delay_seconds=self.config.rabbit_delay_seconds,
                can_execute=True,
                warnings=rabbit_warnings,
            )

        warnings: list[str] = []
        ram_high = ram is not None and ram >= self.config.max_ram_percent

        # Thermal hysteresis state machine
        if temp is not None:
            if temp >= self.config.pause_temp_c:
                self._in_cooldown = True
                warnings.append(
                    f"Temperature {temp:.1f}°C reached pause threshold ({self.config.pause_temp_c:.1f}°C). Entering COOL DOWN."
                )
            elif self._in_cooldown and temp <= self.config.resume_temp_c and not ram_high:
                self._in_cooldown = False
            elif self._in_cooldown:
                warnings.append(
                    f"Cooling down: temperature {temp:.1f}°C waiting to drop <= {self.config.resume_temp_c:.1f}°C."
                )
        else:
            # Rule: If thermal sensor is unavailable, NEVER assume safe; use conservative ECO + warn
            warnings.append(
                "Thermal sensor unavailable. Assuming unsafe default and forcing conservative ECO mode."
            )
            if self._in_cooldown and not ram_high:
                self._in_cooldown = False

        if ram_high:
            self._in_cooldown = True
            warnings.append(
                f"RAM usage {ram:.1f}% reached limit ({self.config.max_ram_percent:.1f}%). Entering COOL DOWN."
            )

        if self._in_cooldown:
            return HardwareSnapshot(
                cpu_usage=cpu,
                ram_usage=ram,
                process_rss_mb=rss,
                temperature_c=temp,
                active_mode="COOL_DOWN",
                max_cores=1,
                delay_seconds=self.config.cooldown_poll_seconds,
                can_execute=False,
                warnings=warnings,
            )

        # Warning zone or missing sensor forces conservative ECO mode
        force_eco = (temp is None) or (temp >= self.config.warning_temp_c)
        if temp is not None and temp >= self.config.warning_temp_c:
            warnings.append(
                f"Temperature {temp:.1f}°C reached warning threshold ({self.config.warning_temp_c:.1f}°C). Throttling to ECO mode."
            )

        if force_eco or self.configured_mode == "eco":
            safe_eco = self._safe_cores(self.config.eco_max_cores, warnings)
            return HardwareSnapshot(
                cpu_usage=cpu,
                ram_usage=ram,
                process_rss_mb=rss,
                temperature_c=temp,
                active_mode="ECO",
                max_cores=safe_eco,
                delay_seconds=self.config.eco_delay_seconds,
                can_execute=True,
                warnings=warnings,
            )

        safe_balanced = self._safe_cores(self.config.balanced_max_cores, warnings)
        return HardwareSnapshot(
            cpu_usage=cpu,
            ram_usage=ram,
            process_rss_mb=rss,
            temperature_c=temp,
            active_mode="BALANCED",
            max_cores=safe_balanced,
            delay_seconds=self.config.balanced_delay_seconds,
            can_execute=True,
            warnings=warnings,
        )

    def wait_until_safe(
        self,
        max_wait_polls: int = 36,
        on_poll: Callable[[HardwareSnapshot, int], None] | None = None,
    ) -> HardwareSnapshot:
        """Poll in COOL DOWN until resources return to safe limits or poll budget is exhausted."""
        snap = self.evaluate()
        polls = 0
        while not snap.can_execute and polls < max_wait_polls:
            if on_poll is not None:
                on_poll(snap, polls + 1)
            self.sleep_fn(self.config.cooldown_poll_seconds)
            polls += 1
            snap = self.evaluate()
        return snap
