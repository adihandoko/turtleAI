"""Unit tests for Phase 6: CPU/RAM/Thermal monitors and ECO/BALANCED/COOL DOWN hysteresis."""

from __future__ import annotations

from pathlib import Path

from turtleai.config import HardwareConfig
from turtleai.hardware.cpu_monitor import CPUMonitor, clamp_cores, compute_max_safe_cores
from turtleai.hardware.memory_monitor import MemoryMonitor
from turtleai.hardware.thermal_monitor import HardwareGuard, ThermalMonitor


class StubCPU:
    def __init__(self, value: float | None) -> None:
        self.value = value

    def read_usage_percent(self, sample_interval_s: float = 0.0) -> float | None:
        return self.value


class StubMem:
    def __init__(self, value: float | None) -> None:
        self.value = value

    def read_usage_percent(self) -> float | None:
        return self.value

    def read_process_rss_mb(self) -> float | None:
        return 42.0


class StubThermal:
    def __init__(self, temps: list[float | None]) -> None:
        self.temps = list(temps)

    def read_temperature_c(self) -> float | None:
        return self.temps.pop(0) if len(self.temps) > 1 else self.temps[0]


def test_real_linux_cpu_memory_and_thermal_monitors() -> None:
    cpu = CPUMonitor().read_usage_percent(sample_interval_s=0.01)
    ram = MemoryMonitor().read_usage_percent()
    rss = MemoryMonitor().read_process_rss_mb()
    assert cpu is not None and 0.0 <= cpu <= 100.0
    assert ram is not None and 0.0 <= ram <= 100.0
    assert rss is not None and rss > 0.0

    # Verify sysfs parsing with synthetic hwmon directory
    # (real machine also has thermal sensors, tested separately below)


def test_thermal_monitor_reads_synthetic_sysfs(tmp_path: Path) -> None:
    hwmon = tmp_path / "hwmon" / "hwmon0"
    hwmon.mkdir(parents=True)
    (hwmon / "temp1_input").write_text("54200\n", encoding="utf-8")
    (hwmon / "temp2_input").write_text("61500\n", encoding="utf-8")

    tm = ThermalMonitor(hwmon_root=tmp_path / "hwmon", thermal_root=tmp_path / "none")
    assert tm.read_temperature_c() == 61.5

    # Missing directory -> returns None
    tm_empty = ThermalMonitor(hwmon_root=tmp_path / "missing1", thermal_root=tmp_path / "missing2")
    assert tm_empty.read_temperature_c() is None


def test_hardware_guard_hysteresis_eco_balanced_cooldown() -> None:
    cfg = HardwareConfig(
        warning_temp_c=65.0,
        pause_temp_c=78.0,
        resume_temp_c=60.0,
        max_ram_percent=70.0,
    )
    thermal = StubThermal([55.0, 68.0, 79.0, 65.0, 61.0, 59.0])
    guard = HardwareGuard(
        config=cfg,
        configured_mode="balanced",
        cpu_monitor=StubCPU(25.0),  # type: ignore[arg-type]
        memory_monitor=StubMem(45.0),  # type: ignore[arg-type]
        thermal_monitor=thermal,  # type: ignore[arg-type]
        sleep_fn=lambda _: None,
    )

    # 55°C -> BALANCED (2 cores)
    s1 = guard.evaluate()
    assert s1.active_mode == "BALANCED"
    assert s1.max_cores == 2
    assert s1.can_execute is True

    # 68°C (>= warning 65°C) -> downgraded to ECO (1 core)
    s2 = guard.evaluate()
    assert s2.active_mode == "ECO"
    assert s2.max_cores == 1
    assert s2.can_execute is True

    # 79°C (>= pause 78°C) -> COOL_DOWN (cannot execute)
    s3 = guard.evaluate()
    assert s3.active_mode == "COOL_DOWN"
    assert s3.can_execute is False

    # 65°C and 61°C -> MUST stay in COOL_DOWN due to hysteresis (> resume 60°C)
    assert guard.evaluate().active_mode == "COOL_DOWN"
    assert guard.evaluate().active_mode == "COOL_DOWN"

    # 59°C (<= resume 60°C) -> resumes BALANCED
    s6 = guard.evaluate()
    assert s6.active_mode == "BALANCED"
    assert s6.can_execute is True


def test_missing_thermal_sensor_forces_conservative_eco_with_warning() -> None:
    cfg = HardwareConfig()
    guard = HardwareGuard(
        config=cfg,
        configured_mode="balanced",
        cpu_monitor=StubCPU(20.0),  # type: ignore[arg-type]
        memory_monitor=StubMem(40.0),  # type: ignore[arg-type]
        thermal_monitor=StubThermal([None]),  # type: ignore[arg-type]
    )
    snap = guard.evaluate()
    assert snap.active_mode == "ECO"
    assert snap.max_cores == 1
    assert snap.temperature_c is None
    assert any("unavailable" in w.lower() for w in snap.warnings)


def test_high_ram_triggers_cooldown() -> None:
    cfg = HardwareConfig(max_ram_percent=70.0)
    guard = HardwareGuard(
        config=cfg,
        configured_mode="balanced",
        cpu_monitor=StubCPU(20.0),  # type: ignore[arg-type]
        memory_monitor=StubMem(75.0),  # type: ignore[arg-type]
        thermal_monitor=StubThermal([50.0]),  # type: ignore[arg-type]
    )
    snap = guard.evaluate()
    assert snap.active_mode == "COOL_DOWN"
    assert snap.can_execute is False


def test_rabbit_mode_bypasses_cooldown_with_zero_delay() -> None:
    cfg = HardwareConfig(rabbit_max_cores=4, rabbit_delay_seconds=0.0)
    guard = HardwareGuard(
        config=cfg,
        configured_mode="rabbit",
        cpu_monitor=StubCPU(90.0),  # type: ignore[arg-type]
        memory_monitor=StubMem(85.0),  # type: ignore[arg-type]
        thermal_monitor=StubThermal([95.0]),  # type: ignore[arg-type]
    )
    snap = guard.evaluate()
    assert snap.active_mode == "RABBIT"
    assert snap.can_execute is True
    assert snap.max_cores == 4
    assert snap.delay_seconds == 0.0


def test_core_failsafe_clamps_at_70_percent() -> None:
    # 16 logical CPUs * 70% = 11 max safe cores
    assert compute_max_safe_cores(70.0, total_cores=16) == 11
    eff, clamped, cap = clamp_cores(16, max_core_percent=70.0, total_cores=16)
    assert eff == 11
    assert clamped is True
    assert cap == 11

    # 8 cores requested on 16-CPU host -> within 70%, not clamped
    eff_ok, clamped_ok, _ = clamp_cores(8, max_core_percent=70.0, total_cores=16)
    assert eff_ok == 8
    assert clamped_ok is False

    # HardwareGuard also enforces 70% fail-safe in RABBIT mode
    class _Host16CPU(StubCPU):
        def logical_cores(self) -> int:
            return 16

    guard = HardwareGuard(
        config=HardwareConfig(rabbit_max_cores=16, max_core_percent=70.0),
        configured_mode="rabbit",
        cpu_monitor=_Host16CPU(30.0),  # type: ignore[arg-type]
        memory_monitor=StubMem(40.0),  # type: ignore[arg-type]
        thermal_monitor=StubThermal([60.0]),  # type: ignore[arg-type]
    )
    snap = guard.evaluate()
    assert snap.max_cores == 11
    assert any("fail-safe" in w.lower() for w in snap.warnings)
