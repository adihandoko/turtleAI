"""CPU usage and core-budget monitoring via Linux /proc/stat (Phase 6)."""

from __future__ import annotations

import os
import time
from pathlib import Path


def _read_proc_stat_totals(proc_stat: Path = Path("/proc/stat")) -> tuple[int, int] | None:
    """Return (idle_ticks, total_ticks) from /proc/stat, or None if unavailable."""
    if not proc_stat.exists():
        return None
    try:
        first_line = proc_stat.read_text(encoding="utf-8").splitlines()[0]
        parts = first_line.split()
        if not parts or parts[0] != "cpu":
            return None
        values = [int(v) for v in parts[1:]]
        idle = values[3] + (values[4] if len(values) > 4 else 0)
        total = sum(values)
        return idle, total
    except (OSError, ValueError, IndexError):
        return None


def compute_max_safe_cores(
    max_core_percent: float = 70.0,
    total_cores: int | None = None,
) -> int:
    """Return the fail-safe maximum CPU core count (default: 70% of host cores)."""
    detected = total_cores if total_cores is not None else (os.cpu_count() or 1)
    return max(1, int(detected * (max_core_percent / 100.0)))


def clamp_cores(
    requested_cores: int,
    max_core_percent: float = 70.0,
    total_cores: int | None = None,
) -> tuple[int, bool, int]:
    """Clamp requested cores to [1, safe_cap]. Returns (effective, was_clamped, safe_cap)."""
    safe_cap = compute_max_safe_cores(max_core_percent=max_core_percent, total_cores=total_cores)
    clamped_val = max(1, min(requested_cores, safe_cap))
    return clamped_val, (requested_cores > safe_cap), safe_cap


class CPUMonitor:
    """Monitors host CPU utilization and process CPU count without external dependencies."""

    def __init__(self, proc_stat_path: str | Path = "/proc/stat") -> None:
        self.proc_stat_path = Path(proc_stat_path)
        self._last_sample: tuple[int, int] | None = _read_proc_stat_totals(self.proc_stat_path)

    def logical_cores(self) -> int:
        return os.cpu_count() or 1

    def read_usage_percent(self, sample_interval_s: float = 0.05) -> float | None:
        """Read host CPU utilization percentage between two /proc/stat samples."""
        first = _read_proc_stat_totals(self.proc_stat_path)
        if first is None:
            return None
        if sample_interval_s > 0:
            time.sleep(sample_interval_s)
        second = _read_proc_stat_totals(self.proc_stat_path)
        if second is None:
            return None

        idle_delta = second[0] - first[0]
        total_delta = second[1] - first[1]
        self._last_sample = second
        if total_delta <= 0:
            return 0.0
        busy = max(0.0, 1.0 - (idle_delta / total_delta))
        return round(busy * 100.0, 1)
