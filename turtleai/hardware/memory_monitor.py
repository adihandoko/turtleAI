"""System and process RAM usage monitoring via Linux /proc/meminfo (Phase 6)."""

from __future__ import annotations

import os
from pathlib import Path


class MemoryMonitor:
    """Monitors host RAM usage and current process RSS without external dependencies."""

    def __init__(self, meminfo_path: str | Path = "/proc/meminfo") -> None:
        self.meminfo_path = Path(meminfo_path)

    def read_usage_percent(self) -> float | None:
        """Return used RAM percentage based on MemTotal and MemAvailable."""
        if not self.meminfo_path.exists():
            return None
        try:
            values: dict[str, int] = {}
            for line in self.meminfo_path.read_text(encoding="utf-8").splitlines():
                parts = line.split(":")
                if len(parts) != 2:
                    continue
                key = parts[0].strip()
                num_parts = parts[1].strip().split()
                if num_parts:
                    values[key] = int(num_parts[0])
            total = values.get("MemTotal")
            available = values.get("MemAvailable", values.get("MemFree"))
            if not total or total <= 0 or available is None:
                return None
            used_pct = ((total - available) / total) * 100.0
            return round(max(0.0, min(100.0, used_pct)), 1)
        except (OSError, ValueError):
            return None

    def read_process_rss_mb(self, pid: int | None = None) -> float | None:
        """Return resident memory (VmRSS) in MiB for the given PID (default current process)."""
        target_pid = pid if pid is not None else os.getpid()
        status_file = Path(f"/proc/{target_pid}/status")
        if not status_file.exists():
            return None
        try:
            for line in status_file.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    kb = int(line.split()[1])
                    return round(kb / 1024.0, 2)
        except (OSError, ValueError, IndexError):
            return None
        return None
