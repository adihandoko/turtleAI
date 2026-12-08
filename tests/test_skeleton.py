"""Verify all modular subsystems import cleanly (all phases implemented)."""

from turtleai.agent.controller import AgentController
from turtleai.agent.executor import CommandExecutor
from turtleai.agent.memory import SessionMemory
from turtleai.agent.planner import TaskPlanner
from turtleai.agent.safety import CommandSafetyPolicy
from turtleai.agent.tdd import TDDEngine
from turtleai.agent.validator import ActionValidator
from turtleai.hardware.cpu_monitor import CPUMonitor
from turtleai.hardware.memory_monitor import MemoryMonitor
from turtleai.hardware.thermal_monitor import HardwareGuard, ThermalMonitor
from turtleai.runtime.llama_runtime import LlamaRuntime
from turtleai.runtime.model_manager import ModelManager
from turtleai.sandbox.filesystem import FilesystemGuard
from turtleai.sandbox.podman import PodmanSandbox


def test_all_subsystems_importable() -> None:
    classes = [
        AgentController,
        TaskPlanner,
        CommandExecutor,
        ActionValidator,
        TDDEngine,
        SessionMemory,
        CommandSafetyPolicy,
        LlamaRuntime,
        ModelManager,
        PodmanSandbox,
        FilesystemGuard,
        CPUMonitor,
        MemoryMonitor,
        ThermalMonitor,
        HardwareGuard,
    ]
    assert len(classes) == 15
