# TurtleAI Architecture Decisions

## Philosophy
**Think locally. Work steadily.**
Priority order: Hardware safety > Offline security > Code quality > Speed.

## Phase 1 Decisions

1. **Strict Separation of Responsibilities**
   - `turtleai/config.py`: Single source of truth for schema, defaults, and safety invariants.
   - `turtleai/logging_setup.py`: Dual-channel logging (human-readable rotating `turtleai.log` + machine-parseable append-only `audit.jsonl`).
   - `turtleai/state.py`: Atomic JSON state persistence (`logs/runtime_state.json`) to support `status`, `pause`, `resume`, `stop`, and future crash recovery (Phase 7).
   - `turtleai/cli/commands.py`: Thin CLI layer (`click`) with safe `SIGINT` (Ctrl+C) handling.
   - Future subsystems (`agent/`, `runtime/`, `sandbox/`, `hardware/`) are isolated into dedicated packages and explicitly raise `NotImplementedError` until their respective phases are built—no fake placeholders.

2. **Safety Invariants Enforced at Config Load Time**
   - Thermal hysteresis is enforced: `resume_temp_c < warning_temp_c < pause_temp_c`.
   - Offline isolation is enforced: `sandbox.network` is locked to `"none"` and `sandbox.privileged` is locked to `False`.
   - Default operating mode is `eco` (1 CPU core, conservative delay) to protect hardware by default.

3. **Zero-Install Phase 1 Runtime on Rocky Linux 10**
   - Uses system Python 3.12 (`/usr/bin/python3`) and packages already present (`PyYAML`, `click`, `pydantic`, `pytest`) without modifying the host OS or installing new dependencies.

4. **Atomic State Writes**
   - Runtime state is written to a temporary file and replaced atomically (`Path.replace`) to prevent partial writes if interrupted abruptly.

## Phase 2 Decisions

1. **Strict Offline Verification Before Inference**
   - `ensure_local_path` rejects any remote URL scheme (`http`, `https`, `hf`, `s3`, `gs`, `ftp`, `ssh`) for both `binary_path` and `model_path`.
   - `ModelManager.verify_model` checks the GGUF binary magic header (`b"GGUF"`) and version (`1..3`) before allowing inference.
   - `LlamaRuntime._build_sanitized_env` strips cloud API keys and proxy variables (`OPENAI_API_KEY`, `GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, `HTTP_PROXY`, `HTTPS_PROXY`, etc.) and sets `NO_PROXY=*` and `LLAMA_OFFLINE=1`.

2. **Single-Stream CPU-Only Inference**
   - `LlamaRuntime` guards execution with a non-blocking global lock (`ParallelInferenceError` on concurrent attempts) to prevent parallel inference.
   - Subprocesses are always invoked with `shell=False`, `-ngl 0` (CPU-only, no integrated GPU offload), bounded output size (`max_output_bytes`), explicit timeout, and thread count clamped to the active hardware mode (`max_cores`).

## Phase 3 Decisions

1. **Structured JSON Tool Calling Only (No Free-Form Shell)**
   - `ActionValidator` requires strict JSON tool calls (`read_file`, `list_files`, `write_file`, `run_command`, `finish`).
   - `run_command` rejects shell metacharacters (`;`, `&&`, `||`, `|`, `` ` ``, `$(`, `>`, `<`, newlines), checks `restricted_commands` before `allowed_commands`, and executes via `shlex.split` + `subprocess.run(..., shell=False)`.
   - `write_file` enforces instruction-level `allowed_files` scope when specified and workspace boundary containment (`resolved.is_relative_to(workspace)`).

2. **Step-by-Step Execution with Bounded Retries**
   - `AgentController` executes one tool call per iteration, tracks `SessionMemory` (`logs/session_<id>.json`) atomically, honors `max_iterations`, `max_retries`, `task_timeout_minutes`, and external `stop` signals.
   - Commands run directly in the bounded workspace directory in Phase 3; OS-level Podman container isolation is added in Phase 5.

## Phase 4–7 Decisions

1. **Mandatory TDD Enforcement (`turtleai/agent/tdd.py`)**
   - `validate_red_failure` rejects passing RED runs, empty collections (exit code 5), collection/syntax/environment errors (exit codes 2–4, `SyntaxError`, `IndentationError`).
   - `PYTHONDONTWRITEBYTECODE=1` is forced during pytest subprocess runs to avoid stale `.pyc` false negatives during fast RED/GREEN edits.
   - Test function counts (`def test_*`) are baselined at RED; any drop halts the stage with `Test weakening detected`.

2. **Defense-in-Depth Sandbox & Command Policy (`turtleai/sandbox/`, `turtleai/agent/safety.py`)**
   - `FilesystemGuard` rejects absolute paths, `..` traversal, escaping symlinks, and sensitive host segments (`.ssh`, `.gnupg`, `.aws`, `docker.sock`, `podman.sock`).
   - `PodmanSandbox` locks `--network=none`, `--cap-drop=ALL`, `--security-opt=no-new-privileges:true`, `--read-only`, `--pids-limit=128`, CPU/memory caps, and strips host secrets.

3. **Zero-Dependency Linux Hardware Protection (`turtleai/hardware/`)**
   - Reads `/proc/stat`, `/proc/meminfo`, `/proc/<pid>/status`, `/sys/class/hwmon`, and `/sys/class/thermal` directly using Python standard library.
   - Enforces thermal hysteresis (`resume <= 60°C < warning 65°C < pause 78°C`) and conservative `ECO` fallback when sensors are unavailable.

4. **Safe Crash Recovery (`turtleai/agent/memory.py`, `turtleai/agent/controller.py`)**
   - `analyze_recovery` flags all destructive commands in interrupted sessions so recovery never auto-replays destructive actions.



