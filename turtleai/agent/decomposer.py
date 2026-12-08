"""Preflight instruction complexity check and automatic task decomposition."""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel, Field

from turtleai.agent.planner import ParsedInstruction, _extract_json_block, scan_workspace_files
from turtleai.runtime.gemini_assist import GeminiAssistClient
from turtleai.runtime.llama_runtime import LlamaRuntime


class SplitAssessment(BaseModel):
    """Deterministic preflight evaluation of whether an instruction .md should be split."""

    should_split: bool
    char_count: int
    line_count: int
    allowed_files_count: int
    target_file_max_lines: int = 0
    reasons: list[str] = Field(default_factory=list)


class SubTaskSpec(BaseModel):
    """Structured specification for one atomic micro-task generated from a larger instruction."""

    index: int = Field(ge=1)
    slug: str
    title: str
    objective: str
    context: str = ""
    allowed_files: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    acceptance_criteria: list[str] = Field(default_factory=list)
    testing_requirements: list[str] = Field(default_factory=list)


def assess_instruction_for_split(
    instruction: ParsedInstruction,
    workspace: Path | None = None,
    max_chars: int = 1500,
    max_allowed_files: int = 1,
    max_target_file_lines: int = 500,
) -> SplitAssessment:
    """Deterministically evaluate (0 LLM tokens) whether an instruction file should be decomposed.

    First validation checks the instruction size (character count), followed by
    allowed_files count and existing target file size inside the workspace.
    """
    char_count = len(instruction.raw_text)
    line_count = len(instruction.raw_text.splitlines())
    allowed_files_count = len(instruction.allowed_files)
    reasons: list[str] = []

    # 1) Primary validation: instruction size (character count)
    if char_count > max_chars:
        reasons.append(f"instruction size {char_count} chars > threshold {max_chars}")

    # 2) Secondary validation: multiple target files in Allowed Files
    if allowed_files_count > max_allowed_files:
        reasons.append(
            f"allowed_files count {allowed_files_count} > max {max_allowed_files} per micro-task"
        )

    # 3) Optional workspace check: large existing target file
    target_file_max_lines = 0
    if workspace is not None and workspace.exists():
        root = workspace.resolve()
        for rel in instruction.allowed_files:
            cleaned = rel.strip().lstrip("./")
            if not cleaned:
                continue
            candidate = (root / cleaned).resolve()
            if candidate.is_relative_to(root) and candidate.is_file():
                try:
                    n_lines = len(candidate.read_text(encoding="utf-8", errors="replace").splitlines())
                except OSError:
                    continue
                target_file_max_lines = max(target_file_max_lines, n_lines)
        if target_file_max_lines > max_target_file_lines:
            reasons.append(
                f"existing target file has {target_file_max_lines} lines > {max_target_file_lines}"
            )

    return SplitAssessment(
        should_split=bool(reasons),
        char_count=char_count,
        line_count=line_count,
        allowed_files_count=allowed_files_count,
        target_file_max_lines=target_file_max_lines,
        reasons=reasons,
    )


def _slugify(text: str, fallback: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return cleaned[:40] or fallback


def render_subtask_markdown(spec: SubTaskSpec) -> str:
    """Render a SubTaskSpec into a standard Markdown instruction file parseable by TurtleAI."""
    sections = [
        f"# Objective\n{spec.title}\n\n{spec.objective.strip()}",
    ]
    if spec.context.strip():
        sections.append(f"## Context\n{spec.context.strip()}")
    if spec.allowed_files:
        files_md = "\n".join(f"- {f}" for f in spec.allowed_files)
        sections.append(f"## Allowed Files\n{files_md}")
    if spec.constraints:
        cons_md = "\n".join(f"- {c}" for c in spec.constraints)
        sections.append(f"## Constraints\n{cons_md}")
    if spec.acceptance_criteria:
        acc_md = "\n".join(f"- {a}" for a in spec.acceptance_criteria)
        sections.append(f"## Acceptance Criteria\n{acc_md}")
    if spec.testing_requirements:
        test_md = "\n".join(f"- {t}" for t in spec.testing_requirements)
        sections.append(f"## Testing Requirements\n{test_md}")
    return "\n\n".join(sections) + "\n"


def _is_test_file(path: str) -> bool:
    name = Path(path).name.lower()
    return (
        name.endswith("_test.go")
        or name.startswith("test_")
        or name.endswith("_test.py")
        or ".test." in name
        or ".spec." in name
    )


def _build_repo_snapshot(workspace: str | Path, max_chars: int = 1200) -> str:
    """Build a compact, 0-token snapshot of actual workspace packages and git status."""
    root = Path(workspace).resolve()
    if not root.exists() or not root.is_dir():
        return ""

    parts: list[str] = []
    # 1) Top-level entries
    top = sorted(
        f"{p.name}/" if p.is_dir() else p.name
        for p in root.iterdir()
        if p.name not in {".git", "__pycache__", ".pytest_cache", ".venv", "node_modules"}
    )
    if top:
        parts.append("Top-level: " + ", ".join(top[:25]))

    # 2) Domain packages if Go internal/app exists
    app_dir = root / "internal" / "app"
    if app_dir.is_dir():
        domains = []
        for d in sorted(app_dir.iterdir()):
            if d.is_dir():
                files = sorted(f.name for f in d.iterdir() if f.is_file())
                domains.append(f"{d.name}/({', '.join(files[:8])})")
        if domains:
            parts.append("Existing internal/app domains: " + "; ".join(domains))

    # 3) internal/handlers files
    handlers_dir = root / "internal" / "handlers"
    if handlers_dir.is_dir():
        h_files = sorted(f.name for f in handlers_dir.iterdir() if f.is_file())
        if h_files:
            parts.append("internal/handlers/: " + ", ".join(h_files[:15]))

    # 4) Quick git status & last 3 commits (read-only, best-effort)
    try:
        st = subprocess.run(
            ["git", "status", "--short"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if st.returncode == 0 and st.stdout.strip():
            lines = st.stdout.strip().splitlines()[:10]
            parts.append("git status: " + "; ".join(l.strip() for l in lines))
    except OSError:
        pass

    snapshot = "\n".join(parts)
    return snapshot[:max_chars]


class TaskDecomposer:
    """Splits a large or multi-file Markdown instruction into ordered atomic micro-task .md files."""

    def __init__(
        self,
        assist_client: GeminiAssistClient | None = None,
        runtime: LlamaRuntime | None = None,
        max_cores: int = 1,
        cpu_duty_cycle: float = 1.0,
        emit_fn: Callable[[str], None] | None = None,
    ) -> None:
        self.assist_client = assist_client
        self.runtime = runtime
        self.max_cores = max_cores
        self.cpu_duty_cycle = cpu_duty_cycle
        self.emit_fn = emit_fn

    def _deterministic_fallback(self, instruction: ParsedInstruction) -> list[SubTaskSpec]:
        """Fallback splitter when no LLM is available: split 1 micro-task per allowed file."""
        if len(instruction.allowed_files) <= 1:
            return []

        # Order implementation files before test files so tests can read real signatures
        impl_files = [f for f in instruction.allowed_files if not _is_test_file(f)]
        test_files = [f for f in instruction.allowed_files if _is_test_file(f)]
        ordered_files = impl_files + test_files

        specs: list[SubTaskSpec] = []
        for idx, file_path in enumerate(ordered_files, start=1):
            is_test = _is_test_file(file_path)
            role = "Write/update unit tests in" if is_test else "Implement required code in"
            specs.append(
                SubTaskSpec(
                    index=idx,
                    slug=_slugify(Path(file_path).stem, f"part-{idx}"),
                    title=f"{role} {file_path}",
                    objective=(
                        f"{role} `{file_path}` as part of the overall objective:\n"
                        f"{instruction.objective[:600]}"
                    ),
                    context=instruction.context,
                    allowed_files=[file_path],
                    constraints=list(instruction.constraints),
                    acceptance_criteria=list(instruction.acceptance_criteria),
                    testing_requirements=list(instruction.testing_requirements),
                )
            )
        return specs

    def decompose(
        self,
        instruction: ParsedInstruction,
        workspace: str | Path,
        output_dir: str | Path,
        max_subtasks: int = 8,
    ) -> list[Path]:
        """Decompose an instruction into ordered atomic .md files in output_dir.

        Returns an empty list if decomposition yields <= 1 subtask (caller runs original as-is).
        """
        workspace_files = scan_workspace_files(workspace, max_files=40)
        repo_snapshot = _build_repo_snapshot(workspace)
        snapshot_block = f"\nCurrent Repo Snapshot:\n{repo_snapshot}\n" if repo_snapshot else ""
        is_agy = (
            self.assist_client is not None
            and self.assist_client.is_active
            and self.assist_client.config.provider == "antigravity"
        )
        senior_intro = (
            "You are the Senior Software Engineer preparing atomic, self-contained micro-task tickets "
            "for a Junior local 3B coding agent. You have read-only access to the workspace.\n"
            "First, inspect the actual codebase state (e.g., AGENTS.md, existing domain packages, "
            "and target files) so every ticket is grounded in what ALREADY exists vs what is missing. "
            "Do NOT edit any files yourself — only output the final JSON.\n"
            if is_agy
            else (
                "You are TurtleAI Task Decomposer.\n"
                "Break the instruction below into 2 to 6 small, ordered, atomic micro-tasks "
                "so a local 3B coding agent can complete each one reliably.\n"
            )
        )
        prompt = (
            senior_intro
            + "Rules:\n"
            "- If the instruction contains a status/progress table (e.g., ✅ / done / selesai vs belum / pending), "
            "SKIP every completed stage and create micro-tasks ONLY for the FIRST pending/uncompleted stage.\n"
            "- Each micro-task should modify at most 1-2 files.\n"
            "- Include explicit function/struct/method signatures and reference existing files/patterns in 'objective' "
            "so the Junior 3B agent does not guess.\n"
            "- Order foundational implementation packages cleanly before complex integration tests if those packages "
            "do not exist yet, and specify one exact verification command per ticket.\n"
            "- Return ONLY valid JSON (no markdown commentary outside JSON):\n"
            '  {"subtasks": [{"title": "...", "objective": "...", "allowed_files": ["..."], '
            '"constraints": ["..."], "acceptance_criteria": ["..."], "testing_requirements": ["..."]}]}\n'
            f"\nOriginal Instruction:\n{instruction.raw_text[:12000]}\n"
            + snapshot_block
            + f"\nWorkspace files (sample): {workspace_files[:25]}\n"
        )

        raw_text: str | None = None
        if self.assist_client is not None and self.assist_client.is_active:
            if self.emit_fn:
                role_note = " (Senior read-only repo inspection)" if is_agy else ""
                self.emit_fn(
                    f"[split] Asking {self.assist_client.provider_label} to decompose instruction into micro-tasks{role_note}..."
                )
            try:
                raw_text = self.assist_client.ask(
                    prompt,
                    reason="decompose",
                    workspace=workspace,
                    read_only_plan=is_agy,
                )
            except Exception as exc:
                if self.emit_fn:
                    self.emit_fn(
                        f"[split] {self.assist_client.provider_label} decompose failed ({exc}); using deterministic fallback."
                    )
                raw_text = None
        elif self.runtime is not None:
            try:
                res = self.runtime.generate(
                    prompt=prompt,
                    max_tokens=512,
                    max_cores=self.max_cores,
                    cpu_duty_cycle=self.cpu_duty_cycle,
                )
                raw_text = res.text
            except Exception:
                raw_text = None

        specs: list[SubTaskSpec] = []
        if raw_text is not None:
            parsed = _extract_json_block(raw_text)
            if isinstance(parsed, dict) and isinstance(parsed.get("subtasks"), list):
                for idx, item in enumerate(parsed["subtasks"][:max_subtasks], start=1):
                    if not isinstance(item, dict) or not item.get("objective"):
                        continue
                    title = str(item.get("title") or f"Subtask {idx}").strip()
                    allowed = [str(f).strip() for f in (item.get("allowed_files") or []) if str(f).strip()]
                    specs.append(
                        SubTaskSpec(
                            index=idx,
                            slug=_slugify(title, f"part-{idx}"),
                            title=title,
                            objective=str(item["objective"]).strip(),
                            context=instruction.context,
                            allowed_files=allowed or list(instruction.allowed_files),
                            constraints=[
                                str(c).strip()
                                for c in (item.get("constraints") or instruction.constraints)
                                if str(c).strip()
                            ],
                            acceptance_criteria=[
                                str(a).strip()
                                for a in (item.get("acceptance_criteria") or [])
                                if str(a).strip()
                            ],
                            testing_requirements=[
                                str(t).strip()
                                for t in (item.get("testing_requirements") or instruction.testing_requirements)
                                if str(t).strip()
                            ],
                        )
                    )

        if len(specs) <= 1:
            specs = self._deterministic_fallback(instruction)

        if len(specs) <= 1:
            return []

        out_path = Path(output_dir).resolve()
        out_path.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        for spec in specs:
            fname = f"{spec.index:02d}-{spec.slug}.md"
            fpath = out_path / fname
            fpath.write_text(render_subtask_markdown(spec), encoding="utf-8")
            written.append(fpath)
        return written


DONE_MARKER = "<!-- turtleai:status=done -->"
QUEUE_STATE_FILENAME = "queue_state.json"


def is_subtask_done(path: Path) -> bool:
    """Return True if a micro-task .md file has already been marked completed."""
    if path.name.endswith(".done.md"):
        return True
    if not path.exists():
        return False
    try:
        head = path.read_text(encoding="utf-8", errors="replace")[:200]
    except OSError:
        return False
    return DONE_MARKER in head


def mark_subtask_done(
    path: Path,
    session_id: str,
    modified_files: list[str] | None = None,
) -> Path:
    """Stamp a completed micro-task .md file and rename it to *.done.md."""
    mods = ", ".join(modified_files or []) or "none"
    content = path.read_text(encoding="utf-8", errors="replace")
    if DONE_MARKER not in content[:200]:
        banner = f"{DONE_MARKER}\n> **Status:** ✅ DONE (session `{session_id}`, modified: `{mods}`)\n\n"
        content = banner + content
        path.write_text(content, encoding="utf-8")

    if not path.name.endswith(".done.md") and path.suffix.lower() == ".md":
        done_path = path.with_name(f"{path.stem}.done.md")
        path.rename(done_path)
        return done_path
    return path


def save_queue_state(
    output_dir: Path,
    source_instruction: Path,
    entries: list[dict[str, object]],
) -> Path:
    """Persist micro-task queue progress in output_dir/queue_state.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    state_path = output_dir / QUEUE_STATE_FILENAME
    payload = {
        "source_instruction": str(source_instruction.resolve()),
        "subtasks": entries,
    }
    state_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return state_path


def load_existing_queue(output_dir: Path, source_instruction: Path) -> list[dict[str, object]] | None:
    """Load an existing queue for the same source instruction if it has pending subtasks."""
    state_path = output_dir / QUEUE_STATE_FILENAME
    if not state_path.exists():
        return None
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    if data.get("source_instruction") != str(source_instruction.resolve()):
        return None
    subtasks = data.get("subtasks")
    if not isinstance(subtasks, list) or not subtasks:
        return None

    has_pending = False
    for item in subtasks:
        if not isinstance(item, dict) or not item.get("file"):
            return None
        fpath = output_dir / str(item["file"])
        if not fpath.exists():
            return None
        if not is_subtask_done(fpath) and item.get("status") != "done":
            has_pending = True

    return subtasks if has_pending else None
