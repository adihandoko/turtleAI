"""Instruction parser and step-by-step task planner (Phase 3)."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from turtleai.runtime.gemini_assist import GeminiAssistClient
from turtleai.runtime.llama_runtime import LlamaRuntime

SECTION_ALIASES: dict[str, tuple[str, ...]] = {
    "objective": ("objective", "goal", "tujuan", "tujuan pekerjaan", "task"),
    "context": ("context", "konteks", "konteks project", "background"),
    "allowed_files": ("allowed files", "file yang boleh diubah", "scope", "target files"),
    "constraints": ("constraints", "batasan", "batasan teknis", "rules"),
    "acceptance_criteria": ("acceptance criteria", "kriteria penerimaan", "done criteria"),
    "testing_requirements": ("testing requirements", "testing", "pengujian", "kebutuhan testing"),
}


class InstructionParseError(Exception):
    """Raised when an instruction file cannot be read or parsed."""


class ParsedInstruction(BaseModel):
    """Structured representation of a TXT or Markdown instruction file."""

    source_path: str
    raw_text: str
    objective: str
    context: str = ""
    allowed_files: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    acceptance_criteria: list[str] = Field(default_factory=list)
    testing_requirements: list[str] = Field(default_factory=list)


class PlanStep(BaseModel):
    """A single small, sequential stage in an execution plan."""

    step_id: int = Field(ge=1)
    title: str
    description: str
    status: str = "pending"


class ExecutionPlan(BaseModel):
    """Ordered plan generated from parsed instructions and workspace analysis."""

    objective: str
    workspace_files: list[str] = Field(default_factory=list)
    steps: list[PlanStep] = Field(default_factory=list)


def _match_section_key(heading: str) -> str | None:
    normalized = re.sub(r"^[#\s\-*0-9.]+", "", heading).strip().rstrip(":").lower()
    for key, aliases in SECTION_ALIASES.items():
        if normalized in aliases:
            return key
    return None


def _extract_bullets(text: str) -> list[str]:
    items: list[str] = []
    for line in text.splitlines():
        cleaned = re.sub(r"^\s*(?:[-*+]|\d+[.)])\s+", "", line).strip()
        if cleaned:
            items.append(cleaned)
    return items


def parse_instruction_file(path: str | Path) -> ParsedInstruction:
    """Parse a .txt or .md instruction file into structured fields."""
    file_path = Path(path)
    if not file_path.exists() or not file_path.is_file():
        raise InstructionParseError(f"Instruction file not found: {file_path}")
    if file_path.suffix.lower() not in {".txt", ".md"}:
        raise InstructionParseError(
            f"Unsupported instruction format '{file_path.suffix}'. Expected .txt or .md."
        )

    raw_text = file_path.read_text(encoding="utf-8").strip()
    if not raw_text:
        raise InstructionParseError(f"Instruction file is empty: {file_path}")

    buckets: dict[str, list[str]] = {k: [] for k in SECTION_ALIASES}
    current_section: str | None = None
    unsectioned: list[str] = []

    for line in raw_text.splitlines():
        stripped = line.strip()
        is_heading = stripped.startswith("#") or (
            stripped.endswith(":") and len(stripped) <= 60 and not stripped.startswith("-")
        )
        if is_heading:
            matched = _match_section_key(stripped)
            if matched is not None:
                current_section = matched
                continue
        if current_section is not None:
            buckets[current_section].append(line)
        else:
            unsectioned.append(line)

    objective_text = "\n".join(buckets["objective"]).strip()
    if not objective_text:
        objective_text = "\n".join(unsectioned).strip() or raw_text.splitlines()[0].strip()

    return ParsedInstruction(
        source_path=str(file_path),
        raw_text=raw_text,
        objective=objective_text,
        context="\n".join(buckets["context"]).strip(),
        allowed_files=_extract_bullets("\n".join(buckets["allowed_files"])),
        constraints=_extract_bullets("\n".join(buckets["constraints"])),
        acceptance_criteria=_extract_bullets("\n".join(buckets["acceptance_criteria"])),
        testing_requirements=_extract_bullets("\n".join(buckets["testing_requirements"])),
    )


def scan_workspace_files(workspace: str | Path, max_files: int = 100) -> list[str]:
    """List relative file paths inside workspace, skipping VCS and cache dirs."""
    root = Path(workspace).resolve()
    if not root.exists() or not root.is_dir():
        return []

    ignored_dirs = {".git", "__pycache__", ".pytest_cache", ".venv", "venv", "node_modules"}
    found: list[str] = []
    for path in sorted(root.rglob("*")):
        if len(found) >= max_files:
            break
        if any(part in ignored_dirs for part in path.relative_to(root).parts):
            continue
        if path.is_file():
            found.append(str(path.relative_to(root)))
    return found


def _extract_json_block(text: str) -> Any | None:
    """Extract first valid JSON object or array from model text if present."""
    stripped = text.strip()
    if not stripped:
        return None

    # 1) Try parsing the full text as raw JSON first (avoids matching inner ``` fences inside JSON strings)
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass

    # 2) If wrapped in an outer markdown fence (starts with ```), strip only the outer fence
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            inner = "\n".join(lines[1:-1]).strip()
            try:
                return json.loads(inner)
            except json.JSONDecodeError:
                pass

    # 3) Scan for valid JSON objects/arrays via raw_decode
    decoder = json.JSONDecoder()
    for target_char in ("{", "["):
        pos = 0
        while True:
            idx = stripped.find(target_char, pos)
            if idx == -1:
                break
            try:
                obj, _ = decoder.raw_decode(stripped, idx)
                return obj
            except json.JSONDecodeError:
                pos = idx + 1
    return None


class TaskPlanner:
    """Parses instruction files, analyzes workspace, and decomposes work into small steps."""

    def __init__(
        self,
        runtime: LlamaRuntime | None = None,
        max_cores: int = 1,
        cpu_duty_cycle: float = 1.0,
        assist_client: GeminiAssistClient | None = None,
        emit_fn: Callable[[str], None] | None = None,
    ) -> None:
        self.runtime = runtime
        self.max_cores = max_cores
        self.cpu_duty_cycle = cpu_duty_cycle
        self.assist_client = assist_client
        self.emit_fn = emit_fn

    def _default_steps(self, instruction: ParsedInstruction) -> list[PlanStep]:
        steps = [
            PlanStep(
                step_id=1,
                title="Inspect workspace structure",
                description="Review relevant project files and understand current behavior.",
            ),
            PlanStep(
                step_id=2,
                title="Implement requested changes",
                description=f"Address objective: {instruction.objective[:200]}",
            ),
            PlanStep(
                step_id=3,
                title="Run verification tests",
                description="Execute local tests and confirm acceptance criteria are met.",
            ),
        ]
        return steps

    def plan(
        self,
        instruction: ParsedInstruction,
        workspace: str | Path,
        max_steps: int = 8,
    ) -> ExecutionPlan:
        """Create an ordered, small-step execution plan for the given instruction."""
        workspace_files = scan_workspace_files(workspace)

        prompt = (
            "You are TurtleAI Planner. Break the task into 3-5 small sequential steps.\n"
            "Return ONLY valid JSON: {\"steps\": [{\"title\": \"...\", \"description\": \"...\"}]}\n"
            f"Objective:\n{instruction.objective[:1500]}\n"
            f"Context:\n{instruction.context[:400]}\n"
            f"Allowed files: {instruction.allowed_files[:15]}\n"
            f"Workspace files: {workspace_files[:20]}\n"
        )

        raw_plan_text: str | None = None
        if (
            self.assist_client is not None
            and self.assist_client.is_active
            and self.assist_client.config.use_for_planning
        ):
            if self.emit_fn:
                self.emit_fn(f"[assist] Asking {self.assist_client.provider_label} for plan...")
            try:
                raw_plan_text = self.assist_client.ask(prompt, reason="planning")
            except Exception as exc:
                if self.emit_fn:
                    self.emit_fn(
                        f"[assist] {self.assist_client.provider_label} failed ({exc}); falling back to local model..."
                    )
                raw_plan_text = None

        if raw_plan_text is None and self.runtime is not None:
            try:
                result = self.runtime.generate(
                    prompt=prompt,
                    max_tokens=256,
                    max_cores=self.max_cores,
                    cpu_duty_cycle=self.cpu_duty_cycle,
                )
                raw_plan_text = result.text
            except Exception:
                raw_plan_text = None

        if raw_plan_text is not None:
            parsed_json = _extract_json_block(raw_plan_text)
            if isinstance(parsed_json, dict) and isinstance(parsed_json.get("steps"), list):
                steps: list[PlanStep] = []
                for idx, item in enumerate(parsed_json["steps"][:max_steps], start=1):
                    if isinstance(item, dict) and item.get("title"):
                        steps.append(
                            PlanStep(
                                step_id=idx,
                                title=str(item["title"]).strip(),
                                description=str(item.get("description", item["title"])).strip(),
                            )
                        )
                if steps:
                    return ExecutionPlan(
                        objective=instruction.objective,
                        workspace_files=workspace_files,
                        steps=steps,
                    )

        return ExecutionPlan(
            objective=instruction.objective,
            workspace_files=workspace_files,
            steps=self._default_steps(instruction),
        )
