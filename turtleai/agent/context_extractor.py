"""Deterministic local code search and targeted context extraction (0 LLM tokens)."""

from __future__ import annotations

import re
from pathlib import Path

IGNORED_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".venv",
    "venv",
    "node_modules",
    "bin",
    "models",
    "logs",
}

CODE_EXTENSIONS = {
    ".go",
    ".py",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".rs",
    ".java",
    ".c",
    ".h",
    ".cpp",
    ".sql",
    ".yaml",
    ".yml",
    ".toml",
    ".json",
    ".md",
    ".sh",
    ".html",
}

_ERROR_LOC_PATTERNS = (
    # Go / compiler / grep style: path/to/file.go:123 or file.go:123:45
    re.compile(r"([A-Za-z0-9_./-]+\.[A-Za-z0-9]+):(\d+)"),
    # Python traceback style: File "path/to/file.py", line 42
    re.compile(r'File "([^"]+)", line (\d+)'),
)

_OUTLINE_PATTERNS = (
    re.compile(r"^\s*(?:func|type)\s+[A-Za-z0-9_(*]"),
    re.compile(r"^\s*(?:async\s+)?(?:def|class)\s+[A-Za-z0-9_]"),
)

_BACKTICK_TOKEN_RE = re.compile(r"`([A-Za-z0-9_./-]{3,80})`")
_CAMEL_OR_SNAKE_RE = re.compile(r"\b(?:[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*|[a-z]+_[a-z0-9_]+)\b")


def _iter_searchable_files(workspace: Path, target: Path, max_files: int = 400) -> list[Path]:
    if target.is_file():
        return [target]
    files: list[Path] = []
    for path in sorted(target.rglob("*")):
        if len(files) >= max_files:
            break
        try:
            rel_parts = path.relative_to(workspace).parts
        except ValueError:
            continue
        if any(part in IGNORED_DIRS for part in rel_parts):
            continue
        if not path.is_file():
            continue
        if path.suffix.lower() not in CODE_EXTENSIONS and path.name not in ("Makefile", "Dockerfile"):
            continue
        files.append(path)
    return files


def _read_text_safe(path: Path, max_bytes: int = 512_000) -> str | None:
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    if b"\x00" in raw[:4096]:
        return None
    if len(raw) > max_bytes:
        raw = raw[:max_bytes]
    return raw.decode("utf-8", errors="replace")


def search_workspace(
    workspace: Path,
    query: str,
    rel_path: str = ".",
    max_results: int = 20,
) -> list[str]:
    """Deterministically search workspace text files and return `file:line: content` hits."""
    root = workspace.resolve()
    target = (root / rel_path).resolve()
    if not target.is_relative_to(root) or not target.exists():
        return []

    needle = query.strip().lower()
    if not needle:
        return []

    hits: list[str] = []
    for file_path in _iter_searchable_files(root, target):
        text = _read_text_safe(file_path)
        if text is None:
            continue
        rel_str = str(file_path.relative_to(root))
        for line_no, line in enumerate(text.splitlines(), start=1):
            if needle in line.lower():
                preview = line.strip()[:160]
                hits.append(f"{rel_str}:{line_no}: {preview}")
                if len(hits) >= max_results:
                    return hits
    return hits


def _format_window(rel_path: str, lines: list[str], center_line: int, radius: int = 12) -> str:
    total = len(lines)
    start = max(1, center_line - radius)
    end = min(total, center_line + radius)
    body = "\n".join(f"{idx}: {lines[idx - 1]}" for idx in range(start, end + 1))
    return f"[{rel_path} lines {start}-{end} of {total}]\n{body}"


def _extract_candidate_symbols(text: str) -> list[str]:
    seen: set[str] = set()
    symbols: list[str] = []
    for match in _BACKTICK_TOKEN_RE.findall(text):
        token = match.strip()
        if token and token not in seen and " " not in token:
            seen.add(token)
            symbols.append(token)
    for match in _CAMEL_OR_SNAKE_RE.findall(text):
        if match not in seen and len(match) >= 4:
            seen.add(match)
            symbols.append(match)
    return symbols[:12]


def _extract_file_outline(rel_path: str, text: str, max_entries: int = 30) -> str:
    lines = text.splitlines()
    entries: list[str] = []
    for idx, line in enumerate(lines, start=1):
        if any(pat.match(line) for pat in _OUTLINE_PATTERNS):
            entries.append(f"L{idx}: {line.strip()[:120]}")
            if len(entries) >= max_entries:
                break
    if not entries:
        return ""
    return f"[{rel_path} outline ({len(lines)} lines)]\n" + "\n".join(entries)


def extract_targeted_context(
    workspace: Path,
    objective: str,
    step_text: str,
    allowed_files: list[str] | None = None,
    last_error: str | None = None,
    max_chars: int = 3500,
) -> str:
    """Extract only relevant code snippets (error locations, matching symbols, outlines) within budget.

    Runs 100% locally with zero LLM tokens so cloud calls never receive full large files.
    """
    root = workspace.resolve()
    chunks: list[str] = []
    used_chars = 0
    seen_windows: set[tuple[str, int]] = set()

    def _append_chunk(chunk: str) -> bool:
        nonlocal used_chars
        if not chunk:
            return False
        remaining = max_chars - used_chars
        if remaining <= 80:
            return False
        clipped = chunk[:remaining]
        chunks.append(clipped)
        used_chars += len(clipped) + 2
        return True

    # 1) Highest priority: exact file:line references from compiler/test errors
    if last_error:
        for pat in _ERROR_LOC_PATTERNS:
            for rel_str, line_str in pat.findall(last_error):
                candidate = (root / rel_str.lstrip("./")).resolve()
                if not candidate.is_relative_to(root) or not candidate.is_file():
                    continue
                line_no = int(line_str)
                norm_rel = str(candidate.relative_to(root))
                key = (norm_rel, line_no // 10)
                if key in seen_windows:
                    continue
                text = _read_text_safe(candidate)
                if text is None:
                    continue
                seen_windows.add(key)
                _append_chunk(_format_window(norm_rel, text.splitlines(), line_no, radius=15))

    # 2) Candidate symbols from current step and objective
    symbols = _extract_candidate_symbols(f"{step_text}\n{objective[:800]}")
    scope_paths: list[Path] = []
    for raw in allowed_files or []:
        cleaned = raw.strip().lstrip("./")
        if not cleaned:
            continue
        p = (root / cleaned).resolve()
        if p.is_relative_to(root) and p.exists():
            scope_paths.extend(_iter_searchable_files(root, p, max_files=30))
    if not scope_paths:
        scope_paths = _iter_searchable_files(root, root, max_files=60)

    for sym in symbols:
        if used_chars >= max_chars - 120:
            break
        sym_lower = sym.lower()
        for fpath in scope_paths:
            if used_chars >= max_chars - 120:
                break
            text = _read_text_safe(fpath)
            if text is None:
                continue
            lines = text.splitlines()
            norm_rel = str(fpath.relative_to(root))
            for idx, line in enumerate(lines, start=1):
                if sym_lower in line.lower():
                    key = (norm_rel, idx // 15)
                    if key not in seen_windows:
                        seen_windows.add(key)
                        _append_chunk(_format_window(norm_rel, lines, idx, radius=10))
                    break

    # 3) Fallback: compact outline of primary allowed files if budget remains and no snippets matched
    if not chunks and scope_paths:
        for fpath in scope_paths[:3]:
            text = _read_text_safe(fpath)
            if text is None:
                continue
            norm_rel = str(fpath.relative_to(root))
            outline = _extract_file_outline(norm_rel, text, max_entries=25)
            if outline:
                _append_chunk(outline)

    return "\n\n".join(chunks)
