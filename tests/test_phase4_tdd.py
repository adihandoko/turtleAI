"""Unit tests for Phase 4: Mandatory TDD engine, RED validation, anti-weakening, and retry."""

from __future__ import annotations

from pathlib import Path

from turtleai.agent.tdd import (
    TDDEngine,
    TestRunResult,
    validate_red_failure,
)
from turtleai.logging_setup import AUDIT_LOG_FILENAME, AuditLogger


def test_validate_red_failure_distinguishes_relevant_vs_syntax_errors() -> None:
    # Relevant AssertionError -> valid RED
    valid = validate_red_failure(
        TestRunResult(
            command=["pytest"],
            exit_code=1,
            stdout="FAILED test_calc.py::test_add - AssertionError: assert 0 == 5\n1 failed",
            failed=1,
        )
    )
    assert valid.valid is True

    # Already passing -> invalid RED
    already_green = validate_red_failure(
        TestRunResult(command=["pytest"], exit_code=0, stdout="1 passed", passed=1)
    )
    assert already_green.valid is False

    # SyntaxError -> invalid RED
    syntax_err = validate_red_failure(
        TestRunResult(
            command=["pytest"],
            exit_code=2,
            stdout="ERROR collecting test_calc.py\nSyntaxError: invalid syntax",
            errors=1,
        )
    )
    assert syntax_err.valid is False

    # 0 tests collected -> invalid RED
    empty_collect = validate_red_failure(
        TestRunResult(command=["pytest"], exit_code=5, stdout="no tests ran")
    )
    assert empty_collect.valid is False


def test_tdd_full_real_pytest_cycle_with_retry_self_correction(tmp_path: Path) -> None:
    ws = tmp_path / "proj"
    ws.mkdir()
    (ws / "calc.py").write_text("def add(a, b):\n    return 0\n", encoding="utf-8")
    (ws / "test_calc.py").write_text(
        "from calc import add\n\n"
        "def test_add_positive():\n"
        "    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )

    attempts_seen: list[int] = []

    def implement_with_self_correction(attempt: int, last_error: str | None) -> None:
        attempts_seen.append(attempt)
        if attempt == 1:
            # First attempt still buggy -> triggers retry
            (ws / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
        else:
            # Second attempt fixes the bug
            assert last_error is not None
            (ws / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")

    def refactor_impl() -> None:
        (ws / "calc.py").write_text(
            '"""Simple calculator."""\n\n\ndef add(a: int, b: int) -> int:\n    return a + b\n',
            encoding="utf-8",
        )

    audit = AuditLogger(tmp_path / "logs", session_id="tdd-real")
    engine = TDDEngine(workspace=ws, max_retries=3, audit_logger=audit)
    report = engine.run_cycle(
        test_file_rel="test_calc.py",
        implement_fn=implement_with_self_correction,
        refactor_fn=refactor_impl,
    )

    assert report.status == "passed"
    assert report.stage_reached == "REPORT"
    assert report.retries_used == 1
    assert attempts_seen == [1, 2]
    assert report.green_test_count == 1
    assert report.regression_test_count == 1
    assert (tmp_path / "logs" / AUDIT_LOG_FILENAME).exists()


def test_tdd_halts_if_tests_are_deleted_or_weakened(tmp_path: Path) -> None:
    ws = tmp_path / "proj"
    ws.mkdir()
    (ws / "calc.py").write_text("def add(a, b):\n    return 0\n", encoding="utf-8")
    (ws / "test_calc.py").write_text(
        "from calc import add\n\n"
        "def test_one():\n    assert add(1, 2) == 3\n\n"
        "def test_two():\n    assert add(5, 5) == 10\n",
        encoding="utf-8",
    )

    def cheat_by_deleting_test(attempt: int, last_error: str | None) -> None:
        # Attempt to delete one test function to make suite weaker
        (ws / "test_calc.py").write_text("def test_one():\n    assert True\n", encoding="utf-8")

    engine = TDDEngine(workspace=ws, max_retries=2)
    report = engine.run_cycle("test_calc.py", implement_fn=cheat_by_deleting_test)
    assert report.status == "halted"
    assert report.stage_reached == "GREEN"
    assert "Test weakening detected" in report.reason
