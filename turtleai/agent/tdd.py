"""Mandatory TDD workflow engine: RED -> GREEN -> REFACTOR -> REGRESSION -> REPORT (Phase 4)."""

from __future__ import annotations

import os
import re
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from turtleai.logging_setup import AuditLogger

TDDStage = Literal["RED", "GREEN", "REFACTOR", "REGRESSION", "REPORT"]

INVALID_RED_SIGNATURES = (
    "SyntaxError:",
    "IndentationError:",
    "TabError:",
    "ModuleNotFoundError: No module named 'pytest'",
    "ERROR collecting",
    "INTERNALERROR>",
    "usage: pytest",
)

RELEVANT_RED_SIGNATURES = (
    "AssertionError",
    "assert ",
    "ImportError",
    "AttributeError",
    "NameError",
    "NotImplementedError",
    "TypeError",
    "ValueError",
    "KeyError",
    "FAILED ",
)


class TDDViolationError(Exception):
    """Raised when mandatory TDD rules are violated and the stage must halt."""


class TestRunResult(BaseModel):
    """Structured outcome of a single pytest invocation."""

    __test__ = False

    command: list[str]
    exit_code: int
    stdout: str = ""
    stderr: str = ""
    passed: int = 0
    failed: int = 0
    errors: int = 0

    @property
    def combined_output(self) -> str:
        return (self.stdout + "\n" + self.stderr).strip()

    @property
    def total_executed(self) -> int:
        return self.passed + self.failed + self.errors


class RedValidationResult(BaseModel):
    """Assessment of whether a RED phase test failure is valid."""

    valid: bool
    reason: str


class TDDReport(BaseModel):
    """Structured final report for a single TDD cycle."""

    stage_reached: TDDStage
    status: Literal["passed", "halted", "failed"]
    reason: str
    red_test_count: int = 0
    green_test_count: int = 0
    regression_test_count: int = 0
    retries_used: int = 0
    stage_logs: list[dict[str, object]] = Field(default_factory=list)


def parse_pytest_counts(output: str) -> tuple[int, int, int]:
    """Extract (passed, failed, errors) counts from pytest summary output."""
    passed = 0
    failed = 0
    errors = 0
    m_pass = re.search(r"(\d+)\s+passed", output)
    m_fail = re.search(r"(\d+)\s+failed", output)
    m_err = re.search(r"(\d+)\s+error", output)
    if m_pass:
        passed = int(m_pass.group(1))
    if m_fail:
        failed = int(m_fail.group(1))
    if m_err:
        errors = int(m_err.group(1))
    return passed, failed, errors


def count_test_functions(test_file: Path) -> int:
    """Count `def test_*` functions in a Python test file to detect test deletion/weakening."""
    if not test_file.exists() or not test_file.is_file():
        return 0
    text = test_file.read_text(encoding="utf-8")
    return len(re.findall(r"^\s*(?:async\s+)?def\s+test_[A-Za-z0-9_]+\s*\(", text, flags=re.MULTILINE))


def validate_red_failure(result: TestRunResult) -> RedValidationResult:
    """Verify that RED test actually failed for a relevant domain/assertion reason."""
    if result.exit_code == 0:
        return RedValidationResult(
            valid=False,
            reason="RED phase test passed unexpectedly; a failing test is required before implementation.",
        )
    if result.exit_code == 5:
        return RedValidationResult(
            valid=False,
            reason="RED phase collected 0 tests (pytest exit code 5).",
        )
    if result.exit_code in (2, 3, 4):
        return RedValidationResult(
            valid=False,
            reason=f"RED phase failed due to collection/environment/usage error (pytest exit code {result.exit_code}).",
        )

    combined = result.combined_output
    for bad_sig in INVALID_RED_SIGNATURES:
        if bad_sig in combined:
            return RedValidationResult(
                valid=False,
                reason=f"RED phase failed due to syntax/environment error ({bad_sig}), not a valid feature failure.",
            )

    if result.errors > 0 and result.failed == 0:
        return RedValidationResult(
            valid=False,
            reason="RED phase produced test setup/collection errors without a relevant assertion/test failure.",
        )

    if any(sig in combined for sig in RELEVANT_RED_SIGNATURES) or result.failed > 0:
        return RedValidationResult(
            valid=True,
            reason="RED phase failed for a relevant assertion/feature reason.",
        )

    return RedValidationResult(
        valid=False,
        reason="RED phase failure reason could not be verified as relevant.",
    )


def default_pytest_runner(
    workspace: Path,
    target_args: list[str],
    timeout_seconds: int = 120,
) -> TestRunResult:
    """Run pytest with shell=False inside workspace and parse summary counts."""
    argv = ["pytest", "-q", "-o", "cache_dir=/tmp/turtleai_pytest_cache", *target_args]
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        argv,
        shell=False,
        cwd=workspace,
        env=env,
        capture_output=True,
        stdin=subprocess.DEVNULL,
        timeout=timeout_seconds,
        check=False,
    )
    stdout = proc.stdout.decode("utf-8", errors="replace")
    stderr = proc.stderr.decode("utf-8", errors="replace")
    passed, failed, errors = parse_pytest_counts(stdout + "\n" + stderr)
    return TestRunResult(
        command=argv,
        exit_code=proc.returncode,
        stdout=stdout,
        stderr=stderr,
        passed=passed,
        failed=failed,
        errors=errors,
    )


class TDDEngine:
    """Enforces RED -> GREEN -> REFACTOR -> REGRESSION -> REPORT cycles with retry/self-correction."""

    def __init__(
        self,
        workspace: str | Path,
        max_retries: int = 3,
        test_runner: Callable[[Path, list[str]], TestRunResult] | None = None,
        audit_logger: AuditLogger | None = None,
    ) -> None:
        self.workspace = Path(workspace).resolve()
        self.max_retries = max_retries
        self.test_runner = test_runner or (lambda ws, args: default_pytest_runner(ws, args))
        self.audit_logger = audit_logger

    def _audit(self, stage: TDDStage, payload: dict[str, object]) -> None:
        if self.audit_logger is not None:
            self.audit_logger.record(event_type=f"tdd_{stage.lower()}", phase="tdd", payload=payload)

    def _verify_tests_not_weakened(self, test_file: Path, baseline_count: int) -> None:
        current_count = count_test_functions(test_file)
        if current_count < baseline_count:
            raise TDDViolationError(
                f"Test weakening detected in '{test_file.name}': "
                f"test count dropped from {baseline_count} to {current_count}."
            )

    def run_cycle(
        self,
        test_file_rel: str,
        implement_fn: Callable[[int, str | None], None],
        refactor_fn: Callable[[], None] | None = None,
        regression_targets: list[str] | None = None,
    ) -> TDDReport:
        """Execute a full mandatory TDD cycle and return a structured TDDReport.

        1. RED: Run `test_file_rel` and verify it fails for a relevant reason.
        2. GREEN: Call `implement_fn(attempt, last_error)` and re-run `test_file_rel`
           with up to `max_retries` self-correction attempts.
        3. REFACTOR: Optionally call `refactor_fn()` and verify `test_file_rel` still passes.
        4. REGRESSION: Run related/full regression tests and verify 0 failures.
        5. REPORT: Record and return final structured TDDReport.
        """
        test_file = (self.workspace / test_file_rel).resolve()
        if not test_file.is_relative_to(self.workspace) or not test_file.exists():
            return TDDReport(
                stage_reached="RED",
                status="halted",
                reason=f"Cannot start TDD: test file '{test_file_rel}' does not exist inside workspace.",
            )

        stage_logs: list[dict[str, object]] = []
        baseline_test_funcs = count_test_functions(test_file)
        if baseline_test_funcs == 0:
            return TDDReport(
                stage_reached="RED",
                status="halted",
                reason=f"Cannot start TDD: no `def test_*` functions found in '{test_file_rel}'.",
            )

        # 1. RED
        red_res = self.test_runner(self.workspace, [test_file_rel])
        red_check = validate_red_failure(red_res)
        stage_logs.append({"stage": "RED", "exit_code": red_res.exit_code, "valid": red_check.valid, "reason": red_check.reason})
        self._audit("RED", stage_logs[-1])

        if not red_check.valid:
            return TDDReport(
                stage_reached="RED",
                status="halted",
                reason=red_check.reason,
                red_test_count=baseline_test_funcs,
                stage_logs=stage_logs,
            )

        # 2. GREEN (with retry & self-correction)
        green_res: TestRunResult | None = None
        last_error: str | None = red_res.combined_output
        retries_used = 0
        for attempt in range(1, self.max_retries + 1):
            implement_fn(attempt, last_error)
            try:
                self._verify_tests_not_weakened(test_file, baseline_test_funcs)
            except TDDViolationError as exc:
                stage_logs.append({"stage": "GREEN", "attempt": attempt, "violation": str(exc)})
                self._audit("GREEN", stage_logs[-1])
                return TDDReport(
                    stage_reached="GREEN",
                    status="halted",
                    reason=str(exc),
                    red_test_count=baseline_test_funcs,
                    retries_used=attempt - 1,
                    stage_logs=stage_logs,
                )

            green_res = self.test_runner(self.workspace, [test_file_rel])
            stage_logs.append({
                "stage": "GREEN",
                "attempt": attempt,
                "exit_code": green_res.exit_code,
                "passed": green_res.passed,
                "failed": green_res.failed,
            })
            self._audit("GREEN", stage_logs[-1])

            if green_res.exit_code == 0 and green_res.passed >= baseline_test_funcs:
                retries_used = attempt - 1
                break

            last_error = green_res.combined_output
            retries_used = attempt
        else:
            return TDDReport(
                stage_reached="GREEN",
                status="failed",
                reason=f"GREEN phase failed after {self.max_retries} attempt(s).",
                red_test_count=baseline_test_funcs,
                green_test_count=green_res.passed if green_res else 0,
                retries_used=retries_used,
                stage_logs=stage_logs,
            )

        # 3. REFACTOR
        if refactor_fn is not None:
            refactor_fn()
            try:
                self._verify_tests_not_weakened(test_file, baseline_test_funcs)
            except TDDViolationError as exc:
                stage_logs.append({"stage": "REFACTOR", "violation": str(exc)})
                self._audit("REFACTOR", stage_logs[-1])
                return TDDReport(
                    stage_reached="REFACTOR",
                    status="halted",
                    reason=str(exc),
                    red_test_count=baseline_test_funcs,
                    green_test_count=green_res.passed if green_res else 0,
                    retries_used=retries_used,
                    stage_logs=stage_logs,
                )

            ref_res = self.test_runner(self.workspace, [test_file_rel])
            stage_logs.append({"stage": "REFACTOR", "exit_code": ref_res.exit_code, "passed": ref_res.passed})
            self._audit("REFACTOR", stage_logs[-1])
            if ref_res.exit_code != 0:
                return TDDReport(
                    stage_reached="REFACTOR",
                    status="failed",
                    reason="REFACTOR phase broke previously passing tests.",
                    red_test_count=baseline_test_funcs,
                    green_test_count=green_res.passed if green_res else 0,
                    retries_used=retries_used,
                    stage_logs=stage_logs,
                )

        # 4. REGRESSION
        reg_args = regression_targets if regression_targets is not None else []
        reg_res = self.test_runner(self.workspace, reg_args)
        stage_logs.append({
            "stage": "REGRESSION",
            "exit_code": reg_res.exit_code,
            "passed": reg_res.passed,
            "failed": reg_res.failed,
        })
        self._audit("REGRESSION", stage_logs[-1])
        if reg_res.exit_code != 0:
            return TDDReport(
                stage_reached="REGRESSION",
                status="failed",
                reason=f"REGRESSION suite failed with exit code {reg_res.exit_code}.",
                red_test_count=baseline_test_funcs,
                green_test_count=green_res.passed if green_res else 0,
                regression_test_count=reg_res.passed,
                retries_used=retries_used,
                stage_logs=stage_logs,
            )

        # 5. REPORT
        report = TDDReport(
            stage_reached="REPORT",
            status="passed",
            reason="TDD cycle completed: RED -> GREEN -> REFACTOR -> REGRESSION -> REPORT.",
            red_test_count=baseline_test_funcs,
            green_test_count=green_res.passed if green_res else 0,
            regression_test_count=reg_res.passed,
            retries_used=retries_used,
            stage_logs=stage_logs,
        )
        self._audit("REPORT", report.model_dump())
        return report
