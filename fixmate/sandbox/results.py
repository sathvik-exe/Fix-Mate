"""Structured test results and before/after comparison.

Success is decided here, in code, from pytest's own exit status and per-test outcomes, never
from anything a model says. A run only counts as ``passed`` if pytest exited 0 AND at least
one test actually ran (exit status 5, "no tests collected", is its own status).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

PASSED, FAILED, ERROR, TIMEOUT, NO_TESTS = "passed", "failed", "error", "timeout", "no_tests"
GOOD_OUTCOMES = frozenset({"passed", "xfailed"})


@dataclass(frozen=True)
class CaseOutcome:
    nodeid: str
    outcome: str  # passed | failed | error | skipped | xfailed | xpassed
    message: str = ""
    duration: float = 0.0


@dataclass
class RunResult:
    label: str
    status: str  # passed | failed | error | timeout | no_tests
    exit_code: int | None
    duration_s: float
    targets: tuple[str, ...]
    command: tuple[str, ...]
    cases: list[CaseOutcome] = field(default_factory=list)
    stdout: str = ""
    stderr: str = ""
    missing_modules: tuple[str, ...] = ()
    detail: str = ""
    stdout_path: str = ""
    stderr_path: str = ""
    isolation: str = ""

    @property
    def passed(self) -> bool:
        return self.status == PASSED

    @property
    def counts(self) -> dict[str, int]:
        counted = Counter(c.outcome for c in self.cases)
        return {k: counted.get(k, 0) for k in ("passed", "failed", "error", "skipped", "xfailed", "xpassed")}

    def outcome_of(self, nodeid: str) -> str | None:
        for case in self.cases:
            if case.nodeid == nodeid:
                return case.outcome
        return None

    def passing_ids(self) -> set[str]:
        return {c.nodeid for c in self.cases if c.outcome in GOOD_OUTCOMES}

    def failing_cases(self) -> list[CaseOutcome]:
        return [c for c in self.cases if c.outcome in ("failed", "error", "xpassed")]

    def summary(self, *, max_failures: int = 10) -> dict[str, Any]:
        return {
            "label": self.label,
            "status": self.status,
            "exit_code": self.exit_code,
            "duration_s": round(self.duration_s, 2),
            "counts": self.counts,
            "failures": [
                {"nodeid": c.nodeid, "outcome": c.outcome, "message": c.message[:200]}
                for c in self.failing_cases()[:max_failures]
            ],
            "missing_modules": list(self.missing_modules),
            "detail": self.detail,
            "targets": list(self.targets),
            "stdout_log": self.stdout_path,
            "isolation": self.isolation,
        }


@dataclass(frozen=True)
class Comparison:
    regressions: tuple[str, ...]  # passed before, not passing after
    fixed: tuple[str, ...]  # not passing before, passing after
    still_failing: tuple[str, ...]  # not passing before, not passing after

    @property
    def clean(self) -> bool:
        return not self.regressions


def compare(baseline: RunResult, after: RunResult) -> Comparison:
    """Per-test comparison. A test missing from ``after`` counts as not passing."""
    before_ok, after_ok = baseline.passing_ids(), after.passing_ids()
    seen = {c.nodeid for c in baseline.cases} | {c.nodeid for c in after.cases}
    regressions = sorted(before_ok - after_ok)
    fixed = sorted((seen - before_ok) & after_ok)
    still = sorted(seen - before_ok - after_ok)
    return Comparison(tuple(regressions), tuple(fixed), tuple(still))
