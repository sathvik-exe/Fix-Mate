"""Tiny pytest plugin that writes a machine-readable result file.

It lives in its own directory so only this one module name (``fixmate_report``) is added to
the test process's PYTHONPATH. It uses the standard library only and is loaded explicitly
with ``-p fixmate_report`` (plugin autoloading is disabled in the sandboxed run).

Why a plugin instead of parsing text or JUnit XML: it gives exact node ids and outcomes,
including collection errors, with no guessing about how class names map back to paths.
"""

from __future__ import annotations

import json
import os

_RESULTS: list[dict] = []
MAX_MESSAGE = 600


def _message(report) -> str:  # noqa: ANN001
    longrepr = getattr(report, "longrepr", None)
    if longrepr is None:
        return ""
    crash = getattr(longrepr, "reprcrash", None)
    text = getattr(crash, "message", None) if crash is not None else None
    if text is None:
        text = str(longrepr)
    return text.strip()[:MAX_MESSAGE]


def pytest_runtest_logreport(report):  # noqa: ANN001
    outcome = report.outcome
    if report.when == "call":
        pass
    elif report.when in ("setup", "teardown") and outcome != "passed":
        outcome = "error" if outcome == "failed" else outcome  # setup/teardown failure is an error
    else:
        return
    if hasattr(report, "wasxfail"):
        outcome = "xfailed" if report.skipped else "xpassed"
    _RESULTS.append(
        {
            "nodeid": report.nodeid,
            "outcome": outcome,
            "when": report.when,
            "duration": round(float(getattr(report, "duration", 0.0)), 4),
            "message": _message(report) if outcome in ("failed", "error", "skipped") else "",
        }
    )


def pytest_collectreport(report):  # noqa: ANN001
    if report.failed:
        _RESULTS.append(
            {
                "nodeid": report.nodeid or "<collection>",
                "outcome": "error",
                "when": "collect",
                "duration": 0.0,
                "message": _message(report),
            }
        )


def pytest_sessionfinish(session, exitstatus):  # noqa: ANN001
    path = os.environ.get("FIXMATE_REPORT_PATH")
    if not path:
        return
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump({"exitstatus": int(exitstatus), "tests": _RESULTS}, handle)
    os.replace(tmp, path)
