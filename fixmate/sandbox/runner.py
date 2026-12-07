"""Restricted local pytest runner.

READ THIS FIRST: this is NOT a sandbox. Docker is unavailable on this machine, so test code
runs as an ordinary child process with the developer's own privileges. What the runner DOES:

  * runs from a disposable git worktree (see ``workspace.py``), never the original repository,
  * starts the process with a SCRUBBED environment: only a short allow-list of variables, no
    API keys, no SIE_* / LLM_* values, and HOME/TEMP redirected to a per-run directory,
  * runs a FIXED argv (``python -m pytest <targets> ...``) with no shell,
  * enforces a wall-clock timeout and kills the WHOLE process tree on expiry,
  * caps captured output and never leaves the child attached to a console or stdin,
  * resolves the repository's own modules from the workspace via PYTHONPATH, so nothing needs
    to be pip-installed into the shared virtual environment.

What it does NOT do: block network access, confine file reads/writes to the workspace, limit
CPU or memory, or stop code from touching other files the user can touch. Therefore callers must
only run repositories they trust (``sandbox.trusted_repos``) and only after a human approved the
patch. Third-party packages the repository needs must already exist in the shared venv; missing
ones are reported as ``missing_modules`` instead of being installed.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from fixmate.config import RepoTestProfile
from fixmate.errors import FixMateError
from fixmate.sandbox.results import (
    ERROR,
    FAILED,
    NO_TESTS,
    PASSED,
    TIMEOUT,
    CaseOutcome,
    RunResult,
)

ISOLATION_LABEL = "restricted-local (scrubbed env + timeout; no network or filesystem confinement)"
PLUGIN_DIR = Path(__file__).resolve().parent / "plugin"
_SAFE_ENV = ("SYSTEMROOT", "SystemRoot", "WINDIR", "PATHEXT", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "OS")
_MISSING_MODULE = re.compile(r"ModuleNotFoundError: No module named '([\w.]+)'")
_TARGET = re.compile(r"^[\w./\\\-\[\]:,<>=() +'\"%@#~]+$")  # node ids and paths; no shell syntax is ever interpreted
PYTEST_NO_TESTS = 5
KILL_WAIT_S = 15


class RunnerError(FixMateError):
    """The runner refused to start or could not launch the process."""


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = limit // 5
    return f"{text[:head]}\n... [{len(text) - limit} characters omitted] ...\n{text[-(limit - head):]}"


def scrubbed_environment(
    *, workspace: Path, temp_dir: Path, report_path: Path, python_exe: str, profile: RepoTestProfile,
    parent_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build the child environment from an allow-list. No inherited secrets can reach it."""
    parent = parent_env if parent_env is not None else os.environ
    env = {name: parent[name] for name in _SAFE_ENV if name in parent}
    system_root = env.get("SYSTEMROOT") or env.get("SystemRoot") or ""
    path_parts = [str(Path(python_exe).parent)]
    if system_root:
        path_parts += [str(Path(system_root) / "System32"), system_root]
    env["PATH"] = os.pathsep.join(path_parts)
    for name in ("TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE"):
        env[name] = str(temp_dir)
    extra = [str(workspace), str(PLUGIN_DIR), *[str((workspace / p)) for p in profile.pythonpath]]
    env["PYTHONPATH"] = os.pathsep.join(extra)
    env.update(
        {
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUTF8": "1",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONHASHSEED": "0",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "NO_COLOR": "1",
            "CI": "1",
            "FIXMATE_REPORT_PATH": str(report_path),
        }
    )
    return env


def _kill_tree(process: subprocess.Popen[bytes]) -> None:
    """Kill the child and everything it started."""
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True, check=False, timeout=30
        )
    else:  # pragma: no cover - exercised on POSIX only
        import signal

        try:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    try:
        process.kill()
    except OSError:
        pass


class PytestRunner:
    def __init__(
        self,
        workspace: Path,
        log_dir: Path,
        *,
        profile: RepoTestProfile = RepoTestProfile(),
        timeout_s: int = 300,
        max_output_chars: int = 20000,
        python_exe: str | None = None,
        on_event: Callable[[str, dict], None] | None = None,
    ) -> None:
        self._workspace = Path(workspace).resolve()
        self._log_dir = Path(log_dir)
        self._profile = profile
        self._timeout = timeout_s
        self._limit = max_output_chars
        self._python = python_exe or sys.executable
        self._on_event = on_event or (lambda name, data: None)
        self._counter = 0

    @staticmethod
    def validate_targets(targets: Sequence[str]) -> list[str]:
        cleaned: list[str] = []
        for target in targets:
            if not target or target.startswith("-") or not _TARGET.match(target) or ".." in target.split("::")[0].replace("\\", "/").split("/"):
                raise RunnerError(f"invalid test target '{target[:60]}'")
            cleaned.append(target)
        if not cleaned:
            raise RunnerError("no test targets given")
        return cleaned

    def _config_file(self, scratch: Path) -> Path:
        """The repository's OWN pytest config, or an empty one.

        Without this, pytest walks up from the workspace and can adopt an unrelated config
        higher in the tree (for example FixMate's own pyproject.toml), changing node ids and
        options. Pinning ``-c`` and ``--rootdir`` keeps every run scoped to the target repository.
        """
        candidates = (
            ("pytest.ini", None),
            (".pytest.ini", None),
            ("pyproject.toml", "[tool.pytest.ini_options]"),
            ("tox.ini", "[pytest]"),
            ("setup.cfg", "[tool:pytest]"),
        )
        for name, marker in candidates:
            path = self._workspace / name
            if path.is_file():
                if marker is None:
                    return path
                try:
                    if marker in path.read_text(encoding="utf-8", errors="replace"):
                        return path
                except OSError:
                    continue
        # The fallback config lives INSIDE the disposable workspace. An ini file elsewhere (it used to be
        # in the shared data/ tree) makes pytest scan directories between the two locations, including
        # other runs' workspaces, which parallel runs delete concurrently: "ERROR collecting test session".
        empty = self._workspace / ".fixmate-pytest.ini"
        empty.write_text("[pytest]\n", encoding="utf-8")
        return empty

    def build_argv(self, targets: Sequence[str], scratch: Path | None = None) -> list[str]:
        argv = [self._python, "-m", "pytest", "-p", "fixmate_report", "-p", "no:cacheprovider", "--tb=short", "-q"]
        if scratch is not None:
            argv += [
                "-c", str(self._config_file(scratch)),
                f"--rootdir={self._workspace}",
                f"--confcutdir={self._workspace}",  # never look for conftest.py above the workspace
            ]
        if self._profile.noconftest:
            argv.append("--noconftest")
        argv.extend(self._profile.pytest_args)
        argv.extend(targets)
        return argv

    def run(self, targets: Sequence[str], *, label: str) -> RunResult:
        targets = self.validate_targets(targets)
        self._counter += 1
        safe_label = re.sub(r"[^A-Za-z0-9_-]", "_", label)[:40]
        stem = f"{self._counter:02d}-{safe_label}"
        run_dir = self._log_dir / "test-runs"
        temp_dir = run_dir / f"{stem}-tmp"
        temp_dir.mkdir(parents=True, exist_ok=True)
        stdout_path, stderr_path = run_dir / f"{stem}.stdout.txt", run_dir / f"{stem}.stderr.txt"
        report_path = run_dir / f"{stem}.report.json"
        argv = self.build_argv(targets, temp_dir)
        env = scrubbed_environment(
            workspace=self._workspace,
            temp_dir=temp_dir,
            report_path=report_path,
            python_exe=self._python,
            profile=self._profile,
        )
        self._on_event(
            "test.run.start",
            {"label": label, "argv": argv, "cwd": str(self._workspace), "env_names": sorted(env), "timeout_s": self._timeout},
        )
        creation = (subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW) if os.name == "nt" else 0
        started = time.monotonic()
        timed_out = False
        exit_code: int | None = None
        try:
            with stdout_path.open("wb") as out, stderr_path.open("wb") as err:
                process = subprocess.Popen(  # noqa: S603 - fixed argv, no shell
                    argv,
                    cwd=str(self._workspace),
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=err,
                    creationflags=creation,
                    start_new_session=(os.name != "nt"),
                )
                try:
                    exit_code = process.wait(timeout=self._timeout)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    _kill_tree(process)
                    try:
                        process.wait(timeout=KILL_WAIT_S)
                    except subprocess.TimeoutExpired:
                        pass
        except OSError as exc:
            raise RunnerError(f"could not start the test process: {type(exc).__name__}") from exc
        duration = time.monotonic() - started

        stdout = _truncate(stdout_path.read_text(encoding="utf-8", errors="replace"), self._limit)
        stderr = _truncate(stderr_path.read_text(encoding="utf-8", errors="replace"), self._limit // 2)
        cases, report_exit = self._read_report(report_path)
        missing = tuple(sorted(set(_MISSING_MODULE.findall(stdout + stderr))))

        if timed_out:
            status, detail = TIMEOUT, f"killed after {self._timeout}s"
        elif report_exit is None:
            status, detail = ERROR, f"pytest produced no result report (exit code {exit_code})"
        elif report_exit == 0 and cases:
            status, detail = PASSED, ""
        elif report_exit == PYTEST_NO_TESTS or (report_exit == 0 and not cases):
            status, detail = NO_TESTS, "pytest collected no tests"
        elif report_exit == 1:
            status, detail = FAILED, ""
        else:
            status, detail = ERROR, f"pytest exit status {report_exit} (collection or usage error)"
        if missing and status in (ERROR, FAILED):
            detail = (detail + "; " if detail else "") + "missing modules (not installed, never auto-installed): " + ", ".join(missing)

        result = RunResult(
            label=label,
            status=status,
            exit_code=exit_code,
            duration_s=duration,
            targets=tuple(targets),
            command=tuple(argv),
            cases=cases,
            stdout=stdout,
            stderr=stderr,
            missing_modules=missing,
            detail=detail,
            stdout_path=str(stdout_path),
            stderr_path=str(stderr_path),
            isolation=ISOLATION_LABEL,
        )
        self._on_event("test.run.end", result.summary())
        return result

    @staticmethod
    def _read_report(path: Path) -> tuple[list[CaseOutcome], int | None]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            cases = [
                CaseOutcome(str(t["nodeid"]), str(t["outcome"]), str(t.get("message", "")), float(t.get("duration", 0)))
                for t in data["tests"]
            ]
            return cases, int(data["exitstatus"])
        except (OSError, ValueError, KeyError, TypeError):
            return [], None
