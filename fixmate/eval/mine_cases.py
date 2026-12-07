"""Mine verified evaluation cases from a repository's real bug-fix history.

For each candidate commit (subject looks like a fix, it changes exactly one source module and
1-2 test files) the miner:

  1. finds the gold function(s) the fix changed (``gold.py``); no function-level change -> excluded,
  2. builds a worktree at the PARENT commit with the fix commit's test files overlaid,
  3. runs those test files: some tests must FAIL (otherwise the bug is not observable),
  4. builds a worktree at the FIX commit and runs the same test files: the failing tests must PASS,
  5. re-runs the failing tests on the parent: they must fail again (flakiness check),
  6. records the normalised failure output, the gold patch and whether the traceback already
     points at the gold function.

Every rejection is written to ``mining_log.json`` with its reason. Nothing is recorded as a
case unless all checks passed on this machine. Running tests needs the repository to be in
``sandbox.trusted_repos`` (the restricted runner is not a sandbox).
"""

from __future__ import annotations

import json
import re
import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from fixmate.config import Settings
from fixmate.debug.failure_parser import parse_failure_text
from fixmate.errors import FixMateError
from fixmate.eval.cases import EvalCase, save_case
from fixmate.eval.gold import changed_old_lines, code_lines_changed, gold_symbols
from fixmate.eval.normalize import normalise_failure_text
from fixmate.repo.scanner import is_test_path
from fixmate.sandbox.results import FAILED, GOOD_OUTCOMES, RunResult
from fixmate.sandbox.runner import PytestRunner
from fixmate.sandbox.workspace import WorkspaceManager

FIX_SUBJECT = re.compile(r"\b(fix|fixes|fixed|bug|correct|wrong|incorrect|error|raise|handle)\b", re.I)
MAX_GOLD_CODE_LINES = 60


@dataclass
class Candidate:
    sha: str
    date: str
    subject: str
    source_files: list[str]
    test_files: list[str]


@dataclass
class MiningOutcome:
    sha: str
    subject: str
    status: str  # verified | excluded
    reason: str
    seconds: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)


def _git(repo: Path, *args: str, timeout: int = 120) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=timeout, check=False, errors="replace"
    )
    if result.returncode != 0:
        raise FixMateError(f"git {args[0]} failed: {result.stderr.strip()[:200]}")
    return result.stdout


def list_candidates(repo: Path, *, scan: int = 600, package_prefix: str = "") -> list[Candidate]:
    """Fix-like commits touching exactly one source module and 1-2 test files (newest first)."""
    log = _git(repo, "log", "-n", str(scan), "--no-merges", "--name-only", "--format=@@%H|%ad|%s", "--date=short")
    found: list[Candidate] = []
    for block in log.split("@@")[1:]:
        lines = [line for line in block.split("\n") if line.strip()]
        if not lines:
            continue
        sha, date, subject = lines[0].split("|", 2)
        python = [f for f in lines[1:] if f.endswith(".py") and f.startswith(package_prefix)]
        sources = [f for f in python if not is_test_path(f) and not f.endswith("conftest.py")]
        tests = [f for f in python if is_test_path(f) and not f.endswith("conftest.py")]
        if len(sources) == 1 and 1 <= len(tests) <= 2 and FIX_SUBJECT.search(subject):
            found.append(Candidate(sha, date, subject, sources, tests))
    return found


def _failing_ids(result: RunResult) -> list[str]:
    return sorted(c.nodeid for c in result.cases if c.outcome in ("failed", "error"))


class CaseMiner:
    def __init__(
        self,
        settings: Settings,
        repo_name: str,
        repo_root: Path,
        output_dir: Path,
        *,
        progress: Callable[[str], None] | None = None,
    ) -> None:
        if repo_name not in settings.sandbox.trusted_repos:
            raise FixMateError(f"'{repo_name}' is not in sandbox.trusted_repos; refusing to run its tests")
        self._s = settings
        self._repo = repo_name
        self._root = Path(repo_root).resolve()
        self._out = Path(output_dir)
        self._say = progress or (lambda m: None)
        self._workspaces = WorkspaceManager(settings.workspaces_dir)
        self._profile = settings.sandbox.profile_for(repo_name)
        self._log_dir = settings.data_dir / "mining"

    def _runner(self, path: Path, tag: str) -> PytestRunner:
        return PytestRunner(
            path,
            self._log_dir / tag,
            profile=self._profile,
            timeout_s=min(self._s.sandbox.timeout_s, 240),
            max_output_chars=self._s.sandbox.max_output_chars,
        )

    def examine(self, candidate: Candidate) -> tuple[MiningOutcome, EvalCase | None]:
        started = time.monotonic()
        sha, subject = candidate.sha, candidate.subject

        def excluded(reason: str, **details: Any) -> tuple[MiningOutcome, None]:
            return MiningOutcome(sha, subject, "excluded", reason, round(time.monotonic() - started, 1), details), None

        source = candidate.source_files[0]
        parent = _git(self._root, "rev-parse", f"{sha}^").strip()
        diff_u0 = _git(self._root, "diff", "-U0", parent, sha, "--", source)
        gold_patch = _git(self._root, "diff", parent, sha, "--", source)
        try:
            parent_source = _git(self._root, "show", f"{parent}:{source}")
        except FixMateError:
            return excluded("source file did not exist before the fix (new module)")
        gold = gold_symbols(parent_source, source, changed_old_lines(diff_u0))
        if not gold:
            return excluded("the fix changes no function or method body (no function-level ground truth)")
        if code_lines_changed(gold_patch) > MAX_GOLD_CODE_LINES:
            return excluded(f"fix is a large rewrite (> {MAX_GOLD_CODE_LINES} changed code lines)")

        tag = sha[:10]
        parent_ws = fix_ws = None
        try:
            parent_ws = self._workspaces.create(
                self._root, parent, f"mine-{tag}-p", overlay_commit=sha, overlay_paths=candidate.test_files
            )
            before = self._runner(parent_ws.path, f"{tag}-parent").run(candidate.test_files, label="parent")
            if before.status != FAILED:
                return excluded(f"tests do not fail on the parent commit (status {before.status})",
                                detail=before.detail, missing=list(before.missing_modules))
            failing = _failing_ids(before)
            if not failing or any(n.endswith(("<collection>",)) or "::" not in n for n in failing):
                return excluded("failure is a collection/import error, not a behavioural test failure",
                                failing=failing[:5])

            fix_ws = self._workspaces.create(self._root, sha, f"mine-{tag}-f")
            after = self._runner(fix_ws.path, f"{tag}-fix").run(candidate.test_files, label="fix")
            still = [n for n in failing if after.outcome_of(n) not in GOOD_OUTCOMES]
            if still:
                return excluded("some tests that fail on the parent also fail on the fix commit (not a clean fix)",
                                still_failing=still[:5])
            regressions = sorted(before.passing_ids() - after.passing_ids())
            if regressions:
                return excluded("the fix commit breaks tests that passed on the parent", regressions=regressions[:5])

            again = self._runner(parent_ws.path, f"{tag}-recheck").run(failing, label="recheck")
            if sorted(_failing_ids(again)) != failing:
                return excluded("failure is not stable on re-run (flaky)", first=failing[:5], second=_failing_ids(again)[:5])

            failure_text = normalise_failure_text(again.stdout, parent_ws.path)
            info = parse_failure_text(failure_text)
            gold_keys = {g.key() for g in gold}
            mentions = any(
                f"{f.path}::{q.qualname}" in gold_keys
                for f in info.frames
                for q in gold
                if f.path == q.path and q.qualname.split(".")[-1] == f.function
            )
            case = EvalCase(
                id=f"{self._repo}-{tag}",
                repo=self._repo,
                fix_commit=sha,
                parent_commit=parent,
                date=candidate.date,
                subject=subject,
                source_files=candidate.source_files,
                test_files=candidate.test_files,
                failing_tests=failing,
                gold_patch=gold_patch,
                gold_symbols=gold,
                failure_text=failure_text,
                traceback_mentions_gold=mentions,
                verification={
                    "parent": before.summary(),
                    "fix": after.summary(),
                    "recheck": again.summary(),
                    "verified_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "runner": before.isolation,
                },
            )
            save_case(self._out, case)
            outcome = MiningOutcome(sha, subject, "verified", "fails on parent, passes on fix, stable on re-run",
                                    round(time.monotonic() - started, 1),
                                    {"failing": failing, "gold": sorted(gold_keys), "traceback_mentions_gold": mentions})
            return outcome, case
        except FixMateError as exc:
            return excluded(f"infrastructure error: {exc}")
        finally:
            for ws in (parent_ws, fix_ws):
                if ws is not None:
                    try:
                        self._workspaces.cleanup(ws)
                    except FixMateError:
                        pass

    def mine(self, candidates: list[Candidate], *, limit: int | None = None) -> list[MiningOutcome]:
        log_path = self._out / "_mining_log.json"
        previous: dict[str, dict[str, Any]] = {}
        if log_path.exists():
            previous = {o["sha"]: o for o in json.loads(log_path.read_text(encoding="utf-8"))}
        outcomes: list[MiningOutcome] = []
        verified = 0
        for number, candidate in enumerate(candidates, start=1):
            if candidate.sha in previous:  # resume: never re-run a decided candidate
                outcomes.append(MiningOutcome(**previous[candidate.sha]))
                verified += previous[candidate.sha]["status"] == "verified"
                continue
            if limit is not None and verified >= limit:
                break
            self._say(f"[{number}/{len(candidates)}] {candidate.sha[:10]} {candidate.subject[:70]}")
            outcome, _ = self.examine(candidate)
            verified += outcome.status == "verified"
            outcomes.append(outcome)
            self._say(f"    -> {outcome.status}: {outcome.reason} ({outcome.seconds}s)")
            self._out.mkdir(parents=True, exist_ok=True)
            log_path.write_text(json.dumps([asdict(o) for o in outcomes], indent=2), encoding="utf-8")
        return outcomes
