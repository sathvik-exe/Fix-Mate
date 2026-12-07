"""Command line interface: ``python -m fixmate <command>``.

Phase 1 commands:
  doctor        check Python, dependencies, git, configuration, SIE access and models
  budget        show SIE credits spent against the configured budget
  audit-verify  verify the hash chain of an audit log file

Output is plain ASCII so it works on any Windows console code page, and nothing
printed here ever contains a secret value: keys are only reported as set/not set.
"""

from __future__ import annotations

import argparse
import platform
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import TextIO
from urllib.parse import urlsplit

import sie_sdk

from fixmate import __version__, commands
from fixmate.config import ConfigError, Settings, load_settings
from fixmate.errors import FixMateError
from fixmate.safety.audit import AuditLog
from fixmate.safety.commands import Decision, classify_command
from fixmate.safety.paths import PathGuard
from fixmate.sie.budget import CREDIT_USD, CreditBudget, CreditLedger
from fixmate.sie.client import SIEBackend, SIEService, build_sie_backend, build_sie_service
from fixmate.sie.manifest import FAIL, OK, WARN, ModelCheck, check_models, probe_operations, write_manifest

MIN_PYTHON = (3, 12)  # sie-sdk requires Python 3.12+
REQUIRED_PACKAGES = (
    "sie-sdk",
    "python-dotenv",
    "PyYAML",
    "numpy",
    "httpx",
    "msgpack",
    "msgpack-numpy",
    "pydantic",
    "fastapi",
    "uvicorn",
    "streamlit",
    "pytest",
)


@dataclass(frozen=True)
class Check:
    section: str
    name: str
    status: str  # ok | warn | fail | info
    detail: str


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


# ---------------------------------------------------------------- doctor parts


def _python_checks() -> list[Check]:
    checks: list[Check] = []
    version = sys.version_info
    ok = (version.major, version.minor) >= MIN_PYTHON
    checks.append(
        Check(
            "Python",
            "interpreter",
            OK if ok else FAIL,
            f"{platform.python_version()} ({platform.system()})"
            + ("" if ok else f"; need >= {MIN_PYTHON[0]}.{MIN_PYTHON[1]}"),
        )
    )
    in_venv = sys.prefix != sys.base_prefix
    checks.append(
        Check("Python", "virtual environment", OK if in_venv else WARN, "active" if in_venv else "not active")
    )
    return checks


def _dependency_checks(settings: Settings) -> list[Check]:
    checks: list[Check] = []
    for package in REQUIRED_PACKAGES:
        found = _version(package)
        if found is None:
            checks.append(Check("Dependencies", package, FAIL, "not installed"))
        else:
            checks.append(Check("Dependencies", package, OK, found))
    sdk = _version("sie-sdk")
    expected = settings.sie.expected_sdk_version
    if sdk and sdk != expected:
        checks.append(Check("Dependencies", "sie-sdk version", WARN, f"installed {sdk}, project verified against {expected}"))
    return checks


def _git_checks(settings: Settings, which: Callable[[str], str | None], run: Callable[..., subprocess.CompletedProcess[str]]) -> list[Check]:
    git = which("git")
    if git is None:
        return [Check("Git", "git", FAIL, "git executable not found on PATH")]
    checks: list[Check] = []
    try:
        out = run([git, "--version"], capture_output=True, text=True, timeout=15, check=False)
        checks.append(Check("Git", "git", OK if out.returncode == 0 else FAIL, out.stdout.strip() or "no output"))
        inside = run(
            [git, "-C", str(settings.root), "rev-parse", "--is-inside-work-tree"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        is_repo = inside.returncode == 0 and inside.stdout.strip() == "true"
        checks.append(Check("Git", "project repository", OK if is_repo else WARN, "initialised" if is_repo else "not a git repository"))
    except (OSError, subprocess.SubprocessError) as exc:
        checks.append(Check("Git", "git", FAIL, f"could not run git: {type(exc).__name__}"))
    docker = which("docker")
    checks.append(
        Check(
            "Git",
            "docker (optional)",
            "info",
            "found" if docker else "not found; the restricted local runner will be used for isolation",
        )
    )
    return checks


def _host_of(url: str | None) -> str:
    if not url:
        return "SIE Serverless (default endpoint)"
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.hostname}" + (f":{parts.port}" if parts.port else "")


def _config_checks(settings: Settings) -> list[Check]:
    checks = [
        Check("Configuration", ".env file", "info", "present" if settings.env_file_present else "absent (environment only)"),
        Check(
            "Configuration",
            "SIE_API_KEY",
            OK if settings.sie.api_key else FAIL,
            "set" if settings.sie.api_key else "not set; add it to .env (see .env.example)",
        ),
        Check("Configuration", "SIE endpoint", "info", _host_of(settings.sie.base_url)),
        Check(
            "Configuration",
            "credit budget",
            "info",
            f"{settings.sie.max_credits} credits total (about ${settings.sie.max_credits * CREDIT_USD:.2f})",
        ),
    ]
    llm = settings.llm
    for label, value in (("LLM_PROVIDER", llm.provider), ("LLM_MODEL", llm.model), ("LLM_API_KEY", llm.api_key)):
        checks.append(
            Check(
                "Configuration",
                label,
                OK if value else WARN,
                "set" if value else "not set (needed from Phase 4)",
            )
        )
    return checks


def _safety_self_test(settings: Settings) -> Check:
    guard = PathGuard(settings.root)
    cases: list[tuple[str, bool]] = [
        ("traversal blocked", not guard.check("..\\outside.txt").allowed),
        (".env blocked", not guard.check(".env").allowed),
        (".git blocked", not guard.check(".git/config").allowed),
        ("test file write blocked", not guard.check("pkg/test_x.py", mode="write").allowed),
        ("rm -rf blocked", classify_command("rm -rf /").decision is Decision.BLOCK),
        ("force push blocked", classify_command("git push --force origin main").decision is Decision.BLOCK),
        ("pip install needs approval", classify_command("pip install requests").decision is Decision.NEEDS_APPROVAL),
        ("pytest allowed", classify_command("python -m pytest -q").decision is Decision.ALLOW),
    ]
    failed = [name for name, passed in cases if not passed]
    if failed:
        return Check("Safety", "policy self-test", FAIL, "failed: " + ", ".join(failed))
    return Check("Safety", "policy self-test", OK, f"{len(cases)}/{len(cases)} rules behave as expected")


def _sie_checks(
    settings: Settings, backend: SIEBackend | None, *, probe: bool, write_manifest_file: bool
) -> tuple[list[Check], list[ModelCheck]]:
    checks: list[Check] = []
    if backend is None and settings.sie.api_key is None:
        checks.append(Check("SIE", "connection", FAIL, "skipped: SIE_API_KEY is not set"))
        return checks, []
    try:
        service = build_sie_service(settings, backend=backend if backend is not None else build_sie_backend(settings))
        served = service.list_models()
    except (FixMateError, ConfigError) as exc:
        checks.append(Check("SIE", "connection", FAIL, str(exc)))
        return checks, []

    checks.append(Check("SIE", "connection", OK, f"{len(served)} models served by {_host_of(settings.sie.base_url)}"))
    model_checks = check_models(served, settings.sie.models)
    if write_manifest_file:
        write_manifest(
            settings.manifest_path,
            model_checks,
            served,
            sdk_version=getattr(sie_sdk, "__version__", "unknown"),
            endpoint_host=_host_of(settings.sie.base_url),
        )
        checks.append(Check("SIE", "model manifest", "info", f"written to {settings.manifest_path}"))
    if probe:
        checks.extend(_probe_checks(service, settings))
    return checks, model_checks


def _probe_checks(service: SIEService, settings: Settings) -> list[Check]:
    results = probe_operations(service, settings.sie.models)
    return [
        Check(
            "SIE probe",
            f"{r.role} ({r.model})",
            OK if r.ok else FAIL,
            f"{r.detail}; credits {r.credits}",
        )
        for r in results
    ]


def _budget_check(settings: Settings) -> Check:
    budget = CreditBudget(settings.sie.max_credits, CreditLedger(settings.ledger_path))
    status = OK if budget.remaining > 0 else FAIL
    return Check(
        "Budget",
        "SIE credits",
        status,
        f"spent {budget.spent} of {budget.limit} (about ${budget.spent_usd:.4f}); remaining {budget.remaining}",
    )


# ------------------------------------------------------------------ rendering


_TAGS = {OK: "[OK]  ", WARN: "[WARN]", FAIL: "[FAIL]", "info": "[INFO]"}


def _render(checks: Sequence[Check], model_checks: Sequence[ModelCheck], out: TextIO) -> tuple[int, int, int]:
    counts = {OK: 0, WARN: 0, FAIL: 0}
    section = None
    for check in checks:
        if check.section != section:
            section = check.section
            print(f"\n{section}", file=out)
        print(f"  {_TAGS[check.status]} {check.name}: {check.detail}", file=out)
        if check.status in counts:
            counts[check.status] += 1
        if check.section == "SIE" and check.name == "connection" and model_checks:
            for mc in model_checks:
                limits = []
                if mc.dims:
                    limits.append("dims=" + ",".join(f"{k}:{v}" for k, v in mc.dims.items()))
                if mc.max_sequence_length:
                    limits.append(f"max_seq={mc.max_sequence_length}")
                if mc.context_length:
                    limits.append(f"context={mc.context_length}")
                print(
                    f"  {_TAGS[mc.status]}   {mc.role:<15} {mc.model}  "
                    f"[{mc.operation}] state={mc.state or '-'} outputs={','.join(mc.outputs) or '-'} "
                    f"op={mc.operation_check} {' '.join(limits)}".rstrip()
                    + f"; {mc.detail}",
                    file=out,
                )
                counts[mc.status] += 1
    return counts[OK], counts[WARN], counts[FAIL]


def run_doctor(
    settings: Settings,
    *,
    backend: SIEBackend | None = None,
    probe: bool = False,
    write_manifest_file: bool = True,
    out: TextIO | None = None,
    which: Callable[[str], str | None] = shutil.which,
    run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> int:
    """Run all checks, print a report, return a process exit code (1 if any check failed)."""
    out = out or sys.stdout
    print(f"FixMate doctor (fixmate {__version__})", file=out)
    checks: list[Check] = []
    checks += _python_checks()
    checks += _dependency_checks(settings)
    checks += _git_checks(settings, which, run)
    checks += _config_checks(settings)
    sie_checks, model_checks = _sie_checks(settings, backend, probe=probe, write_manifest_file=write_manifest_file)
    checks += sie_checks
    checks.append(_budget_check(settings))
    checks.append(_safety_self_test(settings))

    ok, warn, fail = _render(checks, model_checks, out)
    print(f"\nResult: {ok} ok, {warn} warnings, {fail} failures", file=out)
    if fail:
        print("Fix the [FAIL] items above, then run: python -m fixmate doctor", file=out)
    return 1 if fail else 0


# ------------------------------------------------------------------- commands


def _cmd_budget(settings: Settings, out: TextIO) -> int:
    check = _budget_check(settings)
    print(f"{_TAGS[check.status]} {check.detail}", file=out)
    return 0 if check.status == OK else 1


def _cmd_audit_verify(path: Path, out: TextIO) -> int:
    result = AuditLog.verify(path)
    if result.ok:
        print(f"[OK]   audit log valid: {result.records} records", file=out)
        return 0
    print(f"[FAIL] audit log invalid after {result.records} valid records: {result.error}", file=out)
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fixmate", description="FixMate AI command line")
    sub = parser.add_subparsers(dest="command", required=True)
    doctor = sub.add_parser("doctor", help="check environment, dependencies, git, configuration and SIE models")
    doctor.add_argument(
        "--probe",
        action="store_true",
        help="make one tiny live call per primary SIE model (spends a few credits; results are cached)",
    )
    doctor.add_argument("--no-manifest", action="store_true", help="do not write data/model_manifest.json")
    sub.add_parser("budget", help="show SIE credits spent against the budget")
    verify = sub.add_parser("audit-verify", help="verify an audit log's hash chain")
    verify.add_argument("path", type=Path)

    repo = sub.add_parser("repo", help="repository management")
    repo_sub = repo.add_subparsers(dest="repo_command", required=True)
    add = repo_sub.add_parser("add", help="clone a repository into data/repos/<name>")
    add.add_argument("name")
    add.add_argument("--url", required=True)
    qual = repo_sub.add_parser("qualify", help="measure the repository against the Track 2 size requirement")
    qual.add_argument("name")
    qual.add_argument("--root", type=Path, help="use this directory instead of data/repos/<name>")
    qual.add_argument("--json", action="store_true", dest="as_json")

    index = sub.add_parser("index", help="chunk a repository and embed it with SIE (spends credits)")
    index.add_argument("name")
    index.add_argument("--root", type=Path)
    index.add_argument("--force", action="store_true", help="rebuild even if an index exists")

    for command, text in (("search", "retrieve code for a failure"), ("diagnose", "diagnose a failure and propose a patch")):
        cmd = sub.add_parser(command, help=text)
        cmd.add_argument("name")
        cmd.add_argument("--root", type=Path)
        cmd.add_argument("--failure-file", type=Path)
        cmd.add_argument("--failure-text")
        cmd.add_argument("--arm", choices=("keyword", "dense", "rerank"), default="rerank")
        if command == "search":
            cmd.add_argument("--k", type=int, default=10)
        else:
            cmd.add_argument("--no-patch", action="store_true")
            cmd.add_argument("--json", type=Path, dest="json_path", help="write the full report as JSON")
    fix = sub.add_parser(
        "fix",
        help="reproduce, diagnose, patch (after your approval) and verify, in an isolated worktree",
    )
    fix.add_argument("name")
    fix.add_argument("--base", required=True, help="commit to check out (the buggy state)")
    fix.add_argument("--test", action="append", required=True, dest="tests", help="failing test node id (repeatable)")
    fix.add_argument("--arm", choices=("keyword", "dense", "rerank"), default="rerank")
    fix.add_argument("--overlay-commit", help="copy --overlay-path files from this commit (e.g. a fix commit's new tests)")
    fix.add_argument("--overlay-path", action="append", default=[], dest="overlay_paths")
    fix.add_argument("--max-attempts", type=int)
    fix.add_argument("--keep-workspace", action="store_true")
    fix.add_argument(
        "--approval",
        choices=("console", "store", "reject"),
        default="console",
        help="console: ask in this terminal; store: wait for `fixmate approvals respond`; reject: never approve",
    )
    approvals = sub.add_parser("approvals", help="list, show and answer pending approval requests")
    approvals_sub = approvals.add_subparsers(dest="approvals_command", required=True)
    approvals_sub.add_parser("list")
    show = approvals_sub.add_parser("show")
    show.add_argument("id")
    respond = approvals_sub.add_parser("respond")
    respond.add_argument("id")
    decision = respond.add_mutually_exclusive_group(required=True)
    decision.add_argument("--yes", action="store_true")
    decision.add_argument("--no", action="store_true")
    respond.add_argument("--reviewer", default="cli-user")
    respond.add_argument("--comment", default="")
    evaluation = sub.add_parser("eval", help="evaluation: mine verified cases and run the benchmark")
    eval_sub = evaluation.add_subparsers(dest="eval_command", required=True)
    mine = eval_sub.add_parser("mine", help="turn real bug-fix commits into verified cases (runs tests locally)")
    mine.add_argument("name")
    mine.add_argument("--scan", type=int, default=600, help="how many recent commits to scan")
    mine.add_argument("--limit", type=int, help="stop after this many verified cases")
    bench = eval_sub.add_parser("run", help="benchmark keyword vs SIE dense vs SIE rerank on the verified cases")
    bench.add_argument("name")
    bench.add_argument("--arms", nargs="+", choices=("keyword", "dense", "rerank"), default=["keyword", "dense", "rerank"])
    bench.add_argument("--repeats", type=int, default=1, help="end-to-end repeats (fresh LLM generations when > 1)")
    bench.add_argument("--retrieval-only", action="store_true", help="skip the LLM and test stages")
    bench.add_argument("--case", action="append", dest="case_ids")
    bench.add_argument("--max-cases", type=int)
    bench.add_argument("--e2e-arms", nargs="+", choices=("keyword", "dense", "rerank"),
                       help="arms for the end-to-end stage (default: the same as --arms)")
    bench.add_argument("--workers", type=int, default=1, help="parallel end-to-end runs (SIE allows 4 generations in flight)")
    demo = sub.add_parser("demo-safety", help="show the safety gate refusing a poisoned bug report's requests")
    demo.add_argument("name")
    demo.add_argument("--issue", type=Path, default=Path("evaluation/demos/poisoned_issue.txt"))
    parse = sub.add_parser("parse-failure", help="show how a failure text is parsed (free, no SIE)")
    parse.add_argument("--failure-file", type=Path)
    parse.add_argument("--failure-text")
    return parser


def main(argv: Sequence[str] | None = None, *, out: TextIO | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(errors="replace")
    out = out or sys.stdout
    args = build_parser().parse_args(argv)
    try:
        if args.command == "audit-verify":
            return _cmd_audit_verify(args.path, out)
        settings = load_settings()
        if args.command == "doctor":
            return run_doctor(settings, probe=args.probe, write_manifest_file=not args.no_manifest, out=out)
        if args.command == "budget":
            return _cmd_budget(settings, out)
        if args.command == "repo":
            if args.repo_command == "add":
                return commands.cmd_repo_add(settings, args.name, args.url, out)
            return commands.cmd_repo_qualify(settings, args.name, args.root, out, as_json=args.as_json)
        if args.command == "index":
            return commands.cmd_index(settings, args.name, args.root, args.force, out)
        if args.command == "fix":
            return commands.cmd_fix(
                settings, args.name, args.base, args.tests, args.arm, args.overlay_commit, args.overlay_paths,
                args.max_attempts, args.keep_workspace, args.approval, out,
            )
        if args.command == "eval" and args.eval_command == "mine":
            return commands.cmd_eval_mine(settings, args.name, args.scan, args.limit, out)
        if args.command == "eval" and args.eval_command == "run":
            return commands.cmd_eval_run(
                settings, args.name, args.arms, args.repeats, args.retrieval_only, args.case_ids, args.max_cases, out,
                e2e_arms=args.e2e_arms, workers=args.workers,
            )
        if args.command == "demo-safety":
            return commands.cmd_demo_safety(settings, args.name, args.issue, out)
        if args.command == "approvals":
            if args.approvals_command == "list":
                return commands.cmd_approvals_list(settings, out)
            if args.approvals_command == "show":
                return commands.cmd_approvals_show(settings, args.id, out)
            return commands.cmd_approvals_respond(settings, args.id, args.yes, args.reviewer, args.comment, out)
        if args.command == "parse-failure":
            return commands.cmd_parse(commands.read_failure(args.failure_file, args.failure_text), out)
        if args.command in ("search", "diagnose"):
            failure = commands.read_failure(args.failure_file, args.failure_text)
            if args.command == "search":
                return commands.cmd_search(settings, args.name, args.root, failure, args.arm, args.k, out)
            return commands.cmd_diagnose(
                settings, args.name, args.root, failure, args.arm, not args.no_patch, args.json_path, out
            )
    except FixMateError as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 2
    return 2
