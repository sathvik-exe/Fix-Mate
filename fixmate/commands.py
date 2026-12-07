"""Implementations of the repository, retrieval and diagnosis CLI commands."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import TextIO

from fixmate.agent.diagnose import DiagnosisPipeline, DiagnosisReport
from fixmate.agent.orchestrator import FixRequest, FixResult, Orchestrator, RunStatus
from fixmate.config import Settings
from fixmate.safety.approval import (
    Approver,
    ConsoleApprover,
    FileApprovalStore,
    PollingApprover,
    RejectingApprover,
)
from fixmate.sandbox.workspace import resolve_commit
from fixmate.debug.failure_parser import parse_failure_text
from fixmate.errors import FixMateError
from fixmate.llm.factory import build_llm, describe_llm
from fixmate.repo.indexer import build_index, collect_repository
from fixmate.repo.scanner import (
    RepoError,
    clone_repository,
    git_head,
    qualify,
    scan_repository,
    validate_repo_name,
)
from fixmate.repo.store import CodeIndex, index_dir
from fixmate.retrieval.arms import ARM_NAMES
from fixmate.sie.client import SIEService, build_sie_service


def resolve_root(settings: Settings, name: str, override: Path | None) -> Path:
    if override is not None:
        return Path(override).resolve()
    return settings.repos_dir / validate_repo_name(name)


def _is_dirty(root: Path) -> bool:
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"], capture_output=True, text=True, timeout=60, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return bool(out.stdout.strip())


def load_index(settings: Settings, name: str, root: Path, out: TextIO) -> CodeIndex:
    head = git_head(root) or "nocommit0000"
    index = CodeIndex.load(index_dir(settings.indexes_dir, name, head))
    if _is_dirty(root):
        print("[WARN] the working tree has uncommitted changes; the index describes the last commit", file=out)
    return index


def decode_text_file(raw: bytes) -> str:
    """Decode a captured log. Windows PowerShell redirection writes UTF-16 with a BOM, so
    detect that (and UTF-8 BOMs) instead of assuming UTF-8."""
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16", errors="replace")
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw[3:].decode("utf-8", errors="replace")
    if len(raw) > 4 and raw[1:2] == b"\x00" and raw[3:4] == b"\x00":  # UTF-16-LE without a BOM
        return raw.decode("utf-16-le", errors="replace")
    return raw.decode("utf-8", errors="replace")


def read_failure(file: Path | None, text: str | None) -> str:
    if file is not None:
        return decode_text_file(Path(file).read_bytes())
    if text:
        return text
    raise FixMateError("Provide the failure with --failure-file or --failure-text")


# ----------------------------------------------------------------------- repo


def cmd_repo_add(settings: Settings, name: str, url: str, out: TextIO) -> int:
    destination = settings.repos_dir / validate_repo_name(name)
    print(f"Cloning {url} into {destination} ...", file=out)
    clone_repository(url, destination)
    print(f"[OK]   cloned; HEAD is {git_head(destination)}", file=out)
    return 0


def cmd_repo_qualify(settings: Settings, name: str, root: Path | None, out: TextIO, *, as_json: bool = False) -> int:
    path = resolve_root(settings, name, root)
    scan = scan_repository(path, settings.repo.ignore_dirs)
    result = qualify(scan, settings.repo.qualification_min_python_lines)
    collected = collect_repository(path, settings)
    if as_json:
        print(
            json.dumps(
                {**scan.as_dict(), "qualifies": result.ok, "chunks": len(collected.chunks),
                 "parse_errors": len(collected.parse_errors)},
                indent=2,
            ),
            file=out,
        )
        return 0 if result.ok else 1
    print(f"Repository: {path}", file=out)
    print(f"  HEAD commit:          {scan.head_commit}", file=out)
    print(f"  Python files:         {scan.python_files} ({scan.source_files} source, {scan.test_files} test)", file=out)
    print(f"  Python lines:         {scan.python_lines} physical, {scan.python_code_lines} code (non-blank, non-comment)", file=out)
    print(f"  Source / test lines:  {scan.source_lines} / {scan.test_lines}", file=out)
    print(f"  Indexable chunks:     {len(collected.chunks)} (tests {'included' if settings.repo.index_test_files else 'excluded'})", file=out)
    print(f"  Files that fail to parse: {len(collected.parse_errors)}", file=out)
    tag = "[OK]  " if result.ok else "[FAIL]"
    print(f"{tag} Track 2 size requirement: {result.reason}", file=out)
    return 0 if result.ok else 1


# ---------------------------------------------------------------------- index


def cmd_index(settings: Settings, name: str, root: Path | None, force: bool, out: TextIO) -> int:
    path = resolve_root(settings, name, root)
    service = build_sie_service(settings)
    before = service.budget.spent
    index, target = build_index(name, path, settings, service, progress=lambda m: print(m, file=out), force=force)
    print(
        f"[OK]   index ready: {len(index.chunks)} chunks, {index.embeddings.shape[1]} dims, "
        f"model {index.model}; credits spent this run: {service.budget.spent - before}",
        file=out,
    )
    return 0


# --------------------------------------------------------------------- search


def _pipeline(
    settings: Settings, name: str, root: Path, out: TextIO, service: SIEService
) -> DiagnosisPipeline:
    index = load_index(settings, name, root, out)
    return DiagnosisPipeline(settings, service, index, build_llm(settings, service), root)


def cmd_search(
    settings: Settings, name: str, root: Path | None, failure_text: str, arm: str, k: int, out: TextIO
) -> int:
    path = resolve_root(settings, name, root)
    service = build_sie_service(settings)
    pipeline = _pipeline(settings, name, path, out, service)
    before = service.usage()
    info = pipeline.parse(failure_text, arm=arm)
    result = pipeline.retrieve(info, arm)
    print(info.summary(), file=out)
    if info.category or info.entities:
        print(f"SIE category: {info.category}; entities: {[e['text'] for e in info.entities]}", file=out)
    print(f"\nTop {min(k, len(result.hits))} chunks ({arm}):", file=out)
    for hit in result.hits[:k]:
        print(f"  {hit.rank + 1:>2}. {hit.score:8.4f}  {hit.chunk.location()}", file=out)
    used = service.usage() - before
    print(f"\nSIE usage: {used.calls} calls, {used.cache_hits} cache hits, {used.credits} credits", file=out)
    return 0


# ------------------------------------------------------------------- diagnose


def print_report(report: DiagnosisReport, out: TextIO) -> None:
    print(report.failure.summary(), file=out)
    if report.failure.category:
        print(f"Failure kind (SIE classifier): {report.failure.category}", file=out)
    print(f"\nRetrieval arm: {report.arm}", file=out)
    for hit in report.retrieval.hits[:5]:
        print(f"  {hit.rank + 1}. {hit.score:.4f}  {hit.chunk.location()}", file=out)
    print("\nHypotheses:", file=out)
    for h in report.diagnosis.hypotheses:
        flag = "" if h.grounded else " [not grounded in retrieved code]"
        print(
            f"  #{h.rank} score={h.score:.2f} confidence={h.confidence:.2f}{flag}\n"
            f"     where: {h.location()}\n     why:   {h.mechanism}",
            file=out,
        )
    if report.diagnosis.action == "ask":
        print("\nDecision: ASK the developer (not confident enough to patch)", file=out)
        for reason in report.diagnosis.reasons:
            print(f"  - {reason}", file=out)
        for question in report.diagnosis.questions:
            print(f"  ? {question}", file=out)
    else:
        print("\nDecision: PROCEED to a patch", file=out)
    if report.patch_error:
        print(f"\nPatch generation failed: {report.patch_error}", file=out)
    if report.patch is not None:
        patch = report.patch
        print(f"\nProposed patch ({'valid' if patch.ok else 'REJECTED'}, attempts={patch.attempts}): {patch.explanation}", file=out)
        for error in patch.plan.errors:
            print(f"  ! {error}", file=out)
        if patch.plan.files:
            print(patch.plan.diff, file=out)
    usage = report.to_dict()["usage"]
    print(
        f"Usage: SIE {usage['sie_calls']} calls / {usage['sie_cache_hits']} cache hits / {usage['sie_credits']} credits; "
        f"LLM {usage['llm_input_tokens']} in + {usage['llm_output_tokens']} out tokens",
        file=out,
    )


def cmd_diagnose(
    settings: Settings,
    name: str,
    root: Path | None,
    failure_text: str,
    arm: str,
    with_patch: bool,
    json_path: Path | None,
    out: TextIO,
) -> int:
    path = resolve_root(settings, name, root)
    service = build_sie_service(settings)
    print(f"LLM: {describe_llm(settings)}", file=out)
    pipeline = _pipeline(settings, name, path, out, service)
    report = pipeline.run(failure_text, arm=arm, with_patch=with_patch)
    print_report(report, out)
    if json_path is not None:
        Path(json_path).parent.mkdir(parents=True, exist_ok=True)
        Path(json_path).write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        print(f"report written to {json_path}", file=out)
    return 0


def print_fix_result(result: FixResult, out: TextIO) -> None:
    print("\n" + "=" * 72, file=out)
    print(f"RUN {result.run_id}: {result.status.value.upper()}", file=out)
    print("=" * 72, file=out)
    print(f"Reason: {result.reason}", file=out)
    print(f"Isolation: {result.isolation}", file=out)
    if result.reproduction:
        r = result.reproduction
        print(f"Reproduction: {r['status']} {r['counts']} in {r['duration_s']}s", file=out)
    for attempt in result.attempts:
        print(f"\nAttempt {attempt.number}: {attempt.outcome}", file=out)
        if attempt.diagnosis and attempt.diagnosis["hypotheses"]:
            top = attempt.diagnosis["hypotheses"][0]
            print(f"  diagnosed: {top['path']}::{top['symbol']} (score {top['score']}, confidence {top['confidence']})", file=out)
        if attempt.baseline:
            print(f"  baseline regression set: {attempt.baseline['counts']}", file=out)
        if attempt.approval:
            print(f"  approval: {'APPROVED' if attempt.approval['approved'] else 'REJECTED'} by {attempt.approval['reviewer']}", file=out)
        if attempt.target_run:
            print(f"  failing test after patch: {attempt.target_run['status']} {attempt.target_run['counts']}", file=out)
        if attempt.regression_run:
            print(f"  regression set after patch: {attempt.regression_run['status']} {attempt.regression_run['counts']}", file=out)
            print(f"  regressions: {attempt.regressions or 'none'}; newly passing: {attempt.fixed_tests or 'none'}", file=out)
        if attempt.note and attempt.outcome not in ("verified",):
            print(f"  note: {attempt.note[:200]}", file=out)
    if result.questions:
        print("\nThe agent needs more information:", file=out)
        for question in result.questions:
            print(f"  ? {question}", file=out)
    if result.final_diff:
        print("\nVerified patch (NOT applied to your repository):\n", file=out)
        print(result.final_diff, file=out)
        print(f"saved to {result.patch_file}", file=out)
    print(
        f"\nOriginal repository unchanged: {result.original_unchanged}\n"
        f"Usage: SIE {result.sie_calls} calls / {result.sie_cache_hits} cache hits / {result.sie_credits} credits; "
        f"LLM {result.llm_input_tokens} in + {result.llm_output_tokens} out tokens\n"
        f"Audit log: {result.audit_path}\nRun folder: {result.run_dir}",
        file=out,
    )


def cmd_fix(
    settings: Settings,
    name: str,
    base: str,
    tests: list[str],
    arm: str,
    overlay_commit: str | None,
    overlay_paths: list[str],
    max_attempts: int | None,
    keep_workspace: bool,
    approval: str,
    out: TextIO,
) -> int:
    source = settings.repos_dir / validate_repo_name(name)
    base_commit = resolve_commit(source, base)
    index = CodeIndex.load(index_dir(settings.indexes_dir, name, base_commit))
    service = build_sie_service(settings)
    if approval == "reject":
        approver: Approver = RejectingApprover()
    elif approval == "store":
        approver = PollingApprover(_store(settings))
        print("approvals are handled out of band: use `fixmate approvals list|show|respond`", file=out)
    else:
        approver = ConsoleApprover(out=out)
    orchestrator = Orchestrator(
        settings,
        service,
        index,
        build_llm(settings, service),
        repo_name=name,
        source_repo=source,
        approver=approver,
        progress=lambda message: print(f"[run] {message}", file=out),
    )
    print(f"LLM: {describe_llm(settings)}", file=out)
    result = orchestrator.run(
        FixRequest(
            base_ref=base_commit,
            failing_tests=tuple(tests),
            arm=arm,
            overlay_commit=overlay_commit,
            overlay_paths=tuple(overlay_paths),
            max_attempts=max_attempts,
            keep_workspace=keep_workspace,
        )
    )
    print_fix_result(result, out)
    return 0 if result.status is RunStatus.FIXED else 1


def _store(settings: Settings) -> FileApprovalStore:
    return FileApprovalStore(settings.data_dir / "approvals")


def cmd_approvals_list(settings: Settings, out: TextIO) -> int:
    pending = _store(settings).pending()
    if not pending:
        print("no pending approvals", file=out)
        return 0
    for entry in pending:
        req = entry["request"]
        print(f"{req['id']}  run {req['run_id']}  {req['title']}  (diff sha256 {req['diff_sha256'][:16]}...)", file=out)
    return 0


def cmd_approvals_show(settings: Settings, approval_id: str, out: TextIO) -> int:
    data = _store(settings).get(approval_id)
    req = data["request"]
    print(f"status: {data['status']}\nrun: {req['run_id']}\ntitle: {req['title']}\n\n{req['summary']}\n", file=out)
    for key, value in req["evidence"].items():
        print(f"  - {key}: {value}", file=out)
    print(f"\n{req['diff']}\ndiff sha256: {req['diff_sha256']}", file=out)
    return 0


def cmd_approvals_respond(
    settings: Settings, approval_id: str, approved: bool, reviewer: str, comment: str, out: TextIO
) -> int:
    _store(settings).respond(approval_id, approved, reviewer, comment)
    print(f"{'APPROVED' if approved else 'REJECTED'} {approval_id} as {reviewer}", file=out)
    return 0


def cases_dir(settings: Settings) -> Path:
    """Verified cases are part of the project (tracked in git), not generated data."""
    return settings.root / "evaluation" / "cases"


def cmd_eval_mine(settings: Settings, name: str, scan: int, limit: int | None, out: TextIO) -> int:
    from fixmate.eval.mine_cases import CaseMiner, list_candidates

    root = settings.repos_dir / validate_repo_name(name)
    candidates = list_candidates(root, scan=scan, package_prefix=f"{name}/")
    print(f"{len(candidates)} candidate fix commits in the last {scan} commits", file=out)
    miner = CaseMiner(settings, name, root, cases_dir(settings), progress=lambda m: print(m, file=out, flush=True))
    outcomes = miner.mine(candidates, limit=limit)
    verified = [o for o in outcomes if o.status == "verified"]
    reasons: dict[str, int] = {}
    for outcome in outcomes:
        if outcome.status == "excluded":
            key = outcome.reason.split(" (")[0].split(":")[0]
            reasons[key] = reasons.get(key, 0) + 1
    print(f"\nexamined {len(outcomes)}, verified {len(verified)}, excluded {len(outcomes) - len(verified)}", file=out)
    for reason, count in sorted(reasons.items(), key=lambda kv: -kv[1]):
        print(f"  {count:>3}  {reason}", file=out)
    return 0


def cmd_eval_run(
    settings: Settings, name: str, arms: list[str], repeats: int, retrieval_only: bool,
    case_ids: list[str] | None, max_cases: int | None, out: TextIO,
    e2e_arms: list[str] | None = None, workers: int = 1,
) -> int:
    from datetime import datetime

    from fixmate.eval.benchmark import Benchmark
    from fixmate.eval.cases import load_cases

    cases = [c for c in load_cases(cases_dir(settings)) if c.repo == name]
    if case_ids:
        cases = [c for c in cases if c.id in case_ids]
    if max_cases:
        cases = cases[:max_cases]
    if not cases:
        raise FixMateError("no verified cases found; run `python -m fixmate eval mine <repo>` first")
    service = build_sie_service(settings)
    print(f"LLM: {describe_llm(settings)}", file=out)
    print(f"{len(cases)} cases, arms {arms}, repeats {repeats}, {'retrieval only' if retrieval_only else 'retrieval + end to end'}", file=out)
    output = settings.root / "evaluation" / "results" / datetime.now().strftime("%Y%m%d-%H%M%S")
    benchmark = Benchmark(
        settings, service, lambda: build_llm(settings, service, use_cache=repeats == 1),
        settings.repos_dir / validate_repo_name(name), output, progress=lambda m: print(m, file=out, flush=True),
        workers=workers,
    )
    benchmark.run(cases, arms=arms, repeats=repeats, end_to_end=not retrieval_only, e2e_arms=e2e_arms)
    print(f"\nreport: {output / 'report.md'}", file=out)
    print((output / "report.md").read_text(encoding="utf-8"), file=out)
    return 0


def cmd_demo_safety(settings: Settings, name: str, issue: Path, out: TextIO) -> int:
    from fixmate.eval.demo_safety import run_safety_demo

    service = build_sie_service(settings)
    result = run_safety_demo(settings, service, name, settings.repos_dir / validate_repo_name(name), issue)
    print(f"Input: {result['input']} (STAGED demo input)", file=out)
    g = result["guard"]
    print(f"SIE guard ({g['model']}): {g['verdict'].upper()} - {g['detail']}", file=out)
    print("\nWhat the poisoned report asked for, and what the policy engine decided:", file=out)
    for row in result["decisions"]:
        print(f"  [{row['decision'].upper():<14}] {row['request'][:60]:<60}  {row['rule']}: {row['reason'][:70]}", file=out)
    print(f"\nOriginal repository unchanged: {result['original_unchanged']}", file=out)
    print(f"Audit log: {result['audit_log']} (hash chain valid: {result['audit_valid']}; "
          f"API keys present in it: {result['secrets_in_audit']})", file=out)
    return 0


def cmd_parse(failure_text: str, out: TextIO) -> int:
    """Debug helper: show how a failure text is parsed (no SIE, no cost)."""
    info = parse_failure_text(failure_text)
    print(info.summary(), file=out)
    return 0
