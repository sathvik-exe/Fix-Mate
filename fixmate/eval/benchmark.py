"""Benchmark: keyword vs SIE dense vs SIE dense + rerank, on verified real bug-fix cases.

Fairness rules (enforced here, not just documented):
  * Every arm gets the SAME normalised failure text for a case, the same ``k``, the same context
    budget, the same LLM, the same prompts and the same patch/verification pipeline.
  * Traceback-frame chunks are added to the LLM context in EVERY arm, so the arms differ only in
    how they retrieve the rest of the code.
  * The keyword arm never sees SIE-extracted entities.

Two stages:
  1. **Retrieval** (deterministic; no LLM): rank of the first gold function in each arm's top 10,
     giving Recall@1/5/10 and MRR, plus whether a gold function reached the LLM context.
  2. **End to end** (LLM + tests): the Sprint 2 orchestrator runs reproduce -> diagnose -> patch ->
     apply -> verify in a disposable worktree, with one attempt (pass@1) and an automatic
     ``BenchmarkApprover``. Diagnosis is correct when the top hypothesis names a gold function.
     A patch "succeeds" only when pytest shows the failing tests passing with no regressions.

Runs can be repeated with the LLM cache off, so repeats are fresh generations. Small samples are
reported as counts with ranges; no statistical significance is claimed.
"""

from __future__ import annotations

import hashlib
import json
import platform
import statistics
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import sie_sdk

from fixmate import __version__
from fixmate.agent.diagnose import DiagnosisPipeline
from fixmate.agent.orchestrator import FixRequest, Orchestrator
from fixmate.config import Settings
from fixmate.errors import FixMateError
from fixmate.eval.cases import EvalCase
from fixmate.llm import prompts
from fixmate.llm.base import LLMClient
from fixmate.llm.factory import llm_info
from fixmate.repo.chunker import Chunk
from fixmate.repo.indexer import build_index
from fixmate.repo.store import CodeIndex, index_dir
from fixmate.retrieval.arms import ARM_NAMES, build_context
from fixmate.safety.approval import BenchmarkApprover
from fixmate.sandbox.workspace import WorkspaceManager
from fixmate.sie.client import SIEService

RECALL_KS = (1, 5, 10)
RETRIEVE_K = 10


def is_gold(chunk: Chunk, case: EvalCase) -> bool:
    return f"{chunk.path}::{chunk.qualname}" in case.gold_keys()


def gold_rank(chunks: Sequence[Chunk], case: EvalCase) -> int | None:
    """1-based rank of the first gold chunk, or None if absent."""
    for position, chunk in enumerate(chunks, start=1):
        if is_gold(chunk, case):
            return position
    return None


@dataclass
class RetrievalRow:
    case_id: str
    arm: str
    rank: int | None
    file_rank: int | None
    gold_in_context: bool
    latency_ms: float
    sie_calls: int
    sie_credits: int
    top: list[str] = field(default_factory=list)


@dataclass
class EndToEndRow:
    case_id: str
    arm: str
    repeat: int
    status: str
    diagnosis_action: str | None
    diagnosed: str | None
    diagnosis_correct: bool
    patch_valid: bool
    patch_lines: int
    target_tests: int
    target_tests_passing: int
    regressions: int
    verified_fix: bool
    llm_input_tokens: int
    llm_output_tokens: int
    sie_credits: int
    seconds: float
    run_id: str
    reason: str = ""


# ----------------------------------------------------------------------- indexes


def ensure_case_index(settings: Settings, service: SIEService, case: EvalCase, repo_root: Path) -> CodeIndex:
    """Index of the case's PARENT commit (the buggy code). Embeddings are cached, so only chunks
    that differ from previously indexed commits cost credits."""
    target = index_dir(settings.indexes_dir, case.repo, case.parent_commit)
    if CodeIndex.exists(target):
        return CodeIndex.load(target)
    manager = WorkspaceManager(settings.workspaces_dir)
    workspace = manager.create(repo_root, case.parent_commit, f"index-{case.parent_commit[:12]}")
    try:
        index, _ = build_index(case.repo, workspace.path, settings, service)
    finally:
        manager.cleanup(workspace)
    return index


# --------------------------------------------------------------------- retrieval


def run_retrieval(
    settings: Settings, service: SIEService, index: CodeIndex, llm: LLMClient, case: EvalCase, repo_root: Path,
    arms: Sequence[str],
) -> list[RetrievalRow]:
    pipeline = DiagnosisPipeline(settings, service, index, llm, repo_root)
    rows: list[RetrievalRow] = []
    for arm in arms:
        before = service.usage()
        started = time.perf_counter()
        info = pipeline.parse(case.failure_text, arm=arm)
        result = pipeline.retrieve(info, arm)
        latency = (time.perf_counter() - started) * 1000
        used = service.usage() - before
        hits = [h.chunk for h in result.hits[:RETRIEVE_K]]
        context = build_context(
            info, result.hits, index, top_k=settings.retrieval.top_k, char_budget=settings.retrieval.context_chars
        )
        gold_files = case.gold_files()
        file_rank = next((i for i, c in enumerate(hits, start=1) if c.path in gold_files), None)
        rows.append(
            RetrievalRow(
                case_id=case.id,
                arm=arm,
                rank=gold_rank(hits, case),
                file_rank=file_rank,
                gold_in_context=any(is_gold(c, case) for c in context),
                latency_ms=round(latency, 1),
                sie_calls=used.calls,
                sie_credits=used.credits,
                top=[f"{c.path}::{c.qualname}" for c in hits[:5]],
            )
        )
    return rows


# -------------------------------------------------------------------- end to end


def run_end_to_end(
    settings: Settings, service: SIEService, index: CodeIndex, llm: LLMClient, case: EvalCase, repo_root: Path,
    arm: str, repeat: int, progress: Callable[[str], None],
) -> EndToEndRow:
    orchestrator = Orchestrator(
        settings, service, index, llm, repo_name=case.repo, source_repo=repo_root,
        approver=BenchmarkApprover(), progress=lambda m: progress(f"      {m}"),
    )
    started = time.monotonic()
    result = orchestrator.run(
        FixRequest(
            base_ref=case.parent_commit,
            failing_tests=tuple(case.failing_tests),
            arm=arm,
            overlay_commit=case.fix_commit,
            overlay_paths=tuple(case.test_files),
            max_attempts=1,
            failure_text=case.failure_text,
        )
    )
    attempt = result.attempts[0] if result.attempts else None
    top = None
    correct = False
    action = None
    if attempt and attempt.diagnosis:
        action = attempt.diagnosis["action"]
        hypotheses = attempt.diagnosis["hypotheses"]
        if hypotheses and hypotheses[0]["path"]:
            top = f"{hypotheses[0]['path']}::{hypotheses[0]['symbol']}"
            correct = top in case.gold_keys()
    target_total = len(case.failing_tests)
    passing = 0
    if attempt and attempt.target_run:  # the target run executes exactly the case's failing tests
        counts = attempt.target_run["counts"]
        passing = min(target_total, counts["passed"] + counts["xfailed"])
    patch = attempt.patch if attempt else None
    return EndToEndRow(
        case_id=case.id,
        arm=arm,
        repeat=repeat,
        status=result.status.value,
        diagnosis_action=action,
        diagnosed=top,
        diagnosis_correct=correct,
        patch_valid=bool(patch and patch.get("ok")),
        patch_lines=(patch["lines_added"] + patch["lines_removed"]) if patch and patch.get("ok") else 0,
        target_tests=target_total,
        target_tests_passing=passing,
        regressions=len(attempt.regressions) if attempt else 0,
        verified_fix=result.status.value == "fixed",
        llm_input_tokens=result.llm_input_tokens,
        llm_output_tokens=result.llm_output_tokens,
        sie_credits=result.sie_credits,
        seconds=round(time.monotonic() - started, 1),
        run_id=result.run_id,
        reason=result.reason[:300],
    )


# ----------------------------------------------------------------------- summary


def _mean(values: Sequence[float]) -> float | None:
    return round(statistics.fmean(values), 4) if values else None


def summarise_retrieval(rows: Sequence[RetrievalRow], arms: Sequence[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for arm in arms:
        mine = [r for r in rows if r.arm == arm]
        n = len(mine)
        entry: dict[str, Any] = {"cases": n}
        for k in RECALL_KS:
            hits = sum(1 for r in mine if r.rank is not None and r.rank <= k)
            entry[f"recall@{k}"] = round(hits / n, 4) if n else None
            entry[f"hits@{k}"] = hits
        entry["mrr"] = round(sum(1 / r.rank for r in mine if r.rank) / n, 4) if n else None
        entry["file_recall@5"] = round(sum(1 for r in mine if r.file_rank and r.file_rank <= 5) / n, 4) if n else None
        entry["gold_in_llm_context"] = round(sum(r.gold_in_context for r in mine) / n, 4) if n else None
        entry["mean_latency_ms"] = _mean([r.latency_ms for r in mine])
        entry["sie_credits_total"] = sum(r.sie_credits for r in mine)
        out[arm] = entry
    return out


def summarise_end_to_end(rows: Sequence[EndToEndRow], arms: Sequence[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for arm in arms:
        mine = [r for r in rows if r.arm == arm]
        n = len(mine)
        if not n:
            continue
        by_repeat: dict[int, list[EndToEndRow]] = {}
        for r in mine:
            by_repeat.setdefault(r.repeat, []).append(r)
        fixes_per_repeat = [sum(r.verified_fix for r in group) for group in by_repeat.values()]
        target_total = sum(r.target_tests for r in mine)
        out[arm] = {
            "runs": n,
            "repeats": len(by_repeat),
            "diagnosis_accuracy": round(sum(r.diagnosis_correct for r in mine) / n, 4),
            "asked_instead_of_patching": round(sum(r.diagnosis_action == "ask" for r in mine) / n, 4),
            "patch_valid_rate": round(sum(r.patch_valid for r in mine) / n, 4),
            "verified_fix_rate": round(sum(r.verified_fix for r in mine) / n, 4),
            "verified_fixes_per_repeat": fixes_per_repeat,
            "target_test_pass_rate": round(sum(r.target_tests_passing for r in mine) / target_total, 4) if target_total else None,
            "runs_with_regressions": sum(1 for r in mine if r.regressions),
            "mean_llm_input_tokens": _mean([r.llm_input_tokens for r in mine]),
            "mean_llm_output_tokens": _mean([r.llm_output_tokens for r in mine]),
            "mean_sie_credits": _mean([r.sie_credits for r in mine]),
            "mean_seconds": _mean([r.seconds for r in mine]),
            "statuses": {s: sum(1 for r in mine if r.status == s) for s in sorted({r.status for r in mine})},
        }
    return out


# ---------------------------------------------------------------------- recording


def _git_head(path: Path) -> str:
    try:
        out = subprocess.run(["git", "-C", str(path), "rev-parse", "--verify", "-q", "HEAD"],
                             capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    sha = out.stdout.strip()
    return sha[:12] if out.returncode == 0 and len(sha) == 40 else "uncommitted working tree"


def run_config(settings: Settings, arms: Sequence[str], repeats: int, stages: Sequence[str]) -> dict[str, Any]:
    prompt_texts = {
        "diagnosis_system": prompts.DIAGNOSIS_SYSTEM,
        "patch_system": prompts.PATCH_SYSTEM,
        "rerank_instruction": __import__("fixmate.sie.rerank", fromlist=["RERANK_INSTRUCTION"]).RERANK_INSTRUCTION,
        "query_instruction": __import__("fixmate.sie.embed", fromlist=["QUERY_INSTRUCTION"]).QUERY_INSTRUCTION,
    }
    return {
        "fixmate_version": __version__,
        "fixmate_commit": _git_head(settings.root),
        "sie_sdk": getattr(sie_sdk, "__version__", "unknown"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "arms": list(arms),
        "repeats": repeats,
        "stages": list(stages),
        "llm": llm_info(settings),
        "sie_models": settings.sie.models.as_roles(),
        "retrieval": asdict(settings.retrieval),
        "diagnosis": asdict(settings.diagnosis),
        "llm_tuning": asdict(settings.llm_tuning),
        "agent_max_attempts_in_benchmark": 1,
        "approval": BenchmarkApprover.reviewer,
        "prompts": prompt_texts,
        "prompt_sha256": {k: hashlib.sha256(v.encode()).hexdigest()[:16] for k, v in prompt_texts.items()},
    }


class Benchmark:
    def __init__(
        self,
        settings: Settings,
        service: SIEService,
        llm_factory: Callable[[], LLMClient],
        repo_root: Path,
        output_dir: Path,
        *,
        progress: Callable[[str], None] | None = None,
        workers: int = 1,
    ) -> None:
        self._s = settings
        self._service = service
        self._llm_factory = llm_factory
        self._root = Path(repo_root)
        self._out = Path(output_dir)
        self._say = progress or (lambda m: None)
        self._workers = max(1, workers)
        self._write_lock = threading.Lock()

    def run(
        self,
        cases: Sequence[EvalCase],
        *,
        arms: Sequence[str] = ARM_NAMES,
        repeats: int = 1,
        end_to_end: bool = True,
        e2e_arms: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        stages = ["retrieval", *(["end_to_end"] if end_to_end else [])]
        self._out.mkdir(parents=True, exist_ok=True)
        config = run_config(self._s, arms, repeats, stages)
        (self._out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        credits_start = self._service.budget.spent
        retrieval_rows: list[RetrievalRow] = []
        e2e_rows: list[EndToEndRow] = []
        tasks: list[tuple[EvalCase, CodeIndex, str, int]] = []
        e2e_arms = list(e2e_arms or arms)
        llm = self._llm_factory()
        indexes = self._prepare_indexes(cases)
        for number, case in enumerate(cases, start=1):
            self._say(f"[{number}/{len(cases)}] {case.id}: {case.subject[:70]}")
            index = indexes.get(case.id)
            if index is None:
                continue
            rows = run_retrieval(self._s, self._service, index, llm, case, self._root, arms)
            retrieval_rows.extend(rows)
            for row in rows:
                self._say(f"    retrieval {row.arm:<8} gold rank={row.rank} in_context={row.gold_in_context} {row.latency_ms:.0f} ms")
            self._append("retrieval.jsonl", [asdict(r) for r in rows])
            if end_to_end:
                tasks.extend((case, index, arm, repeat) for repeat in range(1, repeats + 1) for arm in e2e_arms)
        if tasks:
            self._say(f"end-to-end stage: {len(tasks)} runs with {self._workers} worker(s)")
            e2e_rows = self._run_tasks(tasks)
        summary = {
            "config": {k: v for k, v in config.items() if k != "prompts"},
            "cases": [
                {"id": c.id, "subject": c.subject, "gold": sorted(c.gold_keys()), "failing_tests": len(c.failing_tests),
                 "traceback_mentions_gold": c.traceback_mentions_gold}
                for c in cases
            ],
            "retrieval": summarise_retrieval(retrieval_rows, arms),
            "retrieval_when_traceback_misses_gold": summarise_retrieval(
                [r for r in retrieval_rows if not next(c for c in cases if c.id == r.case_id).traceback_mentions_gold], arms
            ),
            "end_to_end": summarise_end_to_end(e2e_rows, e2e_arms),
            "sie_credits_total": self._service.budget.spent - credits_start,
            "finished_at": datetime.now().isoformat(timespec="seconds"),
        }
        (self._out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (self._out / "report.md").write_text(render_report(summary), encoding="utf-8")
        return summary

    def _append(self, name: str, rows: list[dict[str, Any]]) -> None:
        with self._write_lock, (self._out / name).open("a", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")

    def _prepare_indexes(self, cases: Sequence[EvalCase]) -> dict[str, CodeIndex]:
        """Index every case's parent commit, concurrently when ``workers > 1`` (network waits overlap)."""
        def build(case: EvalCase) -> tuple[str, CodeIndex | None]:
            try:
                return case.id, ensure_case_index(self._s, self._service, case, self._root)
            except FixMateError as exc:
                self._say(f"    index failed for {case.id}: {exc}")
                return case.id, None

        started = time.monotonic()
        if self._workers <= 1:
            built = [build(c) for c in cases]
        else:
            with ThreadPoolExecutor(max_workers=self._workers) as pool:
                built = list(pool.map(build, cases))
        self._say(f"indexes ready for {sum(1 for _, i in built if i)}/{len(cases)} cases in {time.monotonic() - started:.0f}s")
        return {case_id: index for case_id, index in built if index is not None}

    def _run_tasks(self, tasks: list[tuple[EvalCase, CodeIndex, str, int]]) -> list[EndToEndRow]:
        """End-to-end runs, in parallel when ``workers > 1``. Each run has its own worktree.
        Repeats > 1 use a fresh LLM client with the reply cache off, so they are new generations."""
        rows: list[EndToEndRow] = []

        def one(task: tuple[EvalCase, CodeIndex, str, int]) -> EndToEndRow | None:
            case, index, arm, repeat = task
            label = f"{case.id} {arm} r{repeat}"
            try:
                row = run_end_to_end(self._s, self._service, index, self._llm_factory(), case, self._root, arm, repeat,
                                     lambda m: None)
            except FixMateError as exc:
                self._say(f"  {label}: failed: {exc}")
                return None
            self._append("end_to_end.jsonl", [asdict(row)])
            self._say(
                f"  {label}: {row.status}; diagnosed {row.diagnosed} correct={row.diagnosis_correct}; "
                f"tokens {row.llm_input_tokens}+{row.llm_output_tokens}; {row.seconds}s"
            )
            return row

        if self._workers <= 1:
            results = [one(t) for t in tasks]
        else:
            with ThreadPoolExecutor(max_workers=self._workers) as pool:
                results = list(pool.map(one, tasks))
        rows.extend(r for r in results if r is not None)
        return rows


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.0f}%"


def render_report(summary: dict[str, Any]) -> str:
    cfg = summary["config"]
    lines = [
        "# FixMate benchmark report",
        "",
        f"- Cases: {len(summary['cases'])} verified real bug-fix commits ({cfg['arms']} arms, {cfg['repeats']} repeat(s))",
        f"- LLM: {cfg['llm']['provider']} / {cfg['llm']['model']} ({cfg['llm']['inference']} inference)",
        f"- SIE models: embed {cfg['sie_models']['embed']}, rerank {cfg['sie_models']['rerank']}, "
        f"extract {cfg['sie_models']['extract']}",
        f"- SIE credits used by this run: {summary['sie_credits_total']} (about ${summary['sie_credits_total'] * 0.00001:.3f})",
        f"- Started {cfg['started_at']}, finished {summary['finished_at']}; FixMate commit {cfg['fixmate_commit']}",
        "",
        "Small sample: differences are indicative only. No statistical significance is claimed.",
        "",
        "## Retrieval (gold = the function the real fix changed)",
        "",
        "| arm | cases | Recall@1 | Recall@5 | Recall@10 | MRR | gold in LLM context | mean latency* |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for arm, r in summary["retrieval"].items():
        lines.append(
            f"| {arm} | {r['cases']} | {r['hits@1']}/{r['cases']} | {r['hits@5']}/{r['cases']} | {r['hits@10']}/{r['cases']} "
            f"| {r['mrr']} | {_pct(r['gold_in_llm_context'])} | {r['mean_latency_ms']:.0f} ms |"
        )
    lines += ["", "*Latency is wall time for parse + retrieval in this run, including any SIE responses served "
              "from FixMate's local cache, so it understates cold SIE latency."]
    hard = summary["retrieval_when_traceback_misses_gold"]
    if any(v["cases"] for v in hard.values()):
        lines += ["", "### Cases where the traceback does not point at the buggy function", "",
                  "| arm | cases | Recall@5 | MRR |", "|---|---|---|---|"]
        for arm, r in hard.items():
            lines.append(f"| {arm} | {r['cases']} | {r['hits@5']}/{r['cases']} | {r['mrr']} |")
    e2e = summary["end_to_end"]
    if e2e:
        lines += [
            "", "## End to end (pass@1, verified by pytest in a disposable worktree)", "",
            "| arm | runs | diagnosis correct | asked instead | valid patch | verified fix | fixes per repeat | target tests passing | mean LLM tokens (in+out) | mean SIE credits | mean time |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for arm, r in e2e.items():
            lines.append(
                f"| {arm} | {r['runs']} | {_pct(r['diagnosis_accuracy'])} | {_pct(r['asked_instead_of_patching'])} "
                f"| {_pct(r['patch_valid_rate'])} | {_pct(r['verified_fix_rate'])} | {r['verified_fixes_per_repeat']} "
                f"| {_pct(r['target_test_pass_rate'])} | {r['mean_llm_input_tokens']:.0f}+{r['mean_llm_output_tokens']:.0f} "
                f"| {r['mean_sie_credits']:.0f} | {r['mean_seconds']:.0f}s |"
            )
    lines += ["", "## Cases", "", "| case | fix commit subject | gold function(s) | traceback points at gold |", "|---|---|---|---|"]
    for case in summary["cases"]:
        lines.append(f"| {case['id']} | {case['subject'][:70]} | {', '.join(case['gold'])} | {case['traceback_mentions_gold']} |")
    return "\n".join(lines) + "\n"
