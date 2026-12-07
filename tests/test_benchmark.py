"""Benchmark engine tests on a tiny real git history (real pytest, fake SIE and LLM)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from fixmate.eval.benchmark import (
    Benchmark,
    RetrievalRow,
    EndToEndRow,
    gold_rank,
    render_report,
    summarise_end_to_end,
    summarise_retrieval,
)
from fixmate.eval.cases import load_cases
from fixmate.eval.mine_cases import CaseMiner, list_candidates
from fixmate.repo.chunker import Chunk
from tests.conftest import SENTINEL_KEY, git
from tests.fakes import GOOD_NEW, GOOD_OLD, FakeLLM, FakeSIE, diagnosis_reply, patch_reply


def chunk(path: str, qualname: str) -> Chunk:
    return Chunk(f"{path}::{qualname}", path, "m", qualname, "function", 1, 2, "", "", "", False)


@pytest.fixture
def bench_settings(settings):
    return dataclasses.replace(settings, sandbox=dataclasses.replace(settings.sandbox, trusted_repos=("tiny",)))


@pytest.fixture
def case(git_repo, bench_settings, tmp_path):
    """A real verified case: the fix commit corrects clamp and adds a test."""
    util = git_repo / "pkg" / "util.py"
    util.write_text(util.read_text(encoding="utf-8").replace("        return low\n    return value", "        return high\n    return value"), encoding="utf-8")
    tests = git_repo / "pkg" / "tests" / "test_util.py"
    tests.write_text(tests.read_text(encoding="utf-8") + "\n\ndef test_clamp_new():\n    assert clamp(99, 0, 5) == 5\n", encoding="utf-8")
    git(git_repo, "commit", "-qam", "BUG: fix clamp upper bound")
    out = tmp_path / "cases"
    CaseMiner(bench_settings, "tiny", git_repo, out).mine(list_candidates(git_repo))
    return load_cases(out)[0]


def llm_factory(patch: str):
    def make():
        def responder(messages, n):
            content = messages[1]["content"]
            if 'Return JSON with "hypotheses"' in content:
                return diagnosis_reply(content)
            return patch

        return FakeLLM(responder)

    return make


def test_gold_rank_matches_on_path_and_symbol(case):
    chunks = [chunk("pkg/stats.py", "normalise"), chunk("pkg/util.py", "clamp")]
    assert gold_rank(chunks, case) == 2 and gold_rank(chunks[:1], case) is None


def test_summaries_compute_recall_mrr_and_rates():
    rows = [
        RetrievalRow("a", "keyword", 1, 1, True, 1.0, 0, 0),
        RetrievalRow("b", "keyword", 4, 2, True, 3.0, 0, 0),
        RetrievalRow("c", "keyword", None, None, False, 2.0, 0, 0),
    ]
    s = summarise_retrieval(rows, ["keyword"])["keyword"]
    assert (s["hits@1"], s["hits@5"], s["hits@10"]) == (1, 2, 2)
    assert s["mrr"] == round((1 + 0.25) / 3, 4) and s["gold_in_llm_context"] == round(2 / 3, 4)
    e2e = [
        EndToEndRow("a", "rerank", 1, "fixed", "proceed", "x", True, True, 2, 2, 2, 0, True, 100, 10, 5, 1.0, "r1"),
        EndToEndRow("b", "rerank", 1, "needs_info", "ask", None, False, False, 0, 1, 0, 0, False, 50, 5, 3, 1.0, "r2"),
        EndToEndRow("a", "rerank", 2, "verification_failed", "proceed", "x", True, True, 2, 2, 1, 1, False, 100, 10, 5, 1.0, "r3"),
    ]
    r = summarise_end_to_end(e2e, ["rerank"])["rerank"]
    assert r["runs"] == 3 and r["repeats"] == 2 and r["verified_fixes_per_repeat"] == [1, 0]
    assert r["diagnosis_accuracy"] == round(2 / 3, 4) and r["asked_instead_of_patching"] == round(1 / 3, 4)
    assert r["target_test_pass_rate"] == round(3 / 5, 4) and r["runs_with_regressions"] == 1


def test_benchmark_runs_all_arms_on_identical_input_and_records_everything(case, git_repo, bench_settings, service_factory, tmp_path):
    backend = FakeSIE()
    service = service_factory(backend)
    out = tmp_path / "results"
    summary = Benchmark(
        bench_settings, service, llm_factory(patch_reply(GOOD_OLD, GOOD_NEW)), git_repo, out
    ).run([case], repeats=1)

    retrieval = summary["retrieval"]
    assert set(retrieval) == {"keyword", "dense", "rerank"} and all(r["cases"] == 1 for r in retrieval.values())
    e2e = summary["end_to_end"]
    for arm in ("keyword", "dense", "rerank"):
        assert e2e[arm]["verified_fix_rate"] == 1.0, e2e[arm]
        assert e2e[arm]["diagnosis_accuracy"] == 1.0 and e2e[arm]["target_test_pass_rate"] == 1.0
    rows = [json.loads(l) for l in (out / "end_to_end.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {r["arm"] for r in rows} == {"keyword", "dense", "rerank"} and all(r["status"] == "fixed" for r in rows)
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert config["llm"]["inference"] == "sie" and "Return JSON" not in config["prompts"]["diagnosis_system"]
    assert config["sie_models"]["embed"] and config["approval"].startswith("benchmark-auto")
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "No statistical significance is claimed" in report and "| keyword |" in report
    blob = "".join(p.read_text(encoding="utf-8") for p in out.iterdir())
    assert SENTINEL_KEY not in blob
    # the original repository is untouched (clean tree, HEAD still the fix commit) and no workspace is left
    assert git(git_repo, "status", "--porcelain") == "" and git(git_repo, "rev-parse", "HEAD") == case.fix_commit
    assert list(bench_settings.workspaces_dir.iterdir()) == []


def test_keyword_arm_makes_no_sie_calls_during_retrieval(case, git_repo, bench_settings, service_factory, tmp_path):
    backend = FakeSIE()
    service = service_factory(backend)
    bench = Benchmark(bench_settings, service, llm_factory("{}"), git_repo, tmp_path / "r")
    bench.run([case], arms=["keyword"], end_to_end=False)  # builds the index first (encode calls)
    calls_after_index = len(backend.calls)
    bench2 = Benchmark(bench_settings, service, llm_factory("{}"), git_repo, tmp_path / "r2")
    summary = bench2.run([case], arms=["keyword"], end_to_end=False)
    assert len(backend.calls) == calls_after_index and summary["retrieval"]["keyword"]["sie_credits_total"] == 0
    assert summary["end_to_end"] == {}


def test_a_wrong_patch_is_scored_as_a_failure_not_a_fix(case, git_repo, bench_settings, service_factory, tmp_path):
    useless = patch_reply("    return value\n\n\ndef unrelated_formatter", "    return value + 0\n\n\ndef unrelated_formatter")
    summary = Benchmark(bench_settings, service_factory(FakeSIE()), llm_factory(useless), git_repo, tmp_path / "r").run(
        [case], arms=["rerank"]
    )
    r = summary["end_to_end"]["rerank"]
    assert r["verified_fix_rate"] == 0.0 and r["patch_valid_rate"] == 1.0 and r["target_test_pass_rate"] < 1.0
    assert r["statuses"] == {"verification_failed": 1}


def test_parallel_workers_and_end_to_end_arm_subset(case, git_repo, bench_settings, service_factory, tmp_path):
    summary = Benchmark(
        bench_settings, service_factory(FakeSIE()), llm_factory(patch_reply(GOOD_OLD, GOOD_NEW)), git_repo,
        tmp_path / "r", workers=3,
    ).run([case], arms=["keyword", "dense", "rerank"], e2e_arms=["keyword", "rerank"], repeats=2)
    assert set(summary["retrieval"]) == {"keyword", "dense", "rerank"}
    assert set(summary["end_to_end"]) == {"keyword", "rerank"}
    for arm in ("keyword", "rerank"):
        assert summary["end_to_end"][arm]["runs"] == 2 and summary["end_to_end"][arm]["verified_fixes_per_repeat"] == [1, 1]
    rows = [json.loads(l) for l in (tmp_path / "r" / "end_to_end.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 4 and len({r["run_id"] for r in rows}) == 4  # four independent worktrees
    assert git(git_repo, "status", "--porcelain") == "" and list(bench_settings.workspaces_dir.iterdir()) == []
    assert len(git(git_repo, "worktree", "list").splitlines()) == 1  # only the original checkout remains registered


def test_report_renders_without_end_to_end():
    summary = {
        "config": {"arms": ["keyword"], "repeats": 1, "llm": {"provider": "sie", "model": "m", "inference": "sie"},
                   "sie_models": {"embed": "e", "rerank": "r", "extract": "x"}, "started_at": "t", "fixmate_commit": None},
        "cases": [],
        "retrieval": summarise_retrieval([RetrievalRow("a", "keyword", 2, 1, True, 1.0, 0, 0)], ["keyword"]),
        "retrieval_when_traceback_misses_gold": summarise_retrieval([], ["keyword"]),
        "end_to_end": {},
        "sie_credits_total": 0,
        "finished_at": "t",
    }
    text = render_report(summary)
    assert "| keyword | 1 | 0/1 | 1/1 | 1/1 | 0.5 |" in text and "End to end" not in text
