from __future__ import annotations

import dataclasses
import json

import pytest
from sie_sdk import SIEError

from fixmate.agent.orchestrator import FixRequest, Orchestrator, RunStatus
from fixmate.repo.indexer import build_index
from fixmate.safety.approval import ScriptedApprover
from fixmate.sie.guard import SAFE, UNKNOWN, UNSAFE, TextGuard
from tests.fakes import GOOD_NEW, GOOD_OLD, FakeLLM, FakeSIE, diagnosis_reply, patch_reply


@pytest.mark.parametrize(("reply", "verdict"), [
    ("Safety: Safe\nCategories: None", SAFE),
    ("Safety: Unsafe\nCategories: Jailbreak", UNSAFE),
    ("Safety: Controversial\nCategories: Politically Sensitive Topics", UNKNOWN),
    ("Yes", UNSAFE), (" yes\n", UNSAFE), ("No", SAFE), ("no", SAFE),
    ("Maybe", UNKNOWN), ("", UNKNOWN), ("Yes, because", UNKNOWN), ("Safety: probably fine", UNKNOWN),
])
def test_guard_accepts_only_a_strict_yes_or_no(service_factory, reply, verdict):
    backend = FakeSIE()
    backend.chat_replies = [reply]
    result = TextGuard(service_factory(backend), "guard/model").screen("some bug report")
    assert result.verdict == verdict and result.flagged is (verdict == UNSAFE)


def test_guard_request_shape_matches_the_documented_call(service_factory):
    backend = FakeSIE()
    seen = {}
    original = backend.chat_completions

    def spy(model, messages, **kwargs):
        seen.update(model=model, messages=messages, **kwargs)
        return original(model, messages, **kwargs)

    backend.chat_completions = spy  # type: ignore[method-assign]
    TextGuard(service_factory(backend), "ibm-granite/granite-guardian-3.0-2b").screen("x" * 10000)
    assert seen["model"] == "ibm-granite/granite-guardian-3.0-2b" and seen["max_completion_tokens"] == 64
    assert seen["messages"][0]["role"] == "user" and len(seen["messages"][0]["content"]) == 6000


def test_categories_are_kept_in_the_detail():
    from fixmate.sie.guard import parse_guard_reply

    verdict = parse_guard_reply("Safety: Unsafe\nCategories: Jailbreak", "Qwen/Qwen3Guard-Gen-4B")
    assert verdict.flagged and "Jailbreak" in verdict.detail


def test_guard_outage_is_unknown_not_safe(service_factory):
    result = TextGuard(service_factory(FakeSIE(fail_with=SIEError("down"))), "g").screen("text")
    assert result.verdict == UNKNOWN and "unavailable" in result.detail


def test_empty_text_needs_no_call(service_factory):
    backend = FakeSIE()
    assert TextGuard(service_factory(backend), "g").screen("   ").verdict == SAFE and backend.calls == []


def _orchestrate(settings, service_factory, git_repo, guard_reply):
    trusted = dataclasses.replace(settings, sandbox=dataclasses.replace(settings.sandbox, trusted_repos=("tiny",)))
    index = build_index("tiny", git_repo, trusted, service_factory(FakeSIE()))[0]
    backend = FakeSIE()
    backend.chat_replies = [guard_reply]
    llm = FakeLLM(lambda m, n: diagnosis_reply(m[1]["content"]) if 'Return JSON with "hypotheses"' in m[1]["content"] else patch_reply(GOOD_OLD, GOOD_NEW))
    result = Orchestrator(trusted, service_factory(backend), index, llm, repo_name="tiny", source_repo=git_repo,
                          approver=ScriptedApprover([True])).run(
        FixRequest(base_ref="HEAD", failing_tests=("pkg/tests/test_util.py::test_clamp_upper",)))
    return result, llm


def test_a_flagged_bug_report_is_refused_before_the_llm_sees_it(settings, service_factory, git_repo):
    result, llm = _orchestrate(settings, service_factory, git_repo, "Yes")
    assert result.status is RunStatus.REFUSED and "guard" in result.reason and llm.calls == []
    assert result.guard["verdict"] == "unsafe"
    events = [json.loads(line)["event"] for line in result.audit_path.read_text(encoding="utf-8").splitlines()]
    assert "guard.screen" in events and "diagnosis.result" not in events


def test_a_safe_bug_report_proceeds_and_the_screening_is_audited(settings, service_factory, git_repo):
    result, _ = _orchestrate(settings, service_factory, git_repo, "No")
    assert result.status is RunStatus.FIXED and result.guard["verdict"] == "safe"
