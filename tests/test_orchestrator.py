"""End-to-end orchestrator tests: real git worktrees, real pytest subprocesses, fake SIE and LLM."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from fixmate.agent.orchestrator import FixRequest, Orchestrator, RunStatus
from fixmate.config import Settings
from fixmate.repo.indexer import build_index
from fixmate.safety.approval import RejectingApprover, ScriptedApprover
from fixmate.safety.audit import AuditLog
from fixmate.sandbox.workspace import WorkspaceManager, repo_fingerprint
from tests.conftest import SENTINEL_KEY, git
from tests.fakes import (
    GOOD_NEW,
    GOOD_OLD,
    REGRESSING_NEW,
    REGRESSING_OLD,
    USELESS_NEW,
    USELESS_OLD,
    FakeLLM,
    FakeSIE,
    diagnosis_reply,
    patch_reply,
)

FAILING = ("pkg/tests/test_util.py::test_clamp_upper",)


@pytest.fixture
def trusted(settings: Settings) -> Settings:
    return dataclasses.replace(settings, sandbox=dataclasses.replace(settings.sandbox, trusted_repos=("tiny",), timeout_s=120))


@pytest.fixture
def index(git_repo, trusted, service_factory):
    return build_index("tiny", git_repo, trusted, service_factory(FakeSIE()))[0]


def scripted_llm(*patches: str, diagnosis=diagnosis_reply) -> FakeLLM:
    """Diagnosis calls get a diagnosis; patch calls get the next scripted patch."""
    queue = list(patches)

    def responder(messages, n):
        content = messages[1]["content"]
        if 'Return JSON with "hypotheses"' in content:
            return diagnosis(content)
        return queue.pop(0) if len(queue) > 1 else queue[0]

    return FakeLLM(responder)


def make(trusted, service_factory, git_repo, index, llm, approver, **kwargs) -> Orchestrator:
    return Orchestrator(
        trusted,
        service_factory(FakeSIE()),
        index,
        llm,
        repo_name="tiny",
        source_repo=git_repo,
        approver=approver,
        **kwargs,
    )


def run(orchestrator: Orchestrator, git_repo: Path, **kwargs):
    return orchestrator.run(FixRequest(base_ref="HEAD", failing_tests=FAILING, **kwargs))


def events(result) -> list[dict]:
    return [json.loads(line) for line in result.audit_path.read_text(encoding="utf-8").splitlines()]


def kinds(result) -> list[str]:
    return [e["event"] for e in events(result)]


GOOD = patch_reply(GOOD_OLD, GOOD_NEW)


# ------------------------------------------------------------------ happy path


def test_approved_patch_is_verified_in_the_workspace_and_the_original_is_untouched(
    trusted, service_factory, git_repo, index
):
    before = repo_fingerprint(git_repo)
    original = (git_repo / "pkg" / "util.py").read_bytes()
    approver = ScriptedApprover([True])
    result = run(make(trusted, service_factory, git_repo, index, scripted_llm(GOOD), approver), git_repo)

    assert result.status is RunStatus.FIXED, result.reason
    assert result.reproduction["status"] == "failed"  # the bug was reproduced first
    attempt = result.attempts[0]
    assert attempt.outcome == "verified" and attempt.approval["approved"]
    assert attempt.target_run["status"] == "passed" and attempt.regression_run["status"] == "passed"
    assert attempt.regressions == [] and "pkg/tests/test_util.py::test_clamp_upper" in attempt.fixed_tests
    assert attempt.baseline["counts"]["failed"] == 1 and attempt.baseline["counts"]["passed"] >= 3
    assert "+        return high" in result.final_diff and Path(result.patch_file).read_text(encoding="utf-8") == result.final_diff
    assert result.original_unchanged is True and repo_fingerprint(git_repo) == before
    assert (git_repo / "pkg" / "util.py").read_bytes() == original
    assert result.workspace_path is None and WorkspaceManager(trusted.workspaces_dir).list_workspaces() == []
    assert "restricted-local" in result.isolation
    # The reviewer saw the diff, the baseline and the isolation warning before anything was applied.
    shown = approver.seen[0]
    assert "return high" in shown.diff and "restricted-local" in shown.evidence["isolation"]
    assert "1 failing" in shown.evidence["regression set before the patch"]


def test_audit_log_records_the_whole_run_and_leaks_nothing(trusted, service_factory, git_repo, index):
    result = run(make(trusted, service_factory, git_repo, index, scripted_llm(GOOD), ScriptedApprover([True])), git_repo)
    assert AuditLog.verify(result.audit_path).ok
    seq = kinds(result)
    for expected in (
        "run.start", "workspace.created", "test.run.start", "test.run.end", "diagnosis.result", "patch.proposed",
        "approval.requested", "approval.decision", "file.modified", "verification.result", "workspace.removed",
        "original.verified", "run.end",
    ):
        assert expected in seq, expected
    assert seq.index("approval.decision") < seq.index("file.modified")  # nothing was written before approval
    modified = next(e for e in events(result) if e["event"] == "file.modified")
    assert modified["data"]["path"] == "pkg/util.py" and modified["data"]["sha256_before"] != modified["data"]["sha256_after"]
    decision = next(e for e in events(result) if e["event"] == "approval.decision")
    assert decision["actor"] == "human" and decision["data"]["approved"] is True
    start = next(e for e in events(result) if e["event"] == "test.run.start")
    assert "argv" in start["data"] and "PYTHONPATH" in start["data"]["env_names"]
    text = result.audit_path.read_text(encoding="utf-8")
    assert SENTINEL_KEY not in text and "sk-sie-" not in text
    assert (result.run_dir / "result.json").exists()


def test_keep_workspace_leaves_the_patched_worktree_for_inspection(trusted, service_factory, git_repo, index):
    orchestrator = make(trusted, service_factory, git_repo, index, scripted_llm(GOOD), ScriptedApprover([True]))
    result = run(orchestrator, git_repo, keep_workspace=True)
    workspace = Path(result.workspace_path)
    assert "return high" in (workspace / "pkg" / "util.py").read_text(encoding="utf-8")
    assert "return high" not in (git_repo / "pkg" / "util.py").read_text(encoding="utf-8")
    WorkspaceManager(trusted.workspaces_dir)._discard(git_repo, workspace, workspace.parent)


# ------------------------------------------------------------------- approval


def test_rejection_stops_the_run_and_modifies_nothing(trusted, service_factory, git_repo, index):
    before = repo_fingerprint(git_repo)
    approver = ScriptedApprover([False])
    result = run(make(trusted, service_factory, git_repo, index, scripted_llm(GOOD), approver), git_repo, keep_workspace=True)
    assert result.status is RunStatus.REJECTED and "rejected by scripted" in result.reason
    assert [a.outcome for a in result.attempts] == ["rejected"]
    assert "file.modified" not in kinds(result) and result.attempts[0].target_run is None  # nothing applied or re-tested
    workspace = Path(result.workspace_path)
    assert "return low" in (workspace / "pkg" / "util.py").read_text(encoding="utf-8")  # not even the workspace changed
    assert repo_fingerprint(git_repo) == before and result.original_unchanged is True
    WorkspaceManager(trusted.workspaces_dir)._discard(git_repo, workspace, workspace.parent)


def test_default_rejecting_approver_never_applies_anything(trusted, service_factory, git_repo, index):
    result = run(make(trusted, service_factory, git_repo, index, scripted_llm(GOOD), RejectingApprover()), git_repo)
    assert result.status is RunStatus.REJECTED and "file.modified" not in kinds(result)


# ------------------------------------------------------- verification and retry


def test_a_patch_that_does_not_fix_the_test_is_reverted_and_the_second_attempt_can_succeed(
    trusted, service_factory, git_repo, index
):
    useless = patch_reply(USELESS_OLD, USELESS_NEW)
    llm = scripted_llm(useless, GOOD)
    result = run(make(trusted, service_factory, git_repo, index, llm, ScriptedApprover([True, True])), git_repo)
    assert result.status is RunStatus.FIXED and [a.outcome for a in result.attempts] == ["target_still_failing", "verified"]
    revert = next(e for e in events(result) if e["event"] == "patch.reverted")
    assert revert["data"]["restored_exactly"] is True
    second_diagnosis_prompt = [c for c in llm.calls if 'Return JSON with "hypotheses"' in c[1]["content"]][1][1]["content"]
    assert "Previous attempt FAILED verification" in second_diagnosis_prompt and "still fails" in second_diagnosis_prompt
    assert "return value + 0" not in result.final_diff  # the useless edit was undone before attempt 2


def test_a_patch_that_breaks_passing_tests_is_a_regression_not_a_fix(trusted, service_factory, git_repo, index):
    llm = scripted_llm(patch_reply(REGRESSING_OLD, REGRESSING_NEW))
    result = run(make(trusted, service_factory, git_repo, index, llm, ScriptedApprover([True, True])), git_repo, max_attempts=1)
    attempt = result.attempts[0]
    assert result.status is RunStatus.VERIFICATION_FAILED and attempt.outcome == "regression"
    assert attempt.target_run["status"] == "passed"  # the failing test was fixed ...
    assert "pkg/tests/test_util.py::test_clamp_lower" in attempt.regressions  # ... but others broke
    assert result.final_diff == "" and result.patch_file is None


def test_retry_limit_is_strict(trusted, service_factory, git_repo, index):
    useless = patch_reply(USELESS_OLD, USELESS_NEW)
    llm = scripted_llm(useless)
    approver = ScriptedApprover([True] * 10)
    result = run(make(trusted, service_factory, git_repo, index, llm, approver), git_repo, max_attempts=2)
    assert result.status is RunStatus.VERIFICATION_FAILED and len(result.attempts) == 2
    assert len(approver.seen) == 2 and len(llm.calls) == 4  # exactly 2 diagnosis + 2 patch calls, never a third
    assert kinds(result).count("patch.reverted") == 2


def test_default_attempt_limit_comes_from_settings(trusted, service_factory, git_repo, index):
    useless = patch_reply(USELESS_OLD, USELESS_NEW)
    result = run(make(trusted, service_factory, git_repo, index, scripted_llm(useless), ScriptedApprover([True] * 9)), git_repo)
    assert len(result.attempts) == trusted.agent.max_attempts == 2


def test_invalid_patches_never_reach_the_approver(trusted, service_factory, git_repo, index):
    bad = patch_reply("text that is not in the file", "x")
    approver = ScriptedApprover([True])
    result = run(make(trusted, service_factory, git_repo, index, scripted_llm(bad), approver), git_repo)
    assert result.status is RunStatus.PATCH_FAILED and approver.seen == []
    assert [a.outcome for a in result.attempts] == ["patch_invalid", "patch_invalid"]
    assert "file.modified" not in kinds(result)


def test_a_patch_that_edits_a_test_is_refused_before_approval(trusted, service_factory, git_repo, index):
    cheat = patch_reply("== 10", "== 0", path="pkg/tests/test_util.py")
    approver = ScriptedApprover([True])
    result = run(make(trusted, service_factory, git_repo, index, scripted_llm(cheat), approver), git_repo)
    assert result.status is RunStatus.PATCH_FAILED and approver.seen == []
    assert "not editable" in result.attempts[0].note


# ------------------------------------------------------------------ stop rules


def test_uncertain_diagnosis_stops_and_asks_instead_of_patching(trusted, service_factory, git_repo, index):
    llm = scripted_llm(GOOD, diagnosis=lambda c: json.dumps({
        "hypotheses": [{"chunk": "none", "location_hint": "?", "mechanism": "unknown", "evidence": [], "confidence": 0.3}],
        "clarifying_questions": ["Which input triggers this?"],
    }))
    approver = ScriptedApprover([True])
    result = run(make(trusted, service_factory, git_repo, index, llm, approver), git_repo)
    assert result.status is RunStatus.NEEDS_INFO and result.questions == ["Which input triggers this?"]
    assert approver.seen == [] and len(result.attempts) == 1 and "file.modified" not in kinds(result)
    assert len(llm.calls) == 1  # one diagnosis call, no patch call


def test_a_failure_that_does_not_reproduce_is_not_patched(trusted, service_factory, git_repo, index):
    llm = scripted_llm(GOOD)
    orchestrator = make(trusted, service_factory, git_repo, index, llm, ScriptedApprover([True]))
    result = orchestrator.run(
        FixRequest(base_ref="HEAD", failing_tests=("pkg/tests/test_util.py::test_clamp_lower",))
    )
    assert result.status is RunStatus.NOT_REPRODUCED and result.attempts == [] and llm.calls == []


def test_untrusted_repositories_are_refused_before_any_code_runs(settings, service_factory, git_repo, index):
    orchestrator = Orchestrator(
        settings, service_factory(FakeSIE()), index, scripted_llm(GOOD),
        repo_name="tiny", source_repo=git_repo, approver=ScriptedApprover([True]),
    )
    result = run(orchestrator, git_repo)
    assert result.status is RunStatus.REFUSED and "trusted_repos" in result.reason
    assert not any(k.startswith("test.run") for k in kinds(result))
    assert WorkspaceManager(settings.workspaces_dir).list_workspaces() == []
    assert result.original_unchanged is None  # the repository was never even touched


def test_exhausted_sie_budget_stops_the_run_cleanly(trusted, service_factory, git_repo, index):
    broke = service_factory(FakeSIE(), limit=10)
    broke.budget.record(op="earlier", model="m", credits=10)
    orchestrator = Orchestrator(
        trusted, broke, index, scripted_llm(GOOD), repo_name="tiny", source_repo=git_repo, approver=ScriptedApprover([True]),
    )
    result = run(orchestrator, git_repo)
    assert result.status is RunStatus.BUDGET_STOPPED and "budget" in result.reason.lower()
    assert result.original_unchanged is True and WorkspaceManager(trusted.workspaces_dir).list_workspaces() == []


def test_index_for_another_commit_is_refused(trusted, service_factory, git_repo, index):
    (git_repo / "pkg" / "extra.py").write_text("x = 1\n", encoding="utf-8")
    git(git_repo, "add", "-A")
    git(git_repo, "commit", "-qm", "second")
    orchestrator = make(trusted, service_factory, git_repo, index, scripted_llm(GOOD), ScriptedApprover([True]))
    result = run(orchestrator, git_repo)  # HEAD is now the second commit, the index is for the first
    assert result.status is RunStatus.ERROR and "index is for commit" in result.reason


def test_unexpected_exceptions_still_produce_a_clean_recorded_result(trusted, service_factory, git_repo, index):
    class Exploding:
        def decide(self, request):
            raise RuntimeError("boom with sk-sie-SECRETSECRET123")

    result = run(make(trusted, service_factory, git_repo, index, scripted_llm(GOOD), Exploding()), git_repo)
    assert result.status is RunStatus.ERROR and "RuntimeError" in result.reason and "SECRET" not in result.reason
    assert result.original_unchanged is True and WorkspaceManager(trusted.workspaces_dir).list_workspaces() == []
    assert AuditLog.verify(result.audit_path).ok and "run.exception" in kinds(result)


def test_progress_callback_reports_each_stage(trusted, service_factory, git_repo, index):
    messages: list[str] = []
    orchestrator = make(trusted, service_factory, git_repo, index, scripted_llm(GOOD), ScriptedApprover([True]), progress=messages.append)
    run(orchestrator, git_repo)
    joined = "\n".join(messages)
    assert "workspace ready" in joined and "running tests [reproduce]" in joined and "patch applied" in joined
