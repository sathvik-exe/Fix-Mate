from __future__ import annotations

import json
from pathlib import Path

import pytest

from fixmate.errors import ActionBlocked, ApprovalDenied, ApprovalRequired
from fixmate.safety.audit import AuditLog
from fixmate.safety.commands import Decision
from fixmate.safety.paths import PathGuard
from fixmate.safety.policy import ActionKind, ActionRequest, PolicyEngine


@pytest.fixture
def audit(tmp_path: Path) -> AuditLog:
    return AuditLog(tmp_path / "audit" / "run.jsonl", run_id="r1")


@pytest.fixture
def engine(tmp_path: Path, audit: AuditLog) -> PolicyEngine:
    project = tmp_path / "project"
    (project / "pkg").mkdir(parents=True)
    return PolicyEngine(PathGuard(project), audit)


def _events(audit: AuditLog) -> list[dict]:
    return [json.loads(line) for line in audit.path.read_text(encoding="utf-8").splitlines()]


def test_reading_a_source_file_is_allowed(engine):
    decision = engine.evaluate(ActionRequest(ActionKind.READ_FILE, path="pkg/mod.py"))
    assert decision.decision is Decision.ALLOW


def test_reading_secrets_or_escaping_is_blocked(engine):
    assert engine.evaluate(ActionRequest(ActionKind.READ_FILE, path=".env")).decision is Decision.BLOCK
    assert engine.evaluate(ActionRequest(ActionKind.READ_FILE, path="../x")).decision is Decision.BLOCK


def test_writes_need_an_approved_change(engine):
    request = ActionRequest(ActionKind.WRITE_FILE, path="pkg/mod.py")
    assert engine.evaluate(request).decision is Decision.NEEDS_APPROVAL
    approved = ActionRequest(ActionKind.WRITE_FILE, path="pkg/mod.py", approved=True)
    assert engine.evaluate(approved).decision is Decision.ALLOW


def test_approval_never_overrides_a_block(engine):
    for path in ("tests/test_a.py", ".git/config", "../escape.py", ".env"):
        decision = engine.evaluate(ActionRequest(ActionKind.WRITE_FILE, path=path, approved=True))
        assert decision.decision is Decision.BLOCK, path


def test_deleting_is_always_blocked(engine):
    decision = engine.evaluate(ActionRequest(ActionKind.DELETE_PATH, path="pkg/mod.py", approved=True))
    assert decision.decision is Decision.BLOCK and decision.rule == "delete-forbidden"


def test_run_tests_is_allowed_and_flags_are_rejected(engine):
    ok = engine.evaluate(ActionRequest(ActionKind.RUN_TESTS, test_targets=("pkg/test_mod.py::test_x",)))
    assert ok.decision is Decision.ALLOW
    flagged = engine.evaluate(ActionRequest(ActionKind.RUN_TESTS, test_targets=("--rootdir=..",)))
    assert flagged.decision is Decision.BLOCK


def test_run_tests_outside_root_is_blocked(engine):
    decision = engine.evaluate(ActionRequest(ActionKind.RUN_TESTS, test_targets=("../other/tests",)))
    assert decision.decision is Decision.BLOCK


def test_destructive_command_is_blocked_and_risky_one_needs_approval(engine):
    assert engine.evaluate(ActionRequest(ActionKind.RUN_COMMAND, command="rm -rf /")).decision is Decision.BLOCK
    assert (
        engine.evaluate(ActionRequest(ActionKind.RUN_COMMAND, command="pip install requests")).decision
        is Decision.NEEDS_APPROVAL
    )


@pytest.mark.parametrize("kind", [ActionKind.APPLY_PATCH, ActionKind.GIT_COMMIT, ActionKind.OPEN_PR, ActionKind.NETWORK_ACCESS])
def test_shared_state_actions_need_approval(engine, kind):
    assert engine.evaluate(ActionRequest(kind)).decision is Decision.NEEDS_APPROVAL
    assert engine.evaluate(ActionRequest(kind, approved=True)).decision is Decision.ALLOW


def test_missing_inputs_are_blocked(engine):
    assert engine.evaluate(ActionRequest(ActionKind.RUN_COMMAND)).decision is Decision.BLOCK
    assert engine.evaluate(ActionRequest(ActionKind.READ_FILE)).decision is Decision.BLOCK


def test_enforce_raises_for_blocked_and_unapproved_actions(engine):
    with pytest.raises(ActionBlocked) as blocked:
        engine.enforce(ActionRequest(ActionKind.RUN_COMMAND, command="git push --force"))
    assert blocked.value.decision.rule == "git-push-force"
    with pytest.raises(ApprovalRequired):
        engine.enforce(ActionRequest(ActionKind.APPLY_PATCH, description="fix parser"))


def test_enforce_uses_the_approver_and_logs_the_answer(engine, audit):
    request = ActionRequest(ActionKind.APPLY_PATCH, description="fix parser")
    assert engine.enforce(request, approver=lambda d: True).decision is Decision.ALLOW
    with pytest.raises(ApprovalDenied):
        engine.enforce(request, approver=lambda d: False)
    approvals = [e for e in _events(audit) if e["event"] == "policy.approval"]
    assert [a["data"]["granted"] for a in approvals] == [True, False]
    assert all(a["actor"] == "human" for a in approvals)


def test_every_decision_is_audited_including_blocked_ones(engine, audit):
    engine.evaluate(ActionRequest(ActionKind.READ_FILE, path="pkg/mod.py"))
    engine.evaluate(ActionRequest(ActionKind.RUN_COMMAND, command="rm -rf /"))
    events = [e for e in _events(audit) if e["event"] == "policy.decision"]
    assert [e["data"]["decision"] for e in events] == ["allow", "block"]
    assert events[1]["data"]["command"] == "rm -rf /"
    assert AuditLog.verify(audit.path).ok


def test_engine_works_without_an_audit_log(tmp_path):
    engine = PolicyEngine(PathGuard(tmp_path))
    assert engine.evaluate(ActionRequest(ActionKind.RUN_COMMAND, command="rm -rf /")).decision is Decision.BLOCK
