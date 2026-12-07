from __future__ import annotations

import io
from pathlib import Path

import pytest

from fixmate.safety.approval import (
    ApprovalError,
    ApprovalRequest,
    ConsoleApprover,
    FileApprovalStore,
    PollingApprover,
    RejectingApprover,
    ScriptedApprover,
    diff_digest,
)

DIFF = "--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-return low\n+return high\n"


def request(diff: str = DIFF) -> ApprovalRequest:
    return ApprovalRequest.create("run-1", "Apply patch", "returns the upper bound", diff, {"failing test": "t::x"})


def test_request_is_bound_to_the_diff():
    first, second = request(), request(DIFF + "+extra\n")
    assert first.diff_sha256 == diff_digest(DIFF) and first.diff_sha256 != second.diff_sha256
    assert len(first.id) == 12 and first.id != second.id


@pytest.mark.parametrize("answer", ["yes", "y", "YES", " Y ", "Yes\n"])
def test_console_approves_only_on_an_explicit_yes(answer):
    out = io.StringIO()
    decision = ConsoleApprover(input_fn=lambda prompt: answer, out=out).decide(request())
    assert decision.approved and decision.reviewer == "console"
    shown = out.getvalue()
    assert "+return high" in shown and request().diff_sha256[:12] in shown.replace(diff_digest(DIFF), diff_digest(DIFF))
    assert "never to your repository" in shown and "failing test: t::x" in shown


@pytest.mark.parametrize("answer", ["", "n", "no", "ok", "yep", "approve", "1", "yes please"])
def test_anything_else_is_a_rejection(answer):
    assert not ConsoleApprover(input_fn=lambda prompt: answer, out=io.StringIO()).decide(request()).approved


def test_end_of_input_is_a_rejection():
    def eof(prompt):
        raise EOFError

    decision = ConsoleApprover(input_fn=eof, out=io.StringIO()).decide(request())
    assert not decision.approved and "no input" in decision.comment


def test_rejecting_and_scripted_approvers():
    assert not RejectingApprover().decide(request()).approved
    scripted = ScriptedApprover([True, False])
    assert scripted.decide(request()).approved and not scripted.decide(request()).approved
    assert not scripted.decide(request()).approved  # out of answers: reject
    assert len(scripted.seen) == 3


def test_file_store_lifecycle(tmp_path: Path):
    store = FileApprovalStore(tmp_path / "approvals")
    req = request()
    store.create(req)
    assert store.get(req.id)["status"] == "pending" and [d["request"]["id"] for d in store.pending()] == [req.id]
    store.respond(req.id, True, "alice", "looks right")
    data = store.get(req.id)
    assert data["status"] == "approved" and data["decision"]["reviewer"] == "alice" and store.pending() == []
    with pytest.raises(ApprovalError, match="already answered"):
        store.respond(req.id, False, "bob")


@pytest.mark.parametrize("bad", ["../x", "short", "ZZZZZZZZZZZZ", "a" * 13, ""])
def test_file_store_rejects_malformed_ids(tmp_path, bad):
    with pytest.raises(ApprovalError):
        FileApprovalStore(tmp_path).get(bad)


def test_polling_approver_returns_the_answer_given_while_waiting(tmp_path):
    store = FileApprovalStore(tmp_path)
    req = request()

    def answer_after_one_poll(_seconds):
        store.respond(req.id, True, "ui-user", "approved in the UI")

    decision = PollingApprover(store, sleep=answer_after_one_poll, poll_s=0.01, timeout_s=60).decide(req)
    assert decision.approved and decision.reviewer == "ui-user"


def test_approvals_cli_commands_list_show_and_respond(settings):
    from fixmate import commands

    store = FileApprovalStore(settings.data_dir / "approvals")
    req = request()
    store.create(req)
    out = io.StringIO()
    assert commands.cmd_approvals_list(settings, out) == 0 and req.id in out.getvalue()
    out = io.StringIO()
    commands.cmd_approvals_show(settings, req.id, out)
    assert "+return high" in out.getvalue() and req.diff_sha256 in out.getvalue() and "pending" in out.getvalue()
    commands.cmd_approvals_respond(settings, req.id, True, "tester", "ok", io.StringIO())
    assert store.get(req.id)["status"] == "approved"
    out = io.StringIO()
    commands.cmd_approvals_list(settings, out)
    assert "no pending approvals" in out.getvalue()


def test_polling_approver_rejects_on_timeout(tmp_path):
    store = FileApprovalStore(tmp_path)
    ticks = iter(range(1000))
    approver = PollingApprover(store, sleep=lambda s: None, clock=lambda: next(ticks), timeout_s=5, poll_s=0)
    req = request()
    decision = approver.decide(req)
    assert not decision.approved and decision.reviewer == "timeout"
    assert store.get(req.id)["status"] == "rejected"
