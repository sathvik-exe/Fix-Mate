"""Human approval of proposed changes.

An approval is bound to the EXACT diff the reviewer saw: the request carries the diff's
SHA-256 and the orchestrator only applies a plan whose diff still hashes to that value, so
a patch cannot change between "approve" and "apply".

Approvers:
  * ``ConsoleApprover``  shows the diff in the terminal and asks. Anything except an explicit
    yes (including end-of-input in a non-interactive shell) is a rejection.
  * ``RejectingApprover`` rejects everything (safe default for unattended use).
  * ``FileApprovalStore`` + ``PollingApprover``  persist requests as JSON so the API and the
    Streamlit UI (Sprint 3) can show a pending request and record the answer.
  * ``ScriptedApprover`` answers from a list (tests).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, TextIO

from fixmate.errors import FixMateError

_ID = re.compile(r"^[0-9a-f]{12}$")
YES = {"y", "yes"}


class ApprovalError(FixMateError):
    """An approval request or response was invalid."""


def diff_digest(diff: str) -> str:
    return hashlib.sha256(diff.encode("utf-8", "replace")).hexdigest()


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass(frozen=True)
class ApprovalRequest:
    id: str
    run_id: str
    title: str
    summary: str
    diff: str
    diff_sha256: str
    evidence: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=_now)

    @staticmethod
    def create(run_id: str, title: str, summary: str, diff: str, evidence: dict[str, Any] | None = None) -> ApprovalRequest:
        return ApprovalRequest(uuid.uuid4().hex[:12], run_id, title, summary, diff, diff_digest(diff), evidence or {})


@dataclass(frozen=True)
class ApprovalDecision:
    approved: bool
    reviewer: str
    comment: str = ""
    decided_at: str = field(default_factory=_now)


class Approver(Protocol):
    def decide(self, request: ApprovalRequest) -> ApprovalDecision: ...


class RejectingApprover:
    def decide(self, request: ApprovalRequest) -> ApprovalDecision:
        return ApprovalDecision(False, "policy", "no reviewer available: rejected by default")


class BenchmarkApprover:
    """Approves automatically, for BENCHMARK RUNS ONLY.

    It exists so pass@1 can be measured over many cases without a person in the loop. It is safe
    only because every benchmark patch is applied inside a disposable worktree that is deleted
    afterwards, the original repository is fingerprint-checked, and the repository is on the
    trusted list. Each decision is recorded in the audit log as reviewer ``benchmark-auto``, so a
    benchmark approval can never be mistaken for a human one. Never use it for real repairs.
    """

    reviewer = "benchmark-auto (disposable workspace, not a human review)"

    def decide(self, request: ApprovalRequest) -> ApprovalDecision:
        return ApprovalDecision(True, self.reviewer, "auto-approved for evaluation in a disposable worktree")


class ScriptedApprover:
    """Answers from a fixed list and records what it was shown. For tests."""

    def __init__(self, answers: list[bool]) -> None:
        self._answers = list(answers)
        self.seen: list[ApprovalRequest] = []

    def decide(self, request: ApprovalRequest) -> ApprovalDecision:
        self.seen.append(request)
        approved = self._answers.pop(0) if self._answers else False
        return ApprovalDecision(approved, "scripted", "approved" if approved else "rejected")


class ConsoleApprover:
    def __init__(
        self,
        *,
        input_fn: Callable[[str], str] = input,
        out: TextIO | None = None,
        reviewer: str = "console",
    ) -> None:
        self._input = input_fn
        self._out = out
        self._reviewer = reviewer

    def decide(self, request: ApprovalRequest) -> ApprovalDecision:
        out = self._out or sys.stdout
        print("\n" + "=" * 72, file=out)
        print(f"APPROVAL REQUIRED: {request.title}", file=out)
        print("=" * 72, file=out)
        print(request.summary, file=out)
        if request.evidence:
            print("\nEvidence:", file=out)
            for key, value in request.evidence.items():
                print(f"  - {key}: {value}", file=out)
        print("\nProposed diff (applied only inside a disposable workspace, never to your repository):\n", file=out)
        print(request.diff or "(empty diff)", file=out)
        print(f"diff sha256: {request.diff_sha256}", file=out)
        try:
            answer = self._input("Apply this patch in the isolated workspace? Type 'yes' to approve [no]: ")
        except (EOFError, KeyboardInterrupt):
            return ApprovalDecision(False, self._reviewer, "no input available: rejected")
        approved = answer.strip().lower() in YES
        return ApprovalDecision(approved, self._reviewer, "approved at console" if approved else "rejected at console")


class FileApprovalStore:
    """Approval requests as JSON files: ``<dir>/<id>.json`` with status pending|approved|rejected."""

    def __init__(self, directory: Path) -> None:
        self._dir = Path(directory)
        self._dir.mkdir(parents=True, exist_ok=True)

    def _path(self, request_id: str) -> Path:
        if not _ID.match(request_id):
            raise ApprovalError("invalid approval id")
        return self._dir / f"{request_id}.json"

    def _write(self, request_id: str, data: dict[str, Any]) -> None:
        path = self._path(request_id)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(tmp, path)

    def create(self, request: ApprovalRequest) -> None:
        self._write(request.id, {"status": "pending", "request": asdict(request), "decision": None})

    def get(self, request_id: str) -> dict[str, Any]:
        try:
            return json.loads(self._path(request_id).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ApprovalError(f"approval {request_id} not found") from exc

    def pending(self) -> list[dict[str, Any]]:
        found = []
        for path in sorted(self._dir.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if data.get("status") == "pending":
                found.append(data)
        return found

    def respond(self, request_id: str, approved: bool, reviewer: str, comment: str = "") -> None:
        data = self.get(request_id)
        if data["status"] != "pending":
            raise ApprovalError(f"approval {request_id} was already answered")
        decision = ApprovalDecision(approved, reviewer, comment)
        data.update(status="approved" if approved else "rejected", decision=asdict(decision))
        self._write(request_id, data)


class PollingApprover:
    """Writes the request to a store and waits for someone (API/UI) to answer. Timeout = reject."""

    def __init__(
        self,
        store: FileApprovalStore,
        *,
        poll_s: float = 1.0,
        timeout_s: float = 900.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._store, self._poll, self._timeout, self._sleep, self._clock = store, poll_s, timeout_s, sleep, clock

    def decide(self, request: ApprovalRequest) -> ApprovalDecision:
        self._store.create(request)
        deadline = self._clock() + self._timeout
        while self._clock() < deadline:
            data = self._store.get(request.id)
            if data["status"] != "pending":
                d = data["decision"]
                return ApprovalDecision(bool(d["approved"]), str(d["reviewer"]), str(d.get("comment", "")), str(d["decided_at"]))
            self._sleep(self._poll)
        self._store.respond(request.id, False, "timeout", "no answer in time: rejected")
        return ApprovalDecision(False, "timeout", "no answer in time: rejected")
