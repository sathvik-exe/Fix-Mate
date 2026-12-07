"""The single gate every agent action passes through.

``PolicyEngine.evaluate`` turns an ``ActionRequest`` into a ``PolicyDecision`` and
writes it to the audit log, including blocked actions. ``enforce`` additionally
raises when the action may not proceed and asks an approver for NEEDS_APPROVAL
actions.

Rules in one place:
  * Reads and writes go through the PathGuard (inside the root, no secrets; writes
    also refuse tests/CI/dependency files).
  * A WRITE is only allowed once the change has been approved by a human
    (``approved=True``): applying a patch is a change to project state.
  * Deleting paths is never allowed.
  * Commands and test runs go through the command classifier.
  * Applying patches, committing, opening PRs and network access need approval.
  * ``approved=True`` satisfies approval gates but can NEVER override a BLOCK.

``approved`` is a plain flag set by the orchestrator after a human approves in the
UI or API. The engine records approvals in the audit log, but it cannot verify who
set the flag; Phase 5 ties it to a stored approval record.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from fixmate.errors import ActionBlocked, ApprovalDenied, ApprovalRequired
from fixmate.safety.audit import AuditLog
from fixmate.safety.commands import CommandVerdict, Decision, classify_command
from fixmate.safety.paths import PathGuard


class ActionKind(str, Enum):
    READ_FILE = "read_file"
    WRITE_FILE = "write_file"
    DELETE_PATH = "delete_path"
    RUN_COMMAND = "run_command"
    RUN_TESTS = "run_tests"
    APPLY_PATCH = "apply_patch"
    GIT_COMMIT = "git_commit"
    OPEN_PR = "open_pr"
    NETWORK_ACCESS = "network_access"


@dataclass(frozen=True)
class ActionRequest:
    kind: ActionKind
    actor: str = "agent"
    path: str | None = None
    command: str | tuple[str, ...] | None = None
    test_targets: tuple[str, ...] = ()
    description: str = ""
    approved: bool = False


@dataclass(frozen=True)
class PolicyDecision:
    decision: Decision
    rule: str
    reason: str
    request: ActionRequest
    path: Path | None = None

    @property
    def allowed(self) -> bool:
        return self.decision is Decision.ALLOW


Approver = Callable[[PolicyDecision], bool]

_APPROVAL_GATED = {
    ActionKind.APPLY_PATCH: "Applying a patch changes project state.",
    ActionKind.GIT_COMMIT: "Committing records a change in history.",
    ActionKind.OPEN_PR: "Opening a pull request publishes changes.",
    ActionKind.NETWORK_ACCESS: "Network access can exfiltrate data or fetch code.",
}


class PolicyEngine:
    def __init__(self, guard: PathGuard, audit: AuditLog | None = None) -> None:
        self._guard = guard
        self._audit = audit

    @property
    def guard(self) -> PathGuard:
        return self._guard

    # ------------------------------------------------------------------- rules

    def _decide(self, request: ActionRequest) -> PolicyDecision:
        kind = request.kind

        if kind is ActionKind.DELETE_PATH:
            return PolicyDecision(Decision.BLOCK, "delete-forbidden", "deleting paths is never allowed", request)

        if kind in (ActionKind.READ_FILE, ActionKind.WRITE_FILE):
            if request.path is None:
                return PolicyDecision(Decision.BLOCK, "missing-path", "no path supplied", request)
            mode = "read" if kind is ActionKind.READ_FILE else "write"
            path_decision = self._guard.check(request.path, mode=mode)
            if not path_decision.allowed:
                return PolicyDecision(Decision.BLOCK, path_decision.rule, path_decision.reason, request)
            if kind is ActionKind.WRITE_FILE and not request.approved:
                return PolicyDecision(
                    Decision.NEEDS_APPROVAL,
                    "write-needs-approved-change",
                    "writing files requires an approved change",
                    request,
                    path_decision.path,
                )
            return PolicyDecision(Decision.ALLOW, path_decision.rule, path_decision.reason, request, path_decision.path)

        if kind is ActionKind.RUN_TESTS:
            if any(target.startswith("-") for target in request.test_targets):
                return PolicyDecision(
                    Decision.BLOCK, "test-target-flag", "test targets must be paths or node ids, not flags", request
                )
            argv: Sequence[str] = ("python", "-m", "pytest", *request.test_targets)
            return self._from_command(request, classify_command(argv, self._guard))

        if kind is ActionKind.RUN_COMMAND:
            if request.command is None:
                return PolicyDecision(Decision.BLOCK, "missing-command", "no command supplied", request)
            return self._from_command(request, classify_command(request.command, self._guard))

        if kind in _APPROVAL_GATED:
            return PolicyDecision(Decision.NEEDS_APPROVAL, f"{kind.value}-needs-approval", _APPROVAL_GATED[kind], request)

        return PolicyDecision(Decision.BLOCK, "unknown-action", f"unknown action kind '{kind}'", request)

    @staticmethod
    def _from_command(request: ActionRequest, verdict: CommandVerdict) -> PolicyDecision:
        return PolicyDecision(verdict.decision, verdict.rule, verdict.reason, request)

    # --------------------------------------------------------------------- API

    def evaluate(self, request: ActionRequest) -> PolicyDecision:
        decision = self._decide(request)
        if decision.decision is Decision.NEEDS_APPROVAL and request.approved:
            decision = PolicyDecision(
                Decision.ALLOW, decision.rule, f"{decision.reason} (approved)", request, decision.path
            )
        if self._audit is not None:
            self._audit.append(
                "policy.decision",
                actor=request.actor,
                kind=request.kind,
                decision=decision.decision,
                rule=decision.rule,
                reason=decision.reason,
                path=request.path,
                command=request.command,
                test_targets=request.test_targets,
                approved=request.approved,
                description=request.description,
            )
        return decision

    def enforce(self, request: ActionRequest, *, approver: Approver | None = None) -> PolicyDecision:
        """Return the decision if the action may proceed; otherwise raise.

        NEEDS_APPROVAL actions call ``approver``. Without one, ``ApprovalRequired`` is raised.
        """
        decision = self.evaluate(request)
        if decision.decision is Decision.ALLOW:
            return decision
        if decision.decision is Decision.BLOCK:
            raise ActionBlocked(f"Blocked ({decision.rule}): {decision.reason}", decision=decision)
        if approver is None:
            raise ApprovalRequired(f"Approval required ({decision.rule}): {decision.reason}", decision=decision)
        granted = bool(approver(decision))
        if self._audit is not None:
            self._audit.append(
                "policy.approval",
                actor="human",
                kind=request.kind,
                rule=decision.rule,
                granted=granted,
            )
        if not granted:
            raise ApprovalDenied(f"Approval denied ({decision.rule})", decision=decision)
        return PolicyDecision(Decision.ALLOW, decision.rule, f"{decision.reason} (approved)", request, decision.path)
