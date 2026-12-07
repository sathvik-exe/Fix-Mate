"""Exception hierarchy shared by all FixMate modules.

Every error FixMate raises on purpose derives from ``FixMateError`` so callers
(CLI, API, orchestrator) can catch one base type and still tell causes apart.
Messages must never contain secrets; modules redact before raising.
"""

from __future__ import annotations

from typing import Any


class FixMateError(Exception):
    """Base class for all intentional FixMate errors."""


class ConfigError(FixMateError):
    """Configuration is missing, malformed or unsafe."""


class BudgetExceededError(FixMateError):
    """The SIE credit budget is used up; no further paid calls are made."""


class SIEServiceError(FixMateError):
    """An SIE call failed. ``kind`` is the underlying SDK exception class name."""

    def __init__(self, message: str, *, kind: str = "SIEError") -> None:
        super().__init__(message)
        self.kind = kind


class AuditError(FixMateError):
    """The audit log is unreadable or its hash chain is broken."""


class PathViolation(FixMateError):
    """A path was rejected by the path guard."""

    def __init__(self, reason: str, *, rule: str = "path") -> None:
        super().__init__(reason)
        self.reason = reason
        self.rule = rule


class _PolicyError(FixMateError):
    """Base for errors raised when the policy engine stops an action."""

    def __init__(self, message: str, *, decision: Any = None) -> None:
        super().__init__(message)
        self.decision = decision


class ActionBlocked(_PolicyError):
    """The policy engine blocked the action outright."""


class ApprovalRequired(_PolicyError):
    """The action needs human approval and none was available."""


class ApprovalDenied(_PolicyError):
    """A human (or approver callback) refused the action."""
