"""Credit ledger and budget enforcement for SIE Serverless.

One credit is worth $0.00001 (SIE docs), so 100,000 credits are $1. Every paid
call is appended to a JSONL ledger, and the configured budget is a TOTAL over
the project's lifetime (the ledger is reloaded on start), which protects the
hackathon's free credits across many runs.

Limits of this design, stated plainly:
  * The check happens BEFORE a call and the cost is only known AFTER it, so the
    budget can be overshot by at most one request.
  * The ledger is per machine. Another machine using the same key is not seen.
"""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from pathlib import Path

from fixmate.errors import BudgetExceededError

CREDIT_USD = 0.00001


class CreditLedger:
    """Append-only JSONL record of credits debited by SIE."""

    def __init__(self, path: Path) -> None:
        self._path = Path(path)
        self._lock = threading.Lock()
        self._total = 0
        self.malformed_lines = 0
        self._load()

    @property
    def path(self) -> Path:
        return self._path

    @property
    def total(self) -> int:
        with self._lock:
            return self._total

    def _load(self) -> None:
        try:
            handle = self._path.open("r", encoding="utf-8")
        except FileNotFoundError:
            return
        with handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    credits = int(json.loads(line)["credits"])
                except (ValueError, KeyError, TypeError):
                    self.malformed_lines += 1
                    continue
                self._total += max(credits, 0)

    def record(
        self,
        *,
        op: str,
        model: str,
        credits: int,
        request_id: str | None = None,
        items: int | None = None,
    ) -> None:
        credits = max(int(credits), 0)
        entry = {
            "ts": datetime.now(UTC).isoformat(timespec="seconds"),
            "op": op,
            "model": model,
            "credits": credits,
            "request_id": request_id,
            "items": items,
        }
        line = json.dumps(entry, separators=(",", ":"))
        with self._lock:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(line + "\n")
            self._total += credits


class CreditBudget:
    """Refuses paid calls once the ledger total reaches the limit."""

    def __init__(self, limit: int, ledger: CreditLedger) -> None:
        if limit < 1:
            raise ValueError("credit budget limit must be >= 1")
        self._limit = limit
        self._ledger = ledger

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def spent(self) -> int:
        return self._ledger.total

    @property
    def remaining(self) -> int:
        return max(self._limit - self.spent, 0)

    @property
    def spent_usd(self) -> float:
        return self.spent * CREDIT_USD

    def check(self) -> None:
        """Raise before a paid call if the budget is already used up."""
        if self.spent >= self._limit:
            raise BudgetExceededError(
                f"SIE credit budget exhausted: spent {self.spent} of {self._limit} credits "
                f"(about ${self.spent_usd:.4f}). Raise SIE_MAX_CREDITS to continue."
            )

    def record(
        self,
        *,
        op: str,
        model: str,
        credits: int,
        request_id: str | None = None,
        items: int | None = None,
    ) -> None:
        self._ledger.record(op=op, model=model, credits=credits, request_id=request_id, items=items)
