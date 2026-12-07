"""Tamper-evident audit log.

Each record is one JSON line that stores the SHA-256 of the previous record.
Editing, deleting or reordering any line breaks the chain, and ``verify`` reports
the first broken record. This is tamper-EVIDENT, not tamper-proof: someone with
write access to the file can rewrite the whole chain. The OS cannot enforce
"append-only" for us, so the log is also kept outside the sandbox workspace.

One ``AuditLog`` instance per file per process; concurrent writers in several
processes would interleave and break the chain.
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import json
import os
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fixmate.errors import AuditError

GENESIS_HASH = "0" * 64


def _jsonable(value: Any, redact: Callable[[str], str] | None) -> Any:
    """Convert to plain JSON types, redacting every string."""
    if isinstance(value, str):
        return redact(value) if redact else value
    if value is None or isinstance(value, bool | int | float):
        return value
    if isinstance(value, enum.Enum):
        return _jsonable(value.value, redact)
    if isinstance(value, Path):
        return _jsonable(str(value), redact)
    if isinstance(value, bytes):
        return f"<{len(value)} bytes>"
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _jsonable(dataclasses.asdict(value), redact)
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v, redact) for k, v in value.items()}
    if isinstance(value, list | tuple | set | frozenset):
        items = sorted(value, key=repr) if isinstance(value, set | frozenset) else value
        return [_jsonable(v, redact) for v in items]
    return _jsonable(repr(value), redact)


def _digest(record: Mapping[str, Any]) -> str:
    canonical = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class AuditVerification:
    ok: bool
    records: int
    error: str | None = None
    bad_seq: int | None = None


class AuditLog:
    def __init__(
        self,
        path: Path,
        *,
        run_id: str | None = None,
        redactor: Callable[[str], str] | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._path = Path(path)
        self._run_id = run_id
        self._redact = redactor
        self._clock = clock or (lambda: datetime.now(UTC))
        self._lock = threading.Lock()
        self._seq = 0
        self._last_hash = GENESIS_HASH
        self._resume()

    @property
    def path(self) -> Path:
        return self._path

    def _resume(self) -> None:
        """Continue an existing chain, refusing to append to a broken one."""
        if not self._path.exists():
            return
        result = self.verify(self._path)
        if not result.ok:
            raise AuditError(f"Refusing to append: audit log {self._path.name} is invalid ({result.error})")
        if result.records:
            last_line = ""
            with self._path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        last_line = line
            last = json.loads(last_line)
            self._seq = int(last["seq"])
            self._last_hash = str(last["hash"])

    def append(self, event: str, *, actor: str = "system", **data: Any) -> dict[str, Any]:
        with self._lock:
            record: dict[str, Any] = {
                "seq": self._seq + 1,
                "ts": self._clock().isoformat(timespec="milliseconds"),
                "run_id": self._run_id,
                "actor": actor,
                "event": event,
                "data": _jsonable(data, self._redact),
                "prev_hash": self._last_hash,
            }
            record["hash"] = _digest(record)
            line = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(line + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            self._seq = record["seq"]
            self._last_hash = record["hash"]
            return record

    @staticmethod
    def verify(path: Path) -> AuditVerification:
        """Recompute the whole chain. Returns the first problem found, if any."""
        path = Path(path)
        try:
            handle = path.open("r", encoding="utf-8")
        except OSError as exc:
            return AuditVerification(False, 0, f"cannot open file: {type(exc).__name__}")
        expected_prev = GENESIS_HASH
        count = 0
        with handle:
            for line_no, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    claimed = record.pop("hash")
                    seq = record["seq"]
                except (ValueError, KeyError, TypeError, AttributeError):
                    return AuditVerification(False, count, f"line {line_no} is not a valid record", count + 1)
                count += 1
                if seq != count:
                    return AuditVerification(False, count - 1, f"sequence break at record {count}", count)
                if record.get("prev_hash") != expected_prev:
                    return AuditVerification(False, count - 1, f"chain break at record {count}", count)
                if _digest(record) != claimed:
                    return AuditVerification(False, count - 1, f"hash mismatch at record {count}", count)
                expected_prev = claimed
        return AuditVerification(True, count)
