"""On-disk cache for SIE responses.

Why: every paid SIE call should happen at most once for identical input. A
rebuilt index, a re-run evaluation or a repeated demo then costs zero credits.

Format: one msgpack file per key, written atomically (temp file + ``os.replace``).
msgpack_numpy keeps numpy arrays (embeddings) compact and typed. Pickle is
deliberately not used, so a poisoned cache file cannot execute code.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any

import msgpack
import msgpack_numpy

CACHE_SCHEMA_VERSION = 1


def _reject_non_json(obj: Any) -> Any:
    raise TypeError(f"cache key payload contains a non-JSON value of type {type(obj).__name__}")


class ResponseCache:
    """Content-addressed cache. ``get`` returns ``(hit, value)`` so ``None`` values are cacheable."""

    def __init__(self, directory: Path, *, enabled: bool = True) -> None:
        self._dir = Path(directory)
        self._enabled = enabled
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        self.writes = 0

    @property
    def enabled(self) -> bool:
        return self._enabled

    @staticmethod
    def key(op: str, model: str, payload: Any) -> str:
        """Stable SHA-256 over (schema version, operation, model, payload)."""
        canonical = json.dumps(
            {"v": CACHE_SCHEMA_VERSION, "op": op, "model": model, "payload": payload},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            default=_reject_non_json,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _path(self, key: str) -> Path:
        return self._dir / key[:2] / f"{key}.bin"

    def get(self, key: str) -> tuple[bool, Any]:
        if not self._enabled:
            return False, None
        path = self._path(key)
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            self._count(miss=True)
            return False, None
        except OSError:
            self._count(miss=True)
            return False, None
        try:
            value = msgpack.unpackb(raw, object_hook=msgpack_numpy.decode, raw=False)
        except (ValueError, TypeError, msgpack.exceptions.ExtraData, msgpack.exceptions.UnpackException):
            # Corrupt entry: treat as a miss and drop it so it is rewritten.
            try:
                path.unlink()
            except OSError:
                pass
            self._count(miss=True)
            return False, None
        self._count(miss=False)
        return True, value

    def put(self, key: str, value: Any) -> None:
        if not self._enabled:
            return
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = msgpack.packb(value, default=msgpack_numpy.encode, use_bin_type=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            tmp.write_bytes(raw)
            os.replace(tmp, path)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
        with self._lock:
            self.writes += 1

    def _count(self, *, miss: bool) -> None:
        with self._lock:
            if miss:
                self.misses += 1
            else:
                self.hits += 1
