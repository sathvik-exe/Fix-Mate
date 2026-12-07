"""FixMate's single entry point to SIE.

``SIEService`` wraps the installed ``sie_sdk.SIEClient`` (0.11.6) and adds what
the agent needs on top of it:

  * disk caching (identical input never costs credits twice),
  * a persistent credit budget checked before every paid call,
  * credit accounting from ``result["request"]["credits_debited"]``,
  * batching, with per-item caching for ``encode``,
  * SDK errors converted into ``SIEServiceError`` with secrets redacted.

Only the methods verified in the installed SDK are used: ``encode``, ``score``,
``extract``, ``chat_completions`` and ``list_models``. The SDK already retries
cold-start 503s and 429s, so no extra retry loop is added here.

``SIEBackend`` is a structural protocol. ``SIEClient`` satisfies it, and tests
substitute ``FakeSIE`` so the offline suite never spends credits.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from sie_sdk import SIEClient, SIEError

from fixmate.config import Redactor, Settings
from fixmate.errors import ConfigError, SIEServiceError
from fixmate.sie.budget import CreditBudget, CreditLedger
from fixmate.sie.cache import ResponseCache

# Response keys that describe one particular request, not the content. They are
# stripped before caching so a cached result is identical to a fresh one.
_REQUEST_METADATA_KEYS = frozenset({"request", "timing", "id", "model"})


class SIEBackend(Protocol):
    """The subset of ``SIEClient`` that FixMate uses."""

    def encode(self, model: str, items: Any, **kwargs: Any) -> Any: ...

    def score(self, model: str, query: Any, items: Any, **kwargs: Any) -> Any: ...

    def extract(self, model: str, items: Any, **kwargs: Any) -> Any: ...

    def chat_completions(self, model: str, messages: Any, **kwargs: Any) -> Any: ...

    def list_models(self) -> list[Any]: ...


@dataclass(frozen=True)
class UsageSnapshot:
    """Counters for one service instance. Subtract two snapshots for per-case usage."""

    calls: int = 0
    cache_hits: int = 0
    credits: int = 0
    unmetered_calls: int = 0

    def __sub__(self, other: UsageSnapshot) -> UsageSnapshot:
        return UsageSnapshot(
            calls=self.calls - other.calls,
            cache_hits=self.cache_hits - other.cache_hits,
            credits=self.credits - other.credits,
            unmetered_calls=self.unmetered_calls - other.unmetered_calls,
        )


def _request_metadata(result: Any) -> Mapping[str, Any] | None:
    first = result[0] if isinstance(result, list) and result else result
    if isinstance(first, Mapping):
        meta = first.get("request")
        if isinstance(meta, Mapping):
            return meta
    return None


def _strip_metadata(result: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in result.items() if k not in _REQUEST_METADATA_KEYS}


class SIEService:
    def __init__(
        self,
        backend: SIEBackend,
        *,
        cache: ResponseCache,
        budget: CreditBudget,
        redactor: Redactor | None = None,
        batch_size: int = 64,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self._backend = backend
        self._cache = cache
        self._budget = budget
        self._redact = redactor or Redactor()
        self._batch_size = batch_size
        self._lock = threading.Lock()
        self._calls = 0
        self._cache_hits = 0
        self._credits = 0
        self._unmetered = 0

    @property
    def budget(self) -> CreditBudget:
        return self._budget

    def usage(self) -> UsageSnapshot:
        with self._lock:
            return UsageSnapshot(self._calls, self._cache_hits, self._credits, self._unmetered)

    # ------------------------------------------------------------------ core

    def _invoke(self, op: str, model: str, items: int, fn: Callable[[], Any]) -> Any:
        """Run one paid call: budget check, SDK error mapping, credit accounting."""
        self._budget.check()
        try:
            result = fn()
        except (SIEError, OSError, ValueError) as exc:
            message = self._redact(f"SIE {op} failed for model '{model}' ({type(exc).__name__}): {exc}")
            raise SIEServiceError(message, kind=type(exc).__name__) from exc
        meta = _request_metadata(result)
        with self._lock:
            self._calls += 1
            if meta is None:
                # No gateway metadata (for example a self-hosted server): cost unknown.
                self._unmetered += 1
                credits, request_id = 0, None
            else:
                # Per the SDK, an absent credits_debited on a present request block means nothing was charged.
                credits, request_id = int(meta.get("credits_debited", 0) or 0), meta.get("id")
                self._credits += credits
        self._budget.record(op=op, model=model, credits=credits, request_id=request_id, items=items)
        return result

    def _hit(self) -> None:
        with self._lock:
            self._cache_hits += 1

    # ---------------------------------------------------------------- encode

    def encode(
        self,
        model: str,
        texts: Sequence[str],
        *,
        is_query: bool | None = None,
        instruction: str | None = None,
        output_types: Sequence[str] = ("dense",),
    ) -> list[dict[str, Any]]:
        """Embed texts. Each text is cached on its own, so rebuilt indexes are free.

        Returns one dict per input text (same order) holding the requested outputs,
        for example ``{"dense": np.ndarray}``.
        """
        if not texts:
            return []
        out_types = list(output_types)
        keys = [
            self._cache.key(
                "encode",
                model,
                {"text": text, "is_query": is_query, "instruction": instruction, "output_types": out_types},
            )
            for text in texts
        ]
        results: list[dict[str, Any] | None] = [None] * len(texts)
        pending: dict[str, list[int]] = {}
        for index, key in enumerate(keys):
            hit, value = self._cache.get(key)
            if hit:
                results[index] = value
                self._hit()
            else:
                pending.setdefault(key, []).append(index)  # identical texts share one request item

        kwargs: dict[str, Any] = {"output_types": out_types}
        if is_query is not None:
            kwargs["is_query"] = is_query
        if instruction is not None:
            kwargs["instruction"] = instruction

        unique = list(pending.items())
        for start in range(0, len(unique), self._batch_size):
            chunk = unique[start : start + self._batch_size]
            payload = [{"text": texts[indices[0]]} for _, indices in chunk]
            raw = self._invoke(
                "encode", model, len(payload), lambda payload=payload: self._backend.encode(model, payload, **kwargs)
            )
            batch = [raw] if isinstance(raw, Mapping) else list(raw)
            if len(batch) != len(chunk):
                raise SIEServiceError(
                    f"SIE encode returned {len(batch)} results for {len(chunk)} items (model '{model}')",
                    kind="IncompleteBatch",
                )
            for (key, indices), item_result in zip(chunk, batch, strict=True):
                cleaned = _strip_metadata(item_result)
                self._cache.put(key, cleaned)
                for index in indices:
                    results[index] = cleaned
        return [r for r in results if r is not None]

    def encode_dense(
        self,
        model: str,
        texts: Sequence[str],
        *,
        is_query: bool | None = None,
        instruction: str | None = None,
    ) -> np.ndarray:
        """Convenience wrapper returning a float32 matrix of shape (len(texts), dims)."""
        rows = self.encode(model, texts, is_query=is_query, instruction=instruction, output_types=("dense",))
        if any("dense" not in row for row in rows):
            raise SIEServiceError(f"Model '{model}' returned no dense vector", kind="MissingOutput")
        if not rows:
            return np.zeros((0, 0), dtype=np.float32)
        return np.vstack([np.asarray(row["dense"], dtype=np.float32) for row in rows])

    # ----------------------------------------------------------------- score

    def score(
        self,
        model: str,
        query: str,
        items: Sequence[tuple[str, str]],
        *,
        instruction: str | None = None,
    ) -> list[dict[str, Any]]:
        """Rerank ``(item_id, text)`` pairs against a query.

        Returns entries ``{"item_id", "score", "rank"}`` sorted best first, which is
        the shape of ``ScoreResult["scores"]`` in the SDK.
        """
        if not items:
            return []
        key = self._cache.key(
            "score",
            model,
            {"query": query, "items": [[i, t] for i, t in items], "instruction": instruction},
        )
        hit, value = self._cache.get(key)
        if hit:
            self._hit()
            return list(value["scores"])
        kwargs: dict[str, Any] = {}
        if instruction is not None:
            kwargs["instruction"] = instruction
        payload = [{"id": item_id, "text": text} for item_id, text in items]
        raw = self._invoke(
            "score", model, len(payload), lambda: self._backend.score(model, {"text": query}, payload, **kwargs)
        )
        scores = list(raw.get("scores", []))
        if len(scores) != len(payload):
            raise SIEServiceError(
                f"SIE score returned {len(scores)} scores for {len(payload)} items (model '{model}')",
                kind="IncompleteBatch",
            )
        self._cache.put(key, {"scores": scores})
        return scores

    # --------------------------------------------------------------- extract

    def extract(
        self,
        model: str,
        text: str,
        *,
        labels: Sequence[str] | None = None,
        output_schema: Mapping[str, Any] | None = None,
        options: Mapping[str, Any] | None = None,
        instruction: str | None = None,
    ) -> dict[str, Any]:
        """Entity / classification extraction for one text. Result keys follow ``ExtractResult``."""
        payload = {
            "text": text,
            "labels": list(labels) if labels is not None else None,
            "output_schema": dict(output_schema) if output_schema is not None else None,
            "options": dict(options) if options is not None else None,
            "instruction": instruction,
        }
        key = self._cache.key("extract", model, payload)
        hit, value = self._cache.get(key)
        if hit:
            self._hit()
            return dict(value)
        kwargs: dict[str, Any] = {}
        if labels is not None:
            kwargs["labels"] = list(labels)
        if output_schema is not None:
            kwargs["output_schema"] = dict(output_schema)
        if options is not None:
            kwargs["options"] = dict(options)
        if instruction is not None:
            kwargs["instruction"] = instruction
        raw = self._invoke("extract", model, 1, lambda: self._backend.extract(model, {"text": text}, **kwargs))
        result = raw[0] if isinstance(raw, list) else raw
        cleaned = _strip_metadata(result)
        self._cache.put(key, cleaned)
        return cleaned

    # ------------------------------------------------------------------ chat

    def chat(
        self,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        *,
        cache: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """OpenAI-compatible chat completion. Cached only on request (use with temperature=0)."""
        key = None
        if cache:
            key = self._cache.key("chat", model, {"messages": [dict(m) for m in messages], "kwargs": kwargs})
            hit, value = self._cache.get(key)
            if hit:
                self._hit()
                return dict(value)
        raw = self._invoke(
            "chat", model, 1, lambda: self._backend.chat_completions(model, [dict(m) for m in messages], **kwargs)
        )
        cleaned = _strip_metadata(raw)
        # Only complete answers are cached: a reply cut off by the token limit must be retried, not replayed.
        finish = ((cleaned.get("choices") or [{}])[0] or {}).get("finish_reason")
        if key is not None and finish == "stop":
            self._cache.put(key, cleaned)
        return cleaned

    # ------------------------------------------------------------- list_models

    def list_models(self) -> list[dict[str, Any]]:
        """Models the endpoint serves. A metadata read, never cached, not budget-gated."""
        try:
            return [dict(m) for m in self._backend.list_models()]
        except (SIEError, OSError, ValueError) as exc:
            message = self._redact(f"SIE list_models failed ({type(exc).__name__}): {exc}")
            raise SIEServiceError(message, kind=type(exc).__name__) from exc


def build_sie_backend(settings: Settings) -> SIEClient:
    """Create the real SDK client. The key is read from settings and never logged."""
    key = settings.sie.api_key
    if key is None:
        raise ConfigError("SIE_API_KEY is not set. Add it to .env (see .env.example) or the environment.")
    return SIEClient(settings.sie.base_url, api_key=key.reveal(), read_timeout_s=settings.sie.read_timeout_s)


def build_sie_service(settings: Settings, *, backend: SIEBackend | None = None) -> SIEService:
    """Assemble backend + cache + ledger-backed budget from settings."""
    return SIEService(
        backend if backend is not None else build_sie_backend(settings),
        cache=ResponseCache(settings.cache_dir, enabled=settings.sie.cache_enabled),
        budget=CreditBudget(settings.sie.max_credits, CreditLedger(settings.ledger_path)),
        redactor=settings.redactor(),
        batch_size=settings.sie.batch_size,
    )
