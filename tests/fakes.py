"""Offline test doubles. Nothing here touches the network or spends SIE credits."""

from __future__ import annotations

import hashlib
import re
from typing import Any

import numpy as np

from fixmate.config import SieModels

DIMS = 8


def fake_vector(text: str) -> np.ndarray:
    """Deterministic pseudo-embedding derived from the text's hash."""
    seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    return rng.standard_normal(DIMS).astype(np.float32)


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]+", text.lower()))


class FakeSIE:
    """Implements the ``SIEBackend`` protocol. Records every call in ``calls``."""

    def __init__(
        self,
        *,
        credits_per_call: int = 5,
        served: list[dict[str, Any]] | None = None,
        fail_with: Exception | None = None,
        include_request_metadata: bool = True,
    ) -> None:
        self.credits_per_call = credits_per_call
        self.served = served if served is not None else []
        self.fail_with = fail_with
        self.include_request_metadata = include_request_metadata
        self.calls: list[tuple[str, str, int]] = []
        self.chat_replies: list[str] = ["No"]
        self._request_counter = 0

    # helpers ---------------------------------------------------------------

    def _meta(self) -> dict[str, Any]:
        self._request_counter += 1
        if not self.include_request_metadata:
            return {}
        return {"request": {"id": f"req-{self._request_counter}", "credits_debited": self.credits_per_call}}

    def _maybe_fail(self) -> None:
        if self.fail_with is not None:
            raise self.fail_with

    # SIEBackend ------------------------------------------------------------

    def encode(self, model: str, items: Any, **kwargs: Any) -> Any:
        self._maybe_fail()
        batch = [items] if isinstance(items, dict) else list(items)
        self.calls.append(("encode", model, len(batch)))
        meta = self._meta()
        results = [{"id": None, "model": model, "dense": fake_vector(item["text"]), **meta} for item in batch]
        return results[0] if isinstance(items, dict) else results

    def score(self, model: str, query: Any, items: Any, **kwargs: Any) -> Any:
        self._maybe_fail()
        self.calls.append(("score", model, len(items)))
        query_tokens = _tokens(query["text"])
        scored = []
        for item in items:
            tokens = _tokens(item["text"])
            overlap = len(query_tokens & tokens) / max(len(query_tokens | tokens), 1)
            scored.append({"item_id": item["id"], "score": overlap})
        scored.sort(key=lambda s: -s["score"])
        for rank, entry in enumerate(scored):
            entry["rank"] = rank
        return {"model": model, "scores": scored, **self._meta()}

    def extract(self, model: str, items: Any, **kwargs: Any) -> Any:
        self._maybe_fail()
        self.calls.append(("extract", model, 1))
        text = items["text"] if isinstance(items, dict) else items[0]["text"]
        if (kwargs.get("options") or {}).get("hypothesis_template"):  # zero-shot classification call
            labels = kwargs.get("labels") or []
            return {
                "model": model,
                "classifications": [{"label": label, "score": 0.9 - 0.1 * i} for i, label in enumerate(labels)],
                **self._meta(),
            }
        entities = [
            {"text": m.group(0), "label": "exception_type", "score": 0.9, "start": m.start(), "end": m.end()}
            for m in re.finditer(r"\b[A-Z][A-Za-z]+(?:Error|Exception)\b", text)
        ]
        return {"model": model, "id": None, "entities": entities, **self._meta()}

    def chat_completions(self, model: str, messages: Any, **kwargs: Any) -> Any:
        self._maybe_fail()
        self.calls.append(("chat", model, len(messages)))
        reply = self.chat_replies.pop(0) if self.chat_replies else "No"
        return {
            "id": "chatcmpl-fake",
            "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
            **self._meta(),
        }

    def list_models(self) -> list[dict[str, Any]]:
        self._maybe_fail()
        return list(self.served)


class FakeLLM:
    """Scripted LLM. ``responder`` gets the messages and returns the reply text."""

    def __init__(self, responder, *, model: str = "fake-llm", input_tokens: int = 100, output_tokens: int = 20) -> None:
        self.model = model
        self._responder = responder
        self._usage = (input_tokens, output_tokens)
        self.calls: list[list[dict[str, str]]] = []
        self.schemas: list[Any] = []

    def complete(self, messages, *, max_tokens, temperature=0.0, json_schema=None):
        from fixmate.llm.base import LLMResponse, TokenUsage

        self.calls.append([dict(m) for m in messages])
        self.schemas.append(json_schema)
        reply = self._responder(self.calls[-1], len(self.calls))
        finish = "stop"
        if isinstance(reply, tuple):
            reply, finish = reply
        return LLMResponse(reply, TokenUsage(*self._usage), self.model, finish)


def label_of(prompt: str, symbol: str) -> str:
    """The snippet label (C1, C2 ...) the diagnosis prompt assigned to ``symbol``."""
    match = re.search(rf"\[(C\d+)\] [^\n]*::{re.escape(symbol)} ", prompt)
    if not match:
        raise AssertionError(f"{symbol} is not in the prompt")
    return match.group(1)


def diagnosis_reply(prompt: str, *, symbol: str = "clamp", confidence: float = 0.9) -> str:
    import json

    label = label_of(prompt, symbol)
    return json.dumps(
        {
            "hypotheses": [
                {
                    "chunk": label,
                    "location_hint": symbol,
                    "mechanism": f"{symbol} returns the wrong bound",
                    "evidence": [label],
                    "confidence": confidence,
                }
            ],
            "clarifying_questions": [],
        }
    )


def patch_reply(old: str, new: str, path: str = "pkg/util.py", explanation: str = "fix") -> str:
    import json

    return json.dumps({"explanation": explanation, "edits": [{"path": path, "old": old, "new": new}]})


GOOD_OLD = "    if value > high:\n        return low"
GOOD_NEW = "    if value > high:\n        return high"
# Fixes the failing test but breaks clamp_lower / normalise_lower, which passed before.
REGRESSING_OLD = "    if value < low:\n        return low\n    if value > high:\n        return low"
REGRESSING_NEW = "    if value < low:\n        return high\n    if value > high:\n        return high"
# Valid edit that does not fix anything.
USELESS_OLD = "    return value\n\n\ndef unrelated_formatter"
USELESS_NEW = "    return value + 0\n\n\ndef unrelated_formatter"


def served_models_for(models: SieModels, *, skip: tuple[str, ...] = ()) -> list[dict[str, Any]]:
    """A ``list_models()`` payload that serves every configured role (except those in ``skip``)."""
    entries: list[dict[str, Any]] = []
    for role, name in models.as_roles().items():
        if role in skip:
            continue
        entry: dict[str, Any] = {"name": name, "state": "available", "inputs": ["text"], "aliases": []}
        # Output kinds mirror what a live SIE Serverless list_models() reports.
        if role.startswith("embed"):
            entry["outputs"] = ["dense"]
            entry["dims"] = {"dense": DIMS}
            entry["max_sequence_length"] = 512
        elif role.startswith("rerank"):
            entry["outputs"] = ["score"]
        elif role in ("extract", "classify"):
            entry["outputs"] = ["json"]
        else:
            entry["outputs"] = ["tokens"]
            entry["context_length"] = 8192
            entry["capabilities"] = {"tools": role == "chat_fallback", "grammar": ["json_schema"], "guard": "guard" in role}
        entries.append(entry)
    return entries
