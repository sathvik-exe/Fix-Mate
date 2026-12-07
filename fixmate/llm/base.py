"""Provider-independent LLM interface.

Everything above this layer (diagnosis, patching) depends only on ``LLMClient``. Adapters
translate to a concrete provider; token usage is normalised so the evaluation can compare
token consumption across arms regardless of provider.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from fixmate.errors import FixMateError

Message = Mapping[str, str]


class LLMError(FixMateError):
    """The LLM call failed, was truncated, or returned unusable output."""


@dataclass(frozen=True)
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(self.input_tokens + other.input_tokens, self.output_tokens + other.output_tokens)

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass(frozen=True)
class LLMResponse:
    text: str
    usage: TokenUsage
    model: str
    finish_reason: str = "stop"


class LLMClient(Protocol):
    model: str

    def complete(
        self,
        messages: Sequence[Message],
        *,
        max_tokens: int,
        temperature: float = 0.0,
        json_schema: Mapping[str, Any] | None = None,
    ) -> LLMResponse: ...


class UsageMeter:
    """Accumulates token usage per pipeline stage (diagnosis, patch, ...)."""

    def __init__(self) -> None:
        self._by_stage: dict[str, TokenUsage] = defaultdict(TokenUsage)
        self.calls = 0

    def add(self, stage: str, usage: TokenUsage) -> None:
        self._by_stage[stage] = self._by_stage[stage] + usage
        self.calls += 1

    @property
    def total(self) -> TokenUsage:
        total = TokenUsage()
        for usage in self._by_stage.values():
            total = total + usage
        return total

    def by_stage(self) -> dict[str, TokenUsage]:
        return dict(self._by_stage)


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


def extract_json(text: str) -> dict[str, Any]:
    """Parse the JSON object in an LLM reply, tolerating fences, <think> blocks and chatter."""
    cleaned = _FENCE.sub("", _THINK.sub("", text)).strip()
    try:
        value = json.loads(cleaned)
    except ValueError:
        start = cleaned.find("{")
        if start == -1:
            raise LLMError("reply contains no JSON object") from None
        depth, in_string, escaped = 0, False, False
        end = -1
        for position in range(start, len(cleaned)):
            ch = cleaned[position]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
            elif ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = position
                    break
        if end == -1:
            raise LLMError("reply contains an unterminated JSON object") from None
        try:
            value = json.loads(cleaned[start : end + 1])
        except ValueError as exc:
            raise LLMError(f"reply JSON is invalid: {exc}") from exc
    if not isinstance(value, dict):
        raise LLMError("reply JSON is not an object")
    return value
