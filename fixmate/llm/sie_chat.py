"""Chat through SIE (``chat_completions``), used as the development fallback LLM.

When no frontier LLM is configured, FixMate reasons with ``Qwen3.8-27B-FP8`` served by SIE
(tool calling advertised; 8,192-token window, so prompts are kept small). Structured output
uses SIE's ``response_format`` json_schema, which the docs say constrains decoding, but only
guarantees valid JSON when ``finish_reason`` is ``stop``; we check that.

Replies at temperature 0 are cached by the SIE service, so re-running an experiment is free.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from fixmate.llm.base import LLMError, LLMResponse, Message, TokenUsage
from fixmate.errors import SIEServiceError
from fixmate.sie.client import SIEService


class SieChatLLM:
    """``use_cache=False`` forces a fresh generation, which repeated benchmark runs need."""

    inference = "sie"  # inference runs on SIE (Superlinked), not an external frontier provider

    def __init__(self, service: SIEService, model: str, *, use_cache: bool = True) -> None:
        self._service = service
        self.model = model
        self._use_cache = use_cache

    def complete(
        self,
        messages: Sequence[Message],
        *,
        max_tokens: int,
        temperature: float = 0.0,
        json_schema: Mapping[str, Any] | None = None,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {"max_completion_tokens": max_tokens, "temperature": temperature}
        if json_schema is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "fixmate_output", "strict": True, "schema": dict(json_schema)},
            }
        try:
            result = self._service.chat(self.model, messages, cache=self._use_cache and temperature == 0, **kwargs)
        except SIEServiceError as exc:
            raise LLMError(str(exc)) from exc
        try:
            choice = result["choices"][0]
            content = choice["message"].get("content") or ""
        except (KeyError, IndexError, TypeError, AttributeError) as exc:
            raise LLMError("SIE chat response had an unexpected shape") from exc
        usage = result.get("usage") or {}
        return LLMResponse(
            text=content,
            usage=TokenUsage(int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))),
            model=str(result.get("model", self.model)),
            finish_reason=str(choice.get("finish_reason") or "stop"),
        )
