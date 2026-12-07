"""Anthropic Messages API over httpx (no SDK).

Request/response shape checked against the official reference
(https://platform.claude.com/docs/en/api/messages): ``POST /v1/messages`` with ``x-api-key`` and
``anthropic-version`` headers, a separate ``system`` field, required ``max_tokens``, structured
output through ``output_config.format`` (``{"type": "json_schema", "schema": ...}``), text in
``content`` blocks, and ``stop_reason`` values including ``max_tokens`` and
``model_context_window_exceeded`` (both mean a truncated reply). Billed input tokens are
``input_tokens + cache_creation_input_tokens + cache_read_input_tokens``. The schema is ALSO stated
in the system prompt, and every reply is validated in code regardless.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import httpx

from fixmate.config import Redactor
from fixmate.llm.base import LLMError, LLMResponse, Message, TokenUsage

DEFAULT_BASE_URL = "https://api.anthropic.com"
API_VERSION = "2026-10-21"  # the version shown in the current official API reference
TRUNCATED = {"max_tokens", "model_context_window_exceeded"}
RETRYABLE = {408, 409, 429, 500, 502, 503, 504, 529}
MAX_BACKOFF_S = 30.0


class AnthropicLLM:
    inference = "external"  # a third-party provider, billed by that provider, not SIE

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str | None = None,
        max_attempts: int = 3,
        timeout_s: float = 120.0,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        redactor: Redactor | None = None,
    ) -> None:
        self.model = model
        self._api_key = api_key
        self._base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self._max_attempts = max_attempts
        self._client = client or httpx.Client(timeout=timeout_s)
        self._sleep = sleep
        self._redact = redactor or Redactor([api_key])

    def complete(
        self,
        messages: Sequence[Message],
        *,
        max_tokens: int,
        temperature: float = 0.0,
        json_schema: Mapping[str, Any] | None = None,
    ) -> LLMResponse:
        system_parts = [m["content"] for m in messages if m["role"] == "system"]
        if json_schema is not None:
            system_parts.append(
                "Reply with a single JSON object and nothing else. It must match this JSON Schema:\n"
                + json.dumps(json_schema)
            )
        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"],
        }
        if system_parts:
            body["system"] = "\n\n".join(system_parts)
        if json_schema is not None:
            body["output_config"] = {"format": {"type": "json_schema", "schema": dict(json_schema)}}
        headers = {"x-api-key": self._api_key, "anthropic-version": API_VERSION, "content-type": "application/json"}
        last_error = "no attempt made"
        for attempt in range(1, self._max_attempts + 1):
            try:
                response = self._client.post(f"{self._base_url}/v1/messages", json=body, headers=headers)
            except httpx.HTTPError as exc:
                last_error = f"network error: {type(exc).__name__}"
            else:
                if response.status_code == 200:
                    return self._parse(response)
                last_error = f"HTTP {response.status_code}: {self._redact(response.text[:300])}"
                if response.status_code not in RETRYABLE:
                    raise LLMError(f"LLM request failed ({last_error})")
                retry_after = response.headers.get("retry-after", "")
                delay = float(retry_after) if retry_after.replace(".", "", 1).isdigit() else 2.0**attempt
                if attempt < self._max_attempts:
                    self._sleep(min(delay, MAX_BACKOFF_S))
                continue
            if attempt < self._max_attempts:
                self._sleep(min(2.0**attempt, MAX_BACKOFF_S))
        raise LLMError(f"LLM request failed after {self._max_attempts} attempts ({last_error})")

    def _parse(self, response: httpx.Response) -> LLMResponse:
        try:
            data = response.json()
            text = "".join(block.get("text", "") for block in data["content"] if block.get("type") == "text")
            usage = data.get("usage") or {}
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise LLMError("LLM response had an unexpected shape") from exc
        stop = str(data.get("stop_reason") or "end_turn")
        input_tokens = sum(
            int(usage.get(k) or 0) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
        )
        finish = "length" if stop in TRUNCATED else ("refusal" if stop == "refusal" else "stop")
        return LLMResponse(
            text=text,
            usage=TokenUsage(input_tokens, int(usage.get("output_tokens") or 0)),
            model=str(data.get("model", self.model)),
            finish_reason=finish,
        )
