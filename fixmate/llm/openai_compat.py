"""OpenAI-compatible chat completions over httpx (OpenAI, OpenRouter, Azure-style, vLLM ...).

No provider SDK is used, so the dependency set stays small. Transient failures (HTTP 429
and 5xx, network errors) are retried a bounded number of times with the provider's
``Retry-After`` when given; everything else fails fast with a redacted message.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any
from urllib.parse import urlsplit

import httpx

from fixmate.config import Redactor
from fixmate.llm.base import LLMError, LLMResponse, Message, TokenUsage

DEFAULT_BASE_URL = "https://api.openai.com/v1"
RETRYABLE = {408, 409, 429, 500, 502, 503, 504}
MAX_BACKOFF_S = 30.0


class OpenAICompatLLM:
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
        host = urlsplit(self._base_url).hostname or ""
        # OpenAI's newer models reject max_tokens; most compatible servers only know max_tokens.
        self._token_param = "max_completion_tokens" if host.endswith("openai.com") else "max_tokens"

    def complete(
        self,
        messages: Sequence[Message],
        *,
        max_tokens: int,
        temperature: float = 0.0,
        json_schema: Mapping[str, Any] | None = None,
    ) -> LLMResponse:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [dict(m) for m in messages],
            self._token_param: max_tokens,
            "temperature": temperature,
        }
        if json_schema is not None:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "fixmate_output", "strict": True, "schema": dict(json_schema)},
            }
        headers = {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}
        last_error = "no attempt made"
        for attempt in range(1, self._max_attempts + 1):
            try:
                response = self._client.post(f"{self._base_url}/chat/completions", json=body, headers=headers)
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
            choice = data["choices"][0]
            content = choice["message"].get("content") or ""
            usage = data.get("usage") or {}
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError("LLM response had an unexpected shape") from exc
        return LLMResponse(
            text=content,
            usage=TokenUsage(int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))),
            model=str(data.get("model", self.model)),
            finish_reason=str(choice.get("finish_reason") or "stop"),
        )
