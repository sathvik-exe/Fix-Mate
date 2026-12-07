from __future__ import annotations

import json

import httpx
import pytest

from fixmate.config import load_settings
from fixmate.errors import ConfigError
from fixmate.llm.anthropic import AnthropicLLM
from fixmate.llm.base import LLMError, TokenUsage, UsageMeter, extract_json
from fixmate.llm.factory import build_llm, describe_llm
from fixmate.llm.openai_compat import OpenAICompatLLM
from fixmate.llm.sie_chat import SieChatLLM
from tests.fakes import FakeSIE

KEY = "sk-test-SECRETKEY123456"
MESSAGES = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}]
SCHEMA = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"], "additionalProperties": False}


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def _openai_reply(text='{"a":"x"}', finish="stop"):
    return httpx.Response(
        200,
        json={
            "model": "gpt-test",
            "choices": [{"message": {"content": text}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 3},
        },
    )


# ------------------------------------------------------------------ extract_json


@pytest.mark.parametrize(
    "text",
    [
        '{"a": 1}',
        '```json\n{"a": 1}\n```',
        'Sure! Here you go:\n{"a": 1}\nHope that helps.',
        '<think>reasoning {with braces}</think>{"a": 1}',
    ],
)
def test_extract_json_tolerates_wrapping(text):
    assert extract_json(text) == {"a": 1}


def test_extract_json_handles_braces_inside_strings():
    assert extract_json('noise {"code": "if x: {y}", "n": 2} tail') == {"code": "if x: {y}", "n": 2}


@pytest.mark.parametrize("text", ["no json here", '{"unterminated": 1', "[1, 2]", ""])
def test_extract_json_rejects_garbage(text):
    with pytest.raises(LLMError):
        extract_json(text)


# ------------------------------------------------------------------- openai compat


def test_openai_request_shape_usage_and_auth():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return _openai_reply()

    llm = OpenAICompatLLM(model="gpt-test", api_key=KEY, client=_client(handler))
    response = llm.complete(MESSAGES, max_tokens=50, temperature=0.0, json_schema=SCHEMA)
    assert seen["url"] == "https://api.openai.com/v1/chat/completions"
    assert seen["auth"] == f"Bearer {KEY}"
    assert seen["body"]["max_completion_tokens"] == 50 and "max_tokens" not in seen["body"]
    assert seen["body"]["response_format"]["json_schema"]["schema"] == SCHEMA
    assert response.text == '{"a":"x"}' and response.usage == TokenUsage(12, 3) and response.finish_reason == "stop"


def test_compatible_servers_get_max_tokens():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        seen["url"] = str(request.url)
        return _openai_reply()

    OpenAICompatLLM(model="m", api_key=KEY, base_url="http://localhost:8000/v1/", client=_client(handler)).complete(
        MESSAGES, max_tokens=10
    )
    assert seen["body"]["max_tokens"] == 10 and "max_completion_tokens" not in seen["body"]
    assert seen["url"] == "http://localhost:8000/v1/chat/completions"
    assert "response_format" not in seen["body"]


def test_transient_errors_are_retried_then_succeed():
    attempts = []
    sleeps = []

    def handler(request):
        attempts.append(1)
        if len(attempts) == 1:
            return httpx.Response(429, headers={"retry-after": "3"}, text="slow down")
        if len(attempts) == 2:
            return httpx.Response(503, text="busy")
        return _openai_reply()

    llm = OpenAICompatLLM(model="m", api_key=KEY, client=_client(handler), sleep=sleeps.append, max_attempts=3)
    assert llm.complete(MESSAGES, max_tokens=5).text
    assert len(attempts) == 3 and sleeps[0] == 3.0


def test_non_retryable_errors_fail_fast_and_never_leak_the_key():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(401, text=f"bad key {KEY}")

    llm = OpenAICompatLLM(model="m", api_key=KEY, client=_client(handler), sleep=lambda s: None)
    with pytest.raises(LLMError) as exc:
        llm.complete(MESSAGES, max_tokens=5)
    assert len(calls) == 1 and KEY not in str(exc.value) and "401" in str(exc.value)


def test_exhausted_retries_and_network_errors_raise():
    def handler(request):
        raise httpx.ConnectError("boom")

    llm = OpenAICompatLLM(model="m", api_key=KEY, client=_client(handler), sleep=lambda s: None, max_attempts=2)
    with pytest.raises(LLMError, match="after 2 attempts"):
        llm.complete(MESSAGES, max_tokens=5)


def test_malformed_provider_reply_is_an_llm_error():
    llm = OpenAICompatLLM(model="m", api_key=KEY, client=_client(lambda r: httpx.Response(200, json={"oops": 1})))
    with pytest.raises(LLMError, match="unexpected shape"):
        llm.complete(MESSAGES, max_tokens=5)


def test_truncation_is_surfaced_through_finish_reason():
    llm = OpenAICompatLLM(model="m", api_key=KEY, client=_client(lambda r: _openai_reply("{", "length")))
    assert llm.complete(MESSAGES, max_tokens=5).finish_reason == "length"


# ---------------------------------------------------------------------- anthropic


def test_anthropic_request_shape_and_usage():
    seen = {}

    def handler(request):
        seen["headers"] = request.headers
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "model": "claude-test",
                "content": [{"type": "text", "text": '{"a": "y"}'}],
                "usage": {"input_tokens": 20, "output_tokens": 4},
                "stop_reason": "end_turn",
            },
        )

    llm = AnthropicLLM(model="claude-test", api_key=KEY, client=_client(handler))
    response = llm.complete(MESSAGES, max_tokens=64, json_schema=SCHEMA)
    assert seen["headers"]["x-api-key"] == KEY and seen["headers"]["anthropic-version"] == "2026-10-21"
    assert seen["body"]["messages"] == [{"role": "user", "content": "hi"}] and seen["body"]["max_tokens"] == 64
    assert "be brief" in seen["body"]["system"] and "JSON Schema" in seen["body"]["system"]
    assert seen["body"]["output_config"] == {"format": {"type": "json_schema", "schema": SCHEMA}}
    assert response.usage == TokenUsage(20, 4) and response.text == '{"a": "y"}'


def test_anthropic_counts_cached_input_tokens_as_input():
    body = {"content": [{"type": "text", "text": "x"}], "stop_reason": "end_turn",
            "usage": {"input_tokens": 10, "cache_creation_input_tokens": 5, "cache_read_input_tokens": 100, "output_tokens": 3}}
    llm = AnthropicLLM(model="m", api_key=KEY, client=_client(lambda r: httpx.Response(200, json=body)))
    assert llm.complete(MESSAGES, max_tokens=5).usage == TokenUsage(115, 3)


@pytest.mark.parametrize(("stop", "finish"), [("max_tokens", "length"), ("model_context_window_exceeded", "length"),
                                              ("refusal", "refusal"), ("end_turn", "stop"), ("stop_sequence", "stop")])
def test_anthropic_stop_reasons_map_to_finish_reasons(stop, finish):
    body = {"content": [{"type": "text", "text": "x"}], "usage": {}, "stop_reason": stop}
    llm = AnthropicLLM(model="m", api_key=KEY, client=_client(lambda r: httpx.Response(200, json=body)))
    assert llm.complete(MESSAGES, max_tokens=1).finish_reason == finish


def test_anthropic_retries_overloaded_responses():
    attempts = []

    def handler(request):
        attempts.append(1)
        if len(attempts) == 1:
            return httpx.Response(529, text="overloaded")
        return httpx.Response(200, json={"content": [{"type": "text", "text": "ok"}], "usage": {}})

    llm = AnthropicLLM(model="m", api_key=KEY, client=_client(handler), sleep=lambda s: None)
    assert llm.complete(MESSAGES, max_tokens=5).text == "ok" and len(attempts) == 2


# ------------------------------------------------------------------------- SIE chat


def test_sie_chat_adapter_maps_response_and_uses_json_schema(service_factory):
    backend = FakeSIE()
    backend.chat_replies = ['{"a": "z"}']
    seen = {}
    original = backend.chat_completions

    def spy(model, messages, **kwargs):
        seen.update(kwargs)
        return original(model, messages, **kwargs)

    backend.chat_completions = spy  # type: ignore[method-assign]
    llm = SieChatLLM(service_factory(backend), "fake/chat")
    response = llm.complete(MESSAGES, max_tokens=99, temperature=0.0, json_schema=SCHEMA)
    assert response.text == '{"a": "z"}' and response.usage == TokenUsage(10, 1) and response.finish_reason == "stop"
    assert seen["max_completion_tokens"] == 99
    assert seen["response_format"]["type"] == "json_schema" and seen["response_format"]["json_schema"]["strict"] is True


def test_sie_chat_caches_zero_temperature_replies(service_factory):
    backend = FakeSIE()
    llm = SieChatLLM(service_factory(backend), "fake/chat")
    llm.complete(MESSAGES, max_tokens=5, temperature=0.0)
    llm.complete(MESSAGES, max_tokens=5, temperature=0.0)
    llm.complete(MESSAGES, max_tokens=5, temperature=0.7)
    assert len(backend.calls) == 2  # the second temp-0 call was a cache hit


def test_truncated_replies_are_not_cached(service_factory):
    backend = FakeSIE()
    original = backend.chat_completions
    replies = iter(["length", "stop"])

    def with_finish(model, messages, **kwargs):
        result = original(model, messages, **kwargs)
        result["choices"][0]["finish_reason"] = next(replies)
        return result

    backend.chat_completions = with_finish  # type: ignore[method-assign]
    llm = SieChatLLM(service_factory(backend), "fake/chat")
    assert llm.complete(MESSAGES, max_tokens=5, temperature=0.0).finish_reason == "length"
    assert llm.complete(MESSAGES, max_tokens=5, temperature=0.0).finish_reason == "stop"  # retried, not replayed
    assert llm.complete(MESSAGES, max_tokens=5, temperature=0.0).finish_reason == "stop"  # the complete one is cached now
    assert len(backend.calls) == 2


def test_sie_chat_errors_become_llm_errors(service_factory):
    from sie_sdk import SIEError

    llm = SieChatLLM(service_factory(FakeSIE(fail_with=SIEError("down"))), "fake/chat")
    with pytest.raises(LLMError):
        llm.complete(MESSAGES, max_tokens=5)


# ------------------------------------------------------------------------ factory


def _settings(tmp_path, **env):
    return load_settings(root=tmp_path, environ=env, use_dotenv=False)


def test_factory_defaults_to_the_sie_fallback(tmp_path, service_factory):
    settings = _settings(tmp_path)
    llm = build_llm(settings, service_factory(FakeSIE()))
    assert isinstance(llm, SieChatLLM) and llm.model == settings.sie.models.chat_fallback
    assert "development fallback" in describe_llm(settings)


def test_factory_builds_each_provider(tmp_path):
    openai = build_llm(_settings(tmp_path, LLM_PROVIDER="openai_compat", LLM_MODEL="m", LLM_API_KEY=KEY), None)
    anthropic = build_llm(_settings(tmp_path, LLM_PROVIDER="anthropic", LLM_MODEL="c", LLM_API_KEY=KEY), None)
    assert isinstance(openai, OpenAICompatLLM) and isinstance(anthropic, AnthropicLLM)


@pytest.mark.parametrize(
    "env",
    [
        {"LLM_PROVIDER": "openai_compat"},
        {"LLM_PROVIDER": "anthropic", "LLM_MODEL": "x"},
        {"LLM_PROVIDER": "mystery", "LLM_MODEL": "x", "LLM_API_KEY": KEY},
    ],
)
def test_factory_rejects_incomplete_or_unknown_configuration(tmp_path, env):
    with pytest.raises(ConfigError):
        build_llm(_settings(tmp_path, **env), None)


def test_fallback_without_a_service_is_a_config_error(tmp_path):
    with pytest.raises(ConfigError):
        build_llm(_settings(tmp_path), None)


def test_usage_meter_accumulates_by_stage():
    meter = UsageMeter()
    meter.add("diagnosis", TokenUsage(100, 10))
    meter.add("patch", TokenUsage(50, 5))
    meter.add("patch", TokenUsage(10, 1))
    assert meter.total == TokenUsage(160, 16) and meter.total.total == 176
    assert meter.by_stage()["patch"] == TokenUsage(60, 6) and meter.calls == 3
