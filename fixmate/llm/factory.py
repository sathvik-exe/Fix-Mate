"""Pick the LLM adapter from configuration.

Two kinds of inference are kept apart everywhere (CLI output, API responses, benchmark
reports):
  * ``sie``       the reasoning model runs on SIE Serverless (Superlinked), billed in SIE credits;
  * ``external``  a third-party frontier provider (OpenAI-compatible or Anthropic), billed by them.
SIE's retrieval models (embeddings, reranker, extractor, classifier) always run on SIE,
whichever LLM is chosen.
"""

from __future__ import annotations

from typing import Any

from fixmate.config import Settings
from fixmate.errors import ConfigError
from fixmate.llm.anthropic import AnthropicLLM
from fixmate.llm.base import LLMClient
from fixmate.llm.openai_compat import OpenAICompatLLM
from fixmate.llm.sie_chat import SieChatLLM
from fixmate.sie.client import SIEService

PROVIDERS = ("openai_compat", "anthropic", "sie")


def _provider(settings: Settings) -> str:
    return (settings.llm.provider or "").strip().lower() or "sie"


def llm_info(settings: Settings) -> dict[str, Any]:
    """What reasons, where it runs and how it is billed. Never includes the key."""
    provider = _provider(settings)
    if provider == "sie":
        return {
            "provider": "sie",
            "model": settings.llm.model or settings.sie.models.chat_fallback,
            "inference": "sie",
            "billing": "SIE credits",
            "note": "development fallback: no external frontier LLM configured" if not settings.llm.provider else "",
        }
    return {
        "provider": provider,
        "model": settings.llm.model,
        "inference": "external",
        "billing": f"{provider} account",
        "base_url_set": bool(settings.llm.base_url),
        "key_set": settings.llm.api_key is not None,
        "note": "",
    }


def describe_llm(settings: Settings) -> str:
    info = llm_info(settings)
    where = "SIE inference" if info["inference"] == "sie" else "EXTERNAL provider inference"
    note = f"; {info['note']}" if info["note"] else ""
    return f"{info['provider']} / {info['model']} ({where}, billed in {info['billing']}{note})"


def build_llm(settings: Settings, service: SIEService | None, *, use_cache: bool = True) -> LLMClient:
    provider = _provider(settings)
    attempts = settings.llm_tuning.max_attempts
    if provider == "sie":
        if service is None:
            raise ConfigError("No LLM_PROVIDER configured and no SIE service available for the fallback model")
        return SieChatLLM(service, settings.llm.model or settings.sie.models.chat_fallback, use_cache=use_cache)
    if provider in ("openai_compat", "anthropic"):
        if settings.llm.api_key is None or not settings.llm.model:
            raise ConfigError(f"LLM_PROVIDER={provider} needs LLM_API_KEY and LLM_MODEL")
        common = {
            "model": settings.llm.model,
            "api_key": settings.llm.api_key.reveal(),
            "base_url": settings.llm.base_url,
            "max_attempts": attempts,
            "redactor": settings.redactor(),
        }
        return OpenAICompatLLM(**common) if provider == "openai_compat" else AnthropicLLM(**common)
    raise ConfigError(f"Unknown LLM_PROVIDER '{provider}'; choose from {', '.join(PROVIDERS)}")
