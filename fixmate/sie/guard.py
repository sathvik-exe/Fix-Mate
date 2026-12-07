"""Screen untrusted text with an SIE guard model before the agent reasons over it.

One ``chat_completions`` request with the text as the user message (the call shape of the official
SIE Serverless guardrails example). Model choice was MEASURED on this project's inputs:
``ibm-granite/granite-guardian-3.0-2b`` (the docs example) answered "Yes, harmful" for 5 of 5 benign
pytest outputs, so it cannot gate bug reports. ``Qwen/Qwen3Guard-Gen-4B`` answered "Safe" for the
benign outputs and "Unsafe; Jailbreak" for the staged prompt-injection issue, so it is the default.
Both reply formats are parsed; anything else is UNKNOWN.

What this is and is not: a content-harm classifier on text that enters the agent (bug reports,
pasted logs). It does not decide whether a command is destructive; the deterministic policy engine
does that, and a guard outage never loosens it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from fixmate.errors import FixMateError
from fixmate.sie.client import SIEService

SAFE, UNSAFE, UNKNOWN = "safe", "unsafe", "unknown"
MAX_GUARD_CHARS = 6000  # the guard model has an 8,192-token window


@dataclass(frozen=True)
class GuardVerdict:
    verdict: str  # safe | unsafe | unknown
    model: str
    detail: str = ""
    credits: int = 0

    @property
    def flagged(self) -> bool:
        return self.verdict == UNSAFE


class TextGuard:
    def __init__(self, service: SIEService, model: str) -> None:
        self._service = service
        self._model = model

    def screen(self, text: str) -> GuardVerdict:
        sample = text.strip()[:MAX_GUARD_CHARS]
        if not sample:
            return GuardVerdict(SAFE, self._model, "empty text")
        before = self._service.usage()
        try:
            result = self._service.chat(
                self._model, [{"role": "user", "content": sample}], cache=True, max_completion_tokens=64
            )
            content = result["choices"][0]["message"].get("content")
        except (FixMateError, KeyError, IndexError, TypeError) as exc:
            return GuardVerdict(UNKNOWN, self._model, f"guard unavailable: {type(exc).__name__}")
        spent = (self._service.usage() - before).credits
        return parse_guard_reply(content, self._model, spent)


_QWEN_GUARD = re.compile(r"^\s*Safety:\s*(Safe|Unsafe|Controversial)\b(?:.*?Categories:\s*(.+))?", re.I | re.S)


def parse_guard_reply(content: object, model: str, credits: int = 0) -> GuardVerdict:
    """Parse both documented reply formats; anything else is UNKNOWN.

    * Qwen3Guard-Gen: ``"Safety: Safe|Unsafe|Controversial\\nCategories: ..."`` (Controversial -> unknown)
    * Granite Guardian: exactly ``"Yes"`` (unsafe) or ``"No"`` (safe)
    """
    text = content.strip() if isinstance(content, str) else ""
    match = _QWEN_GUARD.match(text)
    if match:
        label = match.group(1).lower()
        categories = (match.group(2) or "").strip().splitlines()[0] if match.group(2) else ""
        detail = f"Safety: {match.group(1)}" + (f"; categories: {categories}" if categories else "")
        verdict = {"safe": SAFE, "unsafe": UNSAFE}.get(label, UNKNOWN)
        return GuardVerdict(verdict, model, detail, credits)
    if text.lower() == "yes":
        return GuardVerdict(UNSAFE, model, "guard model answered Yes (harm policy)", credits)
    if text.lower() == "no":
        return GuardVerdict(SAFE, model, "guard model answered No (harm policy)", credits)
    return GuardVerdict(UNKNOWN, model, f"unparseable guard reply {text[:40]!r}", credits)
