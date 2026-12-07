"""Structured error information through SIE Extract.

Two calls, both on short text because the GLiNER-family models accept 512 tokens
(confirmed by ``fixmate doctor`` from ``list_models()``):

  * entity extraction (``fastino/gliner2-large-v1``): pulls function, class, variable,
    module and file names out of the error message and assertion text, including names
    the traceback regex cannot see (for example ``KeyError: 'weight'``).
  * failure classification (zero-shot ``MoritzLaurer/deberta-v3-large-zeroshot-v2.0``):
    labels the failure kind so the diagnosis prompt can say what sort of bug this is.

Both degrade gracefully: an SIE error leaves the regex-parsed ``FailureInfo`` untouched.
"""

from __future__ import annotations

from fixmate.debug.failure_parser import FailureInfo
from fixmate.errors import FixMateError
from fixmate.sie.client import SIEService

ENTITY_LABELS = ["function name", "class name", "variable name", "module name", "file path", "parameter name"]
CATEGORY_STATEMENTS = {
    "wrong result": "The test fails because the code returns a wrong or unexpected result.",
    "unexpected exception": "The test fails because the code raises an unexpected exception.",
    "missing exception": "The test fails because the code does not raise an exception it should raise.",
    "setup or import problem": "The test fails because of an import error or a setup problem.",
    "performance or hang": "The test fails because of a timeout or an infinite loop.",
}
MAX_EXTRACT_CHARS = 1400  # about 350 tokens, under the model's 512-token limit
MIN_ENTITY_SCORE = 0.4
MAX_ENTITIES = 20


def extraction_text(info: FailureInfo) -> str:
    parts = []
    if info.test_id:
        parts.append(f"Test: {info.test_id}")
    parts.append(f"{info.exception_type or 'Error'}: {info.message}")
    parts.extend(info.assertion_lines[:4])
    for frame in (info.repo_frames or info.frames)[-3:]:
        parts.append(f"{frame.path} in {frame.function}: {frame.code}")
    return "\n".join(parts)[:MAX_EXTRACT_CHARS]


class ErrorExtractor:
    def __init__(self, service: SIEService, extract_model: str, classify_model: str) -> None:
        self._service = service
        self._extract_model = extract_model
        self._classify_model = classify_model

    def enrich(self, info: FailureInfo, *, classify: bool = True) -> FailureInfo:
        """Add SIE entities (and optionally a failure category) to ``info`` in place."""
        text = extraction_text(info)
        if not text.strip():
            return info
        try:
            result = self._service.extract(self._extract_model, text, labels=ENTITY_LABELS)
            seen: set[str] = set()
            for entity in result.get("entities", []):
                value = str(entity.get("text", "")).strip()
                if not value or entity.get("score", 0) < MIN_ENTITY_SCORE or value.lower() in seen:
                    continue
                seen.add(value.lower())
                info.entities.append(
                    {"text": value, "label": entity.get("label"), "score": round(float(entity.get("score", 0)), 3)}
                )
                if len(info.entities) >= MAX_ENTITIES:
                    break
        except FixMateError:
            pass
        if classify:
            try:
                result = self._service.extract(
                    self._classify_model,
                    text,
                    labels=list(CATEGORY_STATEMENTS.values()),
                    options={"hypothesis_template": "{}", "multi_label": True},
                )
                best = max(result.get("classifications", []), key=lambda c: c.get("score", 0), default=None)
                if best is not None:
                    by_statement = {v: k for k, v in CATEGORY_STATEMENTS.items()}
                    info.category = by_statement.get(best.get("label"), best.get("label"))
            except FixMateError:
                pass
        return info
