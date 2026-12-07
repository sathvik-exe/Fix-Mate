"""Prompt templates and JSON schemas for diagnosis and patch generation.

Schemas follow the "strict" structured-output rules (every property required,
``additionalProperties: false``) so the same schema works with SIE's constrained decoding
and with OpenAI-style ``json_schema`` mode. Anthropic gets the schema as an instruction and
all replies are validated in code regardless of provider.
"""

from __future__ import annotations

from typing import Any

DIAGNOSIS_SYSTEM = (
    "You are a senior software engineer diagnosing a failing test. You are given the failure and "
    "numbered code snippets from the repository. Rules: use ONLY the snippets provided; never invent "
    "files, functions or behaviour; the bug is usually in the repository's source code, not in the test; "
    "rank at most 3 hypotheses from most to least likely; each hypothesis names the single snippet label "
    "(for example C2) that contains the faulty code, or \"none\" if you cannot see it in the snippets; "
    "cite the labels that support it; give a calibrated confidence between 0 and 1. If you are unsure, "
    "say so with a low confidence and ask clarifying questions. Be concise: each mechanism is at most "
    "two sentences, and do not repeat the code."
)

HYPOTHESES_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "hypotheses": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "chunk": {"type": "string"},
                    "location_hint": {"type": "string"},
                    "mechanism": {"type": "string"},
                    "evidence": {"type": "array", "items": {"type": "string"}},
                    "confidence": {"type": "number"},
                },
                "required": ["chunk", "location_hint", "mechanism", "evidence", "confidence"],
                "additionalProperties": False,
            },
        },
        "clarifying_questions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["hypotheses", "clarifying_questions"],
    "additionalProperties": False,
}

PATCH_SYSTEM = (
    "You are a senior software engineer fixing a bug with the smallest possible change. You are given "
    "the failure, the diagnosed root cause and the exact source of the faulty code. Rules: change as few "
    "lines as possible; never edit tests; do not refactor or reformat unrelated code; every edit's "
    "\"old\" text must be copied EXACTLY from the provided source (same indentation and characters) and "
    "must appear exactly once in that file; \"new\" is its replacement. If the provided code does not "
    "contain the fault, return an empty edits list and explain why. Keep the explanation to two sentences."
)

PATCH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "explanation": {"type": "string"},
        "edits": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old": {"type": "string"},
                    "new": {"type": "string"},
                },
                "required": ["path", "old", "new"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["explanation", "edits"],
    "additionalProperties": False,
}


def render_snippets(snippets: list[tuple[str, str, str]]) -> str:
    """``(label, location, code)`` triples as a numbered block."""
    return "\n\n".join(f"[{label}] {location}\n```python\n{code}\n```" for label, location, code in snippets)
