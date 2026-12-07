"""Generate a minimal patch for a diagnosed root cause.

The model sees the exact source of the faulty chunk (and its direct callees' signatures are
available through the context), proposes search/replace edits, and code validates them
against the real file. If validation fails, the specific error is fed back ONCE so the model
can correct the edit; after that the patch attempt is reported as failed rather than looped.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fixmate.config import LlmTuning
from fixmate.debug.failure_parser import FailureInfo
from fixmate.debug.hypotheses import Hypothesis
from fixmate.llm.base import LLMClient, LLMError, TokenUsage, extract_json
from fixmate.llm.prompts import PATCH_SCHEMA, PATCH_SYSTEM, render_snippets
from fixmate.repair.edits import Edit, PatchLimits, PatchPlan, plan_edits
from fixmate.repo.chunker import Chunk
from fixmate.safety.paths import PathGuard

MAX_FIX_ATTEMPTS = 2  # first try + one correction with validation feedback


@dataclass
class PatchProposal:
    explanation: str
    edits: list[Edit]
    plan: PatchPlan
    usage: TokenUsage = field(default_factory=TokenUsage)
    attempts: int = 1

    @property
    def ok(self) -> bool:
        return self.plan.ok

    def to_dict(self) -> dict[str, Any]:
        added, removed = self.plan.stats if self.plan.files else (0, 0)
        return {
            "ok": self.ok,
            "explanation": self.explanation,
            "attempts": self.attempts,
            "errors": self.plan.errors,
            "files": [f.path for f in self.plan.files],
            "lines_added": added,
            "lines_removed": removed,
            "diff": self.plan.diff,
            "tokens": {"input": self.usage.input_tokens, "output": self.usage.output_tokens},
        }


def _parse_edits(data: dict[str, Any]) -> tuple[str, list[Edit]]:
    explanation = str(data.get("explanation", "")).strip()
    raw = data.get("edits")
    if not isinstance(raw, list):
        raise LLMError('reply has no "edits" list')
    edits: list[Edit] = []
    for item in raw:
        if isinstance(item, dict) and all(isinstance(item.get(k), str) for k in ("path", "old", "new")):
            edits.append(Edit(item["path"], item["old"], item["new"]))
    return explanation, edits


def _target_source(hypothesis: Hypothesis, index_chunks: Sequence[Chunk]) -> list[Chunk]:
    """All parts of the faulty symbol, so the model sees the whole function."""
    target = hypothesis.chunk
    if target is None:
        return []
    parts = [c for c in index_chunks if c.path == target.path and c.qualname == target.qualname]
    return sorted(parts, key=lambda c: c.part) or [target]


def generate_patch(
    llm: LLMClient,
    info: FailureInfo,
    hypothesis: Hypothesis,
    repo_root: Path,
    index_chunks: Sequence[Chunk],
    *,
    tuning: LlmTuning,
    guard: PathGuard | None = None,
    limits: PatchLimits = PatchLimits(),
    feedback: str | None = None,
) -> PatchProposal:
    targets = _target_source(hypothesis, index_chunks)
    if not targets:
        raise LLMError("the top hypothesis has no code location, so no patch can be generated")
    snippets = render_snippets([("TARGET", t.location(), t.text) for t in targets])
    user = "\n".join(
        [
            "## Failure",
            info.summary(),
            "## Diagnosed root cause",
            f"Location: {hypothesis.location()}",
            f"Mechanism: {hypothesis.mechanism}",
            *(["## Previous attempt FAILED verification (do not repeat it)", feedback] if feedback else []),
            "## Faulty code (copy 'old' text exactly from here)",
            snippets,
            f'## Task\nReturn JSON with "explanation" and "edits". The file path for every edit is "{targets[0].path}".',
        ]
    )
    messages: list[dict[str, str]] = [{"role": "system", "content": PATCH_SYSTEM}, {"role": "user", "content": user}]
    usage = TokenUsage()
    plan = PatchPlan(errors=["not attempted"])
    explanation, edits = "", []
    for attempt in range(1, MAX_FIX_ATTEMPTS + 1):
        response = llm.complete(
            messages,
            max_tokens=tuning.max_output_tokens,
            temperature=tuning.temperature,
            json_schema=PATCH_SCHEMA,
        )
        usage = usage + response.usage
        if response.finish_reason == "length":
            raise LLMError("patch reply was cut off by the token limit; raise llm.max_output_tokens")
        explanation, edits = _parse_edits(extract_json(response.text))
        plan = plan_edits(repo_root, edits, guard, limits)
        if plan.ok or attempt == MAX_FIX_ATTEMPTS or not edits:
            return PatchProposal(explanation, edits, plan, usage, attempt)
        messages.append({"role": "assistant", "content": response.text})
        messages.append(
            {
                "role": "user",
                "content": "Your edits were rejected:\n- "
                + "\n- ".join(plan.errors)
                + "\nReturn corrected JSON. Copy 'old' exactly from the faulty code above.",
            }
        )
    return PatchProposal(explanation, edits, plan, usage, MAX_FIX_ATTEMPTS)
