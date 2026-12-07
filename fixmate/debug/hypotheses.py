"""Generate and rank root-cause hypotheses, grounded in retrieved code.

Pipeline: LLM proposes up to three hypotheses over labelled snippets -> ``evidence`` checks
that every cited label and target really exists in the snippets we supplied -> a combined
score ranks them -> the uncertainty gate decides whether to proceed or ask the developer.
A hypothesis the model cannot tie to a snippet (``chunk: "none"``) is kept but marked
ungrounded, and an ungrounded top hypothesis always means "ask".
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from fixmate.config import DiagnosisSettings, LlmTuning
from fixmate.debug.failure_parser import FailureInfo
from fixmate.llm.base import LLMClient, LLMError, TokenUsage, extract_json
from fixmate.llm.prompts import DIAGNOSIS_SYSTEM, HYPOTHESES_SCHEMA, render_snippets
from fixmate.repo.chunker import Chunk
from fixmate.retrieval.keyword import Hit

MAX_HYPOTHESES = 3
EXCERPT_IN_PROMPT = 1200


@dataclass
class Hypothesis:
    rank: int
    chunk: Chunk | None  # the snippet the model says holds the fault (None if it could not say)
    location_hint: str
    mechanism: str
    evidence: list[Chunk]
    confidence: float  # as reported by the model, clamped to 0..1
    grounded: bool
    evidence_fraction: float  # share of cited labels that are valid snippets
    retrieval_support: float  # 1.0 for traceback frames, else 1/(1+rank) in the arm's hits
    score: float = 0.0

    def location(self) -> str:
        return self.chunk.location() if self.chunk else f"unknown ({self.location_hint or 'no location given'})"

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "chunk_id": self.chunk.id if self.chunk else None,
            "path": self.chunk.path if self.chunk else None,
            "symbol": self.chunk.qualname if self.chunk else None,
            "location_hint": self.location_hint,
            "mechanism": self.mechanism,
            "evidence": [c.id for c in self.evidence],
            "confidence": round(self.confidence, 3),
            "grounded": self.grounded,
            "evidence_fraction": round(self.evidence_fraction, 3),
            "retrieval_support": round(self.retrieval_support, 3),
            "score": round(self.score, 3),
        }


@dataclass
class Diagnosis:
    hypotheses: list[Hypothesis]
    action: str  # "proceed" | "ask"
    reasons: list[str]
    questions: list[str]
    usage: TokenUsage = field(default_factory=TokenUsage)
    context: list[Chunk] = field(default_factory=list)

    @property
    def top(self) -> Hypothesis | None:
        return self.hypotheses[0] if self.hypotheses else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "reasons": self.reasons,
            "questions": self.questions,
            "hypotheses": [h.to_dict() for h in self.hypotheses],
            "context_chunks": [c.id for c in self.context],
            "tokens": {"input": self.usage.input_tokens, "output": self.usage.output_tokens},
        }


def build_prompt(
    info: FailureInfo, context: Sequence[Chunk], feedback: str | None = None
) -> tuple[str, dict[str, Chunk]]:
    labels = {f"C{i}": chunk for i, chunk in enumerate(context, start=1)}
    snippets = render_snippets([(label, chunk.location(), chunk.text) for label, chunk in labels.items()])
    hints = []
    if info.category:
        hints.append(f"Failure kind (from a classifier): {info.category}")
    if info.entities:
        hints.append("Names found in the error: " + ", ".join(str(e["text"]) for e in info.entities[:12]))
    parts = [
        "## Failure",
        info.summary(),
        *hints,
        "Raw output (tail):",
        info.excerpt[-EXCERPT_IN_PROMPT:],
        *(
            ["## Previous attempt FAILED verification (do not repeat it; reconsider the cause)", feedback]
            if feedback
            else []
        ),
        "## Code snippets",
        snippets,
        "## Task",
        'Return JSON with "hypotheses" (most likely first) and "clarifying_questions" '
        "(empty if you are confident).",
    ]
    return "\n".join(parts), labels


def _support(chunk: Chunk, hits: Sequence[Hit], frame_ids: set[str]) -> float:
    if chunk.id in frame_ids:
        return 1.0
    for hit in hits:
        if hit.chunk.id == chunk.id:
            return 1.0 / (1.0 + hit.rank)
    return 0.2  # present in the context but neither a traceback frame nor a ranked hit


def parse_hypotheses(
    data: dict[str, Any], labels: dict[str, Chunk], hits: Sequence[Hit], frame_ids: set[str]
) -> tuple[list[Hypothesis], list[str]]:
    raw_items = data.get("hypotheses")
    if not isinstance(raw_items, list):
        raise LLMError('reply has no "hypotheses" list')
    hypotheses: list[Hypothesis] = []
    for item in raw_items[:MAX_HYPOTHESES]:
        if not isinstance(item, dict):
            continue
        label = str(item.get("chunk", "")).strip().upper()
        target = labels.get(label)
        cited = [str(e).strip().upper() for e in item.get("evidence", []) if isinstance(e, str)]
        valid = [labels[c] for c in cited if c in labels]
        try:
            confidence = min(max(float(item.get("confidence", 0.0)), 0.0), 1.0)
        except (TypeError, ValueError):
            confidence = 0.0
        hypotheses.append(
            Hypothesis(
                rank=0,
                chunk=target,
                location_hint=str(item.get("location_hint", "")).strip(),
                mechanism=str(item.get("mechanism", "")).strip(),
                evidence=valid,
                confidence=confidence,
                grounded=target is not None,
                evidence_fraction=(len(valid) / len(cited)) if cited else 0.0,
                retrieval_support=_support(target, hits, frame_ids) if target else 0.0,
            )
        )
    questions = [str(q).strip() for q in data.get("clarifying_questions", []) if isinstance(q, str) and q.strip()]
    return hypotheses, questions


def score_hypothesis(h: Hypothesis) -> float:
    """0.5 model confidence + 0.3 retrieval/traceback support + 0.2 evidence validity (grounded only)."""
    evidence = h.evidence_fraction if h.grounded else 0.0
    return 0.5 * h.confidence + 0.3 * h.retrieval_support + 0.2 * evidence


def decide(
    hypotheses: list[Hypothesis], questions: list[str], settings: DiagnosisSettings
) -> tuple[str, list[str], list[str]]:
    """Return (action, reasons, questions). Ask when evidence is weak or the top two disagree."""
    reasons: list[str] = []
    if not hypotheses:
        reasons.append("the model produced no hypotheses")
    else:
        top = hypotheses[0]
        if not top.grounded:
            reasons.append("the most likely cause is not in any retrieved code snippet")
        if top.score < settings.min_confidence:
            reasons.append(f"combined confidence {top.score:.2f} is below {settings.min_confidence:.2f}")
        if len(hypotheses) > 1:
            second = hypotheses[1]
            different_place = (second.chunk.id if second.chunk else None) != (top.chunk.id if top.chunk else None)
            if different_place and top.score - second.score < settings.min_margin:
                reasons.append(
                    f"two different locations are nearly tied ({top.score:.2f} vs {second.score:.2f})"
                )
    if not reasons:
        return "proceed", [], []
    if not questions:
        questions = [
            "Can you share the full failing test and any recent change that touched this area?",
            "Is the failing assertion the intended behaviour, or is the expected value wrong?",
        ]
    return "ask", reasons, questions


def diagnose(
    llm: LLMClient,
    info: FailureInfo,
    context: Sequence[Chunk],
    hits: Sequence[Hit],
    frame_ids: set[str],
    *,
    diagnosis_settings: DiagnosisSettings,
    tuning: LlmTuning,
    feedback: str | None = None,
) -> Diagnosis:
    """Ask the LLM for hypotheses, verify their evidence, rank them and decide proceed/ask."""
    prompt, labels = build_prompt(info, context, feedback)
    messages = [{"role": "system", "content": DIAGNOSIS_SYSTEM}, {"role": "user", "content": prompt}]
    response = llm.complete(
        messages,
        max_tokens=tuning.max_output_tokens,
        temperature=tuning.temperature,
        json_schema=HYPOTHESES_SCHEMA,
    )
    if response.finish_reason == "length":
        raise LLMError(
            "diagnosis reply was cut off by the token limit; raise llm.max_output_tokens. "
            f"Reply began: {response.text[:200]!r}"
        )
    data = extract_json(response.text)
    hypotheses, questions = parse_hypotheses(data, labels, hits, frame_ids)
    for h in hypotheses:
        h.score = score_hypothesis(h)
    hypotheses.sort(key=lambda h: -h.score)
    for position, h in enumerate(hypotheses, start=1):
        h.rank = position
    action, reasons, questions = decide(hypotheses, questions, diagnosis_settings)
    return Diagnosis(hypotheses, action, reasons, questions, response.usage, list(context))
