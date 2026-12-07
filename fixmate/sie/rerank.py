"""Reranking candidate code chunks through SIE Score.

``SIEService.score`` sends ``(id, text)`` pairs to a cross-encoder reranker and returns
scores sorted best first. The reranker reads the query and each chunk together, which is
how it separates "mentions the same words" from "contains the bug".
"""

from __future__ import annotations

from dataclasses import dataclass

from fixmate.repo.chunker import Chunk
from fixmate.sie.client import SIEService

RERANK_INSTRUCTION = (
    "Given a failing test and its error, judge whether this code is where the bug is, "
    "that is, the function whose behaviour causes the failure"
)


@dataclass(frozen=True)
class RerankedChunk:
    chunk: Chunk
    score: float
    rank: int  # 0 = best


class ChunkReranker:
    def __init__(self, service: SIEService, model: str, *, use_instruction: bool = True) -> None:
        self._service = service
        self._model = model
        self._instruction = RERANK_INSTRUCTION if use_instruction else None

    @property
    def model(self) -> str:
        return self._model

    def rerank(self, query: str, chunks: list[Chunk], top: int) -> list[RerankedChunk]:
        if not chunks:
            return []
        by_id = {c.id: c for c in chunks}
        scores = self._service.score(
            self._model,
            query,
            [(c.id, c.embed_text()) for c in chunks],
            instruction=self._instruction,
        )
        ranked = [
            RerankedChunk(by_id[str(entry["item_id"])], float(entry["score"]), int(entry.get("rank", i)))
            for i, entry in enumerate(scores)
            if str(entry["item_id"]) in by_id
        ]
        ranked.sort(key=lambda r: -r.score)
        return [RerankedChunk(r.chunk, r.score, position) for position, r in enumerate(ranked[:top])]
