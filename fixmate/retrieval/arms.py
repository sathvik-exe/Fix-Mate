"""The three retrieval arms compared by the evaluation, behind one interface.

  * ``keyword``  BM25 over identifiers (no SIE)
  * ``dense``    SIE Encode + cosine similarity
  * ``rerank``   SIE Encode for ``candidates`` chunks, then SIE Score rerank to ``rerank_top``

``build_context`` turns an arm's hits into the code the LLM sees. It always adds the chunks
for the traceback frames first, in every arm, so the arms differ only in how they find the
remaining code (this keeps the end-to-end comparison fair and isolates retrieval).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from fixmate.config import RetrievalSettings
from fixmate.debug.failure_parser import FailureInfo
from fixmate.repo.chunker import Chunk
from fixmate.repo.store import CodeIndex
from fixmate.retrieval.keyword import Hit, KeywordRetriever
from fixmate.retrieval.query import RetrievalQuery, build_query
from fixmate.retrieval.semantic import DenseRetriever
from fixmate.sie.embed import CodeEmbedder
from fixmate.sie.rerank import ChunkReranker

ARM_NAMES = ("keyword", "dense", "rerank")


@dataclass(frozen=True)
class RetrievalResult:
    arm: str
    hits: list[Hit]
    query: RetrievalQuery


class RetrievalArm(Protocol):
    name: str

    def retrieve(self, info: FailureInfo, k: int) -> RetrievalResult: ...


class KeywordArm:
    name = "keyword"

    def __init__(self, index: CodeIndex) -> None:
        self._retriever = KeywordRetriever(index)

    def retrieve(self, info: FailureInfo, k: int) -> RetrievalResult:
        query = build_query(info, include_entities=False)  # the baseline never sees SIE output
        return RetrievalResult(self.name, self._retriever.retrieve(query.keyword_text, k), query)


class DenseArm:
    name = "dense"

    def __init__(self, index: CodeIndex, embedder: CodeEmbedder) -> None:
        self._retriever = DenseRetriever(index, embedder)

    def retrieve(self, info: FailureInfo, k: int) -> RetrievalResult:
        query = build_query(info, include_entities=True)
        return RetrievalResult(self.name, self._retriever.retrieve(query.semantic_text, k), query)


class RerankArm:
    name = "rerank"

    def __init__(
        self, index: CodeIndex, embedder: CodeEmbedder, reranker: ChunkReranker, *, candidates: int
    ) -> None:
        self._dense = DenseRetriever(index, embedder)
        self._reranker = reranker
        self._candidates = candidates

    def retrieve(self, info: FailureInfo, k: int) -> RetrievalResult:
        query = build_query(info, include_entities=True)
        candidates = self._dense.retrieve(query.semantic_text, max(self._candidates, k))
        ranked = self._reranker.rerank(query.semantic_text, [h.chunk for h in candidates], k)
        hits = [Hit(r.chunk, r.score, r.rank) for r in ranked]
        return RetrievalResult(self.name, hits, query)


def build_arm(
    name: str,
    index: CodeIndex,
    settings_retrieval: RetrievalSettings,
    *,
    embedder: CodeEmbedder | None = None,
    reranker: ChunkReranker | None = None,
) -> RetrievalArm:
    if name == "keyword":
        return KeywordArm(index)
    if name == "dense":
        if embedder is None:
            raise ValueError("dense arm needs an embedder")
        return DenseArm(index, embedder)
    if name == "rerank":
        if embedder is None or reranker is None:
            raise ValueError("rerank arm needs an embedder and a reranker")
        return RerankArm(index, embedder, reranker, candidates=settings_retrieval.candidates)
    raise ValueError(f"unknown arm '{name}'; choose from {', '.join(ARM_NAMES)}")


def frame_chunks(info: FailureInfo, index: CodeIndex, *, limit: int = 3) -> list[Chunk]:
    """Chunks that contain the innermost repository frames of the traceback."""
    found: list[Chunk] = []
    for frame in reversed(info.repo_frames):
        best: Chunk | None = None
        for chunk in index.chunks:
            if chunk.path == frame.path and chunk.kind in ("function", "method") and chunk.start_line <= frame.lineno <= chunk.end_line:
                best = chunk
                break
        if best is not None and best not in found:
            found.append(best)
        if len(found) >= limit:
            break
    return found


def build_context(
    info: FailureInfo, hits: list[Hit], index: CodeIndex, *, top_k: int, char_budget: int
) -> list[Chunk]:
    """Frame chunks first, then the arm's top hits, within a character budget (same for all arms)."""
    selected: list[Chunk] = []
    used = 0
    for chunk in [*frame_chunks(info, index), *(h.chunk for h in hits[:top_k])]:
        if chunk in selected:
            continue
        size = len(chunk.text)
        if selected and used + size > char_budget:
            continue
        selected.append(chunk)
        used += size
    return selected
