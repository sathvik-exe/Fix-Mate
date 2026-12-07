"""Keyword baseline: BM25 over identifier tokens.

This is the "without SIE" arm. It is a competent baseline, not a strawman: identifiers are
split on snake_case and camelCase, path and symbol names are boosted by repetition, and the
scoring is standard Okapi BM25 (k1=1.5, b=0.75). Pure Python and numpy, no extra packages.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from fixmate.repo.chunker import Chunk
from fixmate.repo.store import CodeIndex
from fixmate.retrieval.query import tokenize_identifiers


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    rank: int  # 0 = best


def chunk_tokens(chunk: Chunk) -> list[str]:
    """Searchable tokens for a chunk. Symbol and path names count three times."""
    name_tokens = tokenize_identifiers(f"{chunk.path} {chunk.qualname} {chunk.signature}")
    return name_tokens * 3 + tokenize_identifiers(chunk.docstring) + tokenize_identifiers(chunk.text)


class BM25:
    def __init__(self, documents: list[list[str]], *, k1: float = 1.5, b: float = 0.75) -> None:
        self._k1, self._b = k1, b
        self._count = len(documents)
        self._lengths = np.array([len(d) for d in documents], dtype=np.float32)
        self._avg = float(self._lengths.mean()) if self._count else 0.0
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for doc_id, tokens in enumerate(documents):
            for token, freq in Counter(tokens).items():
                postings[token].append((doc_id, freq))
        self._postings = postings

    def scores(self, query_tokens: list[str]) -> np.ndarray:
        result = np.zeros(self._count, dtype=np.float32)
        if not self._count or self._avg == 0:
            return result
        for token in set(query_tokens):
            posting = self._postings.get(token)
            if not posting:
                continue
            idf = math.log(1 + (self._count - len(posting) + 0.5) / (len(posting) + 0.5))
            for doc_id, freq in posting:
                norm = freq + self._k1 * (1 - self._b + self._b * self._lengths[doc_id] / self._avg)
                result[doc_id] += idf * freq * (self._k1 + 1) / norm
        return result


class KeywordRetriever:
    name = "keyword"

    def __init__(self, index: CodeIndex) -> None:
        self._index = index
        self._bm25 = BM25([chunk_tokens(c) for c in index.chunks])

    def retrieve(self, keyword_text: str, k: int) -> list[Hit]:
        scores = self._bm25.scores(tokenize_identifiers(keyword_text))
        order = np.argsort(-scores, kind="stable")[:k]
        return [
            Hit(self._index.chunks[int(i)], float(scores[int(i)]), rank)
            for rank, i in enumerate(order)
            if scores[int(i)] > 0
        ]
