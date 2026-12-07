"""Dense semantic retrieval: SIE Encode query vector against the stored chunk vectors."""

from __future__ import annotations

import numpy as np

from fixmate.repo.store import CodeIndex
from fixmate.retrieval.keyword import Hit
from fixmate.sie.embed import CodeEmbedder


class DenseRetriever:
    name = "dense"

    def __init__(self, index: CodeIndex, embedder: CodeEmbedder) -> None:
        if embedder.model != index.model:
            raise ValueError(
                f"Query model '{embedder.model}' differs from the index model '{index.model}'; "
                "vectors from different models are not comparable"
            )
        self._index = index
        self._embedder = embedder

    def retrieve(self, semantic_text: str, k: int) -> list[Hit]:
        query = self._embedder.embed_query(semantic_text)
        similarity = self._index.embeddings @ query  # both sides are L2-normalised: cosine
        k = min(k, similarity.shape[0])
        top = np.argpartition(-similarity, k - 1)[:k]
        order = top[np.argsort(-similarity[top], kind="stable")]
        return [Hit(self._index.chunks[int(i)], float(similarity[int(i)]), rank) for rank, i in enumerate(order)]
