"""Code embeddings through SIE Encode.

Queries and documents are encoded differently on purpose (``is_query`` is part of the
SDK's ``encode`` signature and is cached separately). For instruction-tuned embedders the
SDK accepts an ``instruction``; we describe the retrieval task so a failing-test
description lands near the code that causes it.
"""

from __future__ import annotations

import numpy as np

from fixmate.repo.store import normalise_rows
from fixmate.sie.client import SIEService

QUERY_INSTRUCTION = (
    "Given a failing test, its error message and traceback, retrieve the source code "
    "(functions and classes) that contains the root cause of the bug"
)


class CodeEmbedder:
    def __init__(self, service: SIEService, model: str, *, use_instruction: bool = True) -> None:
        self._service = service
        self._model = model
        self._instruction = QUERY_INSTRUCTION if use_instruction else None

    @property
    def model(self) -> str:
        return self._model

    def embed_query(self, text: str) -> np.ndarray:
        matrix = self._service.encode_dense(self._model, [text], is_query=True, instruction=self._instruction)
        return normalise_rows(matrix)[0]

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return normalise_rows(self._service.encode_dense(self._model, texts, is_query=False))
