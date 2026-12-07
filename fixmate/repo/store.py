"""On-disk code index: chunks, embeddings, dependency graph and metadata.

Layout (one directory per repository commit, so an index always matches the code it was
built from):

    data/indexes/<repo>/<commit12>/
        chunks.jsonl      one chunk per line
        embeddings.npy    float32, L2-normalised, one row per chunk, same order
        graph.json        import and call edges
        meta.json         repo, commit, embedding model, dims, counts, build info
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from fixmate.errors import FixMateError
from fixmate.repo.chunker import Chunk
from fixmate.repo.depgraph import DependencyGraph


class IndexError_(FixMateError):
    """The index is missing, incomplete or inconsistent."""


def index_dir(indexes_root: Path, repo: str, commit: str) -> Path:
    return Path(indexes_root) / repo / commit[:12]


def normalise_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


@dataclass
class CodeIndex:
    repo: str
    commit: str
    model: str
    chunks: list[Chunk]
    embeddings: np.ndarray  # (n, d) float32, rows L2-normalised
    graph: DependencyGraph = field(default_factory=DependencyGraph)
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._by_id = {c.id: i for i, c in enumerate(self.chunks)}

    def position(self, chunk_id: str) -> int | None:
        return self._by_id.get(chunk_id)

    def get(self, chunk_id: str) -> Chunk | None:
        pos = self._by_id.get(chunk_id)
        return self.chunks[pos] if pos is not None else None

    def find(self, path: str, qualname: str) -> list[Chunk]:
        """All chunks (parts) of a symbol."""
        return [c for c in self.chunks if c.path == path and c.qualname == qualname]

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "chunks.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
            for chunk in self.chunks:
                handle.write(json.dumps(chunk.to_json(), ensure_ascii=False) + "\n")
        tmp = directory / "embeddings.tmp.npy"
        np.save(tmp, self.embeddings.astype(np.float32))
        os.replace(tmp, directory / "embeddings.npy")
        graph = {
            "imports": {k: sorted(v) for k, v in self.graph.imports.items()},
            "callees": {k: sorted(v) for k, v in self.graph.callees.items() if v},
        }
        (directory / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
        meta = dict(self.meta)
        meta.update(
            repo=self.repo,
            commit=self.commit,
            model=self.model,
            chunk_count=len(self.chunks),
            dims=int(self.embeddings.shape[1]) if self.embeddings.size else 0,
        )
        (directory / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")

    @staticmethod
    def exists(directory: Path) -> bool:
        return all((Path(directory) / n).is_file() for n in ("chunks.jsonl", "embeddings.npy", "meta.json"))

    @staticmethod
    def load(directory: Path) -> CodeIndex:
        directory = Path(directory)
        if not CodeIndex.exists(directory):
            raise IndexError_(f"No index at {directory}. Build one with: python -m fixmate index <repo>")
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        chunks = [
            Chunk.from_json(json.loads(line))
            for line in (directory / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        embeddings = np.load(directory / "embeddings.npy")
        if embeddings.shape[0] != len(chunks) or len(chunks) != meta.get("chunk_count"):
            raise IndexError_("Index is inconsistent (chunk and embedding counts differ); rebuild it")
        graph = DependencyGraph()
        graph_file = directory / "graph.json"
        if graph_file.is_file():
            raw = json.loads(graph_file.read_text(encoding="utf-8"))
            graph.imports = {k: set(v) for k, v in raw.get("imports", {}).items()}
            for module, targets in graph.imports.items():
                for target in targets:
                    graph.imported_by.setdefault(target, set()).add(module)
            graph.callees = {k: set(v) for k, v in raw.get("callees", {}).items()}
            for caller, targets in graph.callees.items():
                for callee in targets:
                    graph.callers.setdefault(callee, set()).add(caller)
        return CodeIndex(meta["repo"], meta["commit"], meta["model"], chunks, embeddings, graph, meta)
