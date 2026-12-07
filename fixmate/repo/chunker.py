"""Turn parsed modules into retrievable chunks.

One chunk per function and method (full source, decorators included), one summary chunk
per class (header, docstring and method signatures, not the method bodies, which are
chunks of their own), and one module chunk (docstring and the names it defines). A
function longer than ``max_chunk_chars`` is split on line boundaries into numbered parts
so no part exceeds the embedding budget.

``Chunk.id`` is unique inside a repository snapshot and is what retrieval, evidence
and evaluation all refer to.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from fixmate.repo.ast_parser import ParsedModule, Symbol

MODULE_SUMMARY_NAMES = 60


@dataclass(frozen=True)
class Chunk:
    id: str
    path: str
    module: str
    qualname: str  # "" for module chunks
    kind: str  # function | method | class | module
    start_line: int
    end_line: int
    signature: str
    docstring: str
    text: str  # source (or summary) shown to the LLM and used for BM25
    is_test: bool
    part: int = 1
    parts: int = 1

    def embed_text(self) -> str:
        """Text sent to the embedder / reranker: a small header plus the code."""
        symbol = self.qualname or "<module>"
        header = f"# file: {self.path}\n# symbol: {symbol} ({self.kind})\n"
        return header + self.text

    def location(self) -> str:
        symbol = f"::{self.qualname}" if self.qualname else ""
        return f"{self.path}{symbol} (lines {self.start_line}-{self.end_line})"

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_json(data: dict[str, Any]) -> Chunk:
        return Chunk(**data)


def _slice(module: ParsedModule, start: int, end: int) -> str:
    return "\n".join(module.lines[start - 1 : end])


def _split(text: str, limit: int) -> list[tuple[str, int, int]]:
    """Split on line boundaries. Returns (part_text, first_line_offset, last_line_offset), 0-based."""
    lines = text.split("\n")
    parts: list[tuple[str, int, int]] = []
    buffer: list[str] = []
    size = 0
    first = 0
    for index, line in enumerate(lines):
        if buffer and size + len(line) + 1 > limit:
            parts.append(("\n".join(buffer), first, index - 1))
            buffer, size, first = [], 0, index
        buffer.append(line)
        size += len(line) + 1
    if buffer:
        parts.append(("\n".join(buffer), first, len(lines) - 1))
    return parts


def _class_summary(module: ParsedModule, symbol: Symbol, methods: list[Symbol]) -> str:
    header = module.lines[symbol.start_line - 1] if symbol.start_line - 1 < len(module.lines) else symbol.signature
    pieces = [header.rstrip()]
    if symbol.docstring:
        pieces.append(f'    """{symbol.docstring[:800]}"""')
    for method in methods:
        pieces.append(f"    {method.signature}  # lines {method.start_line}-{method.end_line}")
    return "\n".join(pieces)


def chunk_module(
    module: ParsedModule, *, is_test: bool, max_chunk_chars: int, include_module_chunks: bool = False
) -> list[Chunk]:
    """Chunk one module.

    Module-summary chunks are off by default: the root cause of a bug is a function or
    method, and a short "module doc + names" chunk otherwise outranks the real code in
    both keyword and semantic retrieval.
    """
    chunks: list[Chunk] = []
    used_ids: set[str] = set()

    def unique(base: str, start: int) -> str:
        chunk_id = base if base not in used_ids else f"{base}@{start}"
        used_ids.add(chunk_id)
        return chunk_id

    names = [s.qualname for s in module.symbols if s.kind != "method"][:MODULE_SUMMARY_NAMES]
    if include_module_chunks and (module.docstring or names):
        summary = f'"""{module.docstring[:1200]}"""\n' if module.docstring else ""
        summary += "# defines: " + ", ".join(names) if names else ""
        chunks.append(
            Chunk(
                id=unique(f"{module.path}::<module>", 1),
                path=module.path,
                module=module.module_name,
                qualname="",
                kind="module",
                start_line=1,
                end_line=max(len(module.lines), 1),
                signature=module.module_name,
                docstring=module.docstring,
                text=summary.strip()[:max_chunk_chars],
                is_test=is_test,
            )
        )

    methods_by_class: dict[str, list[Symbol]] = {}
    for symbol in module.symbols:
        if symbol.kind == "method" and symbol.parent:
            methods_by_class.setdefault(symbol.parent, []).append(symbol)

    for symbol in module.symbols:
        if symbol.kind == "class":
            text = _class_summary(module, symbol, methods_by_class.get(symbol.qualname, []))[:max_chunk_chars]
            chunks.append(
                Chunk(
                    id=unique(f"{module.path}::{symbol.qualname}", symbol.start_line),
                    path=module.path,
                    module=module.module_name,
                    qualname=symbol.qualname,
                    kind="class",
                    start_line=symbol.start_line,
                    end_line=symbol.end_line,
                    signature=symbol.signature,
                    docstring=symbol.docstring,
                    text=text,
                    is_test=is_test,
                )
            )
            continue
        source = _slice(module, symbol.start_line, symbol.end_line)
        pieces = _split(source, max_chunk_chars) if len(source) > max_chunk_chars else [(source, 0, source.count("\n"))]
        base_id = unique(f"{module.path}::{symbol.qualname}", symbol.start_line)
        for number, (text, first, last) in enumerate(pieces, start=1):
            chunks.append(
                Chunk(
                    id=base_id if len(pieces) == 1 else f"{base_id}#p{number}",
                    path=module.path,
                    module=module.module_name,
                    qualname=symbol.qualname,
                    kind=symbol.kind,
                    start_line=symbol.start_line + first,
                    end_line=symbol.start_line + last,
                    signature=symbol.signature,
                    docstring=symbol.docstring,
                    text=text,
                    is_test=is_test,
                    part=number,
                    parts=len(pieces),
                )
            )
    return chunks
