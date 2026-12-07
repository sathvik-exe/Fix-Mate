"""Build retrieval queries from a parsed failure.

Every arm starts from the same ``FailureInfo``. The keyword baseline gets the regex-parsed
information only; the SIE arms may additionally use the entities and failure category that
SIE Extract produced (``include_entities=True``). That difference is deliberate and is what
the evaluation measures.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from fixmate.debug.failure_parser import FailureInfo

MAX_SEMANTIC_CHARS = 2400
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_CAMEL = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+")
STOPWORDS = frozenset(
    {
        "self", "cls", "def", "return", "import", "from", "class", "none", "true", "false", "and", "or", "not",
        "the", "is", "in", "of", "to", "for", "if", "else", "elif", "with", "as", "it", "an", "be", "this",
        "that", "on", "at", "by", "lambda", "pass", "raise", "try", "except", "assert", "py", "line", "file",
        "test", "tests", "error", "exception", "traceback", "call", "last", "most", "recent",
    }
)


def tokenize_identifiers(text: str) -> list[str]:
    """Split code/text into lowercase tokens: whole identifiers plus their snake/camel parts."""
    tokens: list[str] = []
    for ident in _IDENT.findall(text):
        lowered = ident.lower()
        pieces = [p.lower() for part in ident.split("_") for p in _CAMEL.findall(part)]
        if len(pieces) > 1:
            tokens.append(lowered)
        tokens.extend(pieces if pieces else [lowered])
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]


@dataclass(frozen=True)
class RetrievalQuery:
    semantic_text: str
    keyword_text: str


def build_query(info: FailureInfo, *, include_entities: bool) -> RetrievalQuery:
    base = info.summary()
    extras = []
    if include_entities:
        if info.category:
            extras.append(f"Failure kind: {info.category}")
        names = [str(e["text"]) for e in info.entities]
        if names:
            extras.append("Names mentioned: " + ", ".join(names))
    semantic = "\n".join([base, *extras])[:MAX_SEMANTIC_CHARS]
    return RetrievalQuery(semantic_text=semantic, keyword_text=semantic)
