"""Locate the "gold" root cause of a real bug fix.

Given the diff of the fix commit and the source file as it was BEFORE the fix, find which
function(s) or method(s) the fix changed. That set is the ground truth the benchmark scores
retrieval and diagnosis against. A change that touches no function body (module-level
constants, imports, class attributes) has no function-level gold and is excluded by the miner
rather than guessed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from fixmate.repo.ast_parser import Symbol, parse_python_source

_HUNK = re.compile(r"^@@ -(?P<a>\d+)(?:,(?P<b>\d+))? \+(?P<c>\d+)(?:,(?P<d>\d+))? @@")


@dataclass(frozen=True)
class GoldSymbol:
    path: str
    qualname: str
    kind: str

    def key(self) -> str:
        return f"{self.path}::{self.qualname}"


def changed_old_lines(diff_u0: str) -> list[tuple[int, int]]:
    """Line ranges (1-based, inclusive) of the OLD file touched by a ``git diff -U0`` text."""
    ranges: list[tuple[int, int]] = []
    for line in diff_u0.splitlines():
        match = _HUNK.match(line)
        if not match:
            continue
        start = int(match.group("a"))
        count = 1 if match.group("b") is None else int(match.group("b"))
        if count == 0:  # pure insertion after line `start`: it lands inside the symbol around it
            ranges.append((start, start + 1))
        else:
            ranges.append((start, start + count - 1))
    return ranges


def code_lines_changed(diff_text: str) -> int:
    """Added/removed lines that are real code (not blank, not comment-only)."""
    count = 0
    for line in diff_text.splitlines():
        if line.startswith(("+++", "---")) or not line.startswith(("+", "-")):
            continue
        body = line[1:].strip()
        if body and not body.startswith("#"):
            count += 1
    return count


def gold_symbols(parent_source: str, rel_path: str, ranges: list[tuple[int, int]]) -> list[GoldSymbol]:
    """Innermost function/method of the pre-fix file around each changed line."""
    module = parse_python_source(parent_source, rel_path)
    if module.error:
        return []
    callables: list[Symbol] = [s for s in module.symbols if s.kind in ("function", "method")]
    found: dict[str, GoldSymbol] = {}
    for start, end in ranges:
        for line in range(start, end + 1):
            covering = [s for s in callables if s.start_line <= line <= s.end_line]
            if covering:
                inner = min(covering, key=lambda s: s.end_line - s.start_line)
                found[inner.qualname] = GoldSymbol(rel_path, inner.qualname, inner.kind)
    return sorted(found.values(), key=lambda g: g.qualname)
