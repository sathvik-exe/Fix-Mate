"""Unified diffs for human review."""

from __future__ import annotations

import difflib


def make_diff(path: str, before: str, after: str) -> str:
    """Unified diff (3 lines of context) between two versions of one file."""
    diff = difflib.unified_diff(
        before.splitlines(keepends=True),
        after.splitlines(keepends=True),
        fromfile=f"a/{path}",
        tofile=f"b/{path}",
        n=3,
    )
    return "".join(line if line.endswith("\n") else line + "\n" for line in diff)


def diff_stats(diff: str) -> tuple[int, int]:
    """(added, removed) line counts, ignoring the ---/+++ headers."""
    added = removed = 0
    for line in diff.splitlines():
        if line.startswith("+++") or line.startswith("---"):
            continue
        if line.startswith("+"):
            added += 1
        elif line.startswith("-"):
            removed += 1
    return added, removed
