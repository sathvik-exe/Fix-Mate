"""Search/replace edits: validate against the real files, then build a reviewable diff.

Why edits and not LLM-written unified diffs: models routinely produce diffs with wrong line
numbers or context. A search/replace edit is checked mechanically: ``old`` must occur
EXACTLY ONCE in the file's current text, so a hallucinated or ambiguous edit is rejected
before anything is written. Only after validation do we generate the diff with ``difflib``.

``plan_edits`` is read-only (a dry run). ``write_plan`` is the only function that writes,
it re-checks every path with the PathGuard in write mode, and the orchestrator calls it only
after human approval.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from fixmate.repair.diffing import diff_stats, make_diff
from fixmate.safety.paths import PathGuard


@dataclass(frozen=True)
class Edit:
    path: str
    old: str
    new: str


@dataclass(frozen=True)
class PatchLimits:
    max_files: int = 3
    max_changed_lines: int = 40  # added + removed lines in the diff


@dataclass
class FilePlan:
    path: str
    before: str
    after: str
    newline: str  # "\n" or "\r\n", preserved on write
    diff: str


@dataclass
class PatchPlan:
    files: list[FilePlan] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.files) and not self.errors

    @property
    def diff(self) -> str:
        return "".join(f.diff for f in self.files)

    @property
    def stats(self) -> tuple[int, int]:
        return diff_stats(self.diff)


def read_normalised(path: Path) -> tuple[str, str]:
    """Read a text file; return (text with \\n newlines, original newline style)."""
    raw = path.read_bytes().decode("utf-8", errors="replace")
    newline = "\r\n" if "\r\n" in raw else "\n"
    return raw.replace("\r\n", "\n"), newline


def _normalise_snippet(text: str) -> str:
    return text.replace("\r\n", "\n")


def apply_edit(text: str, edit: Edit) -> tuple[str | None, str | None]:
    """Apply one edit to ``text``. Returns (new_text, None) or (None, error)."""
    old, new = _normalise_snippet(edit.old), _normalise_snippet(edit.new)
    if not old.strip():
        return None, f"{edit.path}: 'old' text is empty"
    if old == new:
        return None, f"{edit.path}: 'old' and 'new' are identical"
    count = text.count(old)
    if count > 1:
        return None, f"{edit.path}: 'old' text appears {count} times; include more surrounding lines to make it unique"
    if count == 1:
        return text.replace(old, new, 1), None
    # No exact match. Try a whole-line match that tolerates only the differences models really make:
    # trailing whitespace, leading/trailing blank lines, and a UNIFORM indentation shift. The match must
    # still be unique; the replacement is re-indented by the same shift. Content is never fuzzy-matched.
    replaced, error = _line_match_replace(text, old, new)
    if replaced is not None:
        return replaced, None
    return None, f"{edit.path}: {error}"


def _indent(line: str) -> str:
    return line[: len(line) - len(line.lstrip(" \t"))]


def _line_match_replace(text: str, old: str, new: str) -> tuple[str | None, str]:
    file_lines = text.split("\n")
    old_lines = old.split("\n")
    while old_lines and not old_lines[0].strip():
        old_lines.pop(0)
    while old_lines and not old_lines[-1].strip():
        old_lines.pop()
    if not old_lines:
        return None, "'old' text is empty"
    old_stripped = [line.rstrip() for line in old_lines]
    first_content = next(line for line in old_stripped if line.strip())
    matches: list[tuple[int, str, str]] = []  # (start index, indent added, indent removed)
    for start in range(len(file_lines) - len(old_lines) + 1):
        window = [line.rstrip() for line in file_lines[start : start + len(old_lines)]]
        anchor = window[old_stripped.index(first_content)]
        file_indent, old_indent = _indent(anchor), _indent(first_content)
        if file_indent.endswith(old_indent):
            add, remove = file_indent[: len(file_indent) - len(old_indent)], ""
        elif old_indent.endswith(file_indent):
            add, remove = "", old_indent[: len(old_indent) - len(file_indent)]
        else:
            continue
        ok = True
        for have, want in zip(window, old_stripped):
            if not want.strip():
                ok = not have.strip()
            elif remove:
                ok = want.startswith(remove) and have == want[len(remove):]
            else:
                ok = have == add + want
            if not ok:
                break
        if ok:
            matches.append((start, add, remove))
    if not matches:
        return None, "'old' text was not found (even ignoring trailing whitespace and indentation shift); copy it exactly from the provided source"
    if len(matches) > 1:
        return None, f"'old' text matches {len(matches)} places; include more surrounding lines to make it unique"
    start, add, remove = matches[0]
    new_lines = new.split("\n")
    while new_lines and not new_lines[0].strip():
        new_lines.pop(0)
    while new_lines and not new_lines[-1].strip():
        new_lines.pop()
    shifted = []
    for line in new_lines:
        if not line.strip():
            shifted.append("")
        elif remove and line.startswith(remove):
            shifted.append(line[len(remove):])
        else:
            shifted.append(add + line)
    result = file_lines[:start] + shifted + file_lines[start + len(old_lines):]
    return "\n".join(result), ""


def plan_edits(
    root: Path,
    edits: Sequence[Edit],
    guard: PathGuard | None = None,
    limits: PatchLimits = PatchLimits(),
) -> PatchPlan:
    """Dry-run ``edits`` against files under ``root``. Never writes."""
    plan = PatchPlan()
    root = Path(root)
    if not edits:
        plan.errors.append("no edits were proposed")
        return plan
    guard = guard or PathGuard(root)
    grouped: dict[str, list[Edit]] = {}
    for edit in edits:
        grouped.setdefault(edit.path.replace("\\", "/"), []).append(edit)
    if len(grouped) > limits.max_files:
        plan.errors.append(f"patch touches {len(grouped)} files; the limit is {limits.max_files}")
        return plan

    for rel_path, file_edits in grouped.items():
        decision = guard.check(rel_path, mode="write")
        if not decision.allowed or decision.path is None:
            plan.errors.append(f"{rel_path}: not editable ({decision.reason})")
            continue
        if not decision.path.is_file():
            plan.errors.append(f"{rel_path}: file does not exist")
            continue
        before, newline = read_normalised(decision.path)
        after = before
        failed = False
        for edit in file_edits:
            updated, error = apply_edit(after, edit)
            if error or updated is None:
                plan.errors.append(error or f"{rel_path}: edit could not be applied")
                failed = True
                break
            after = updated
        if failed:
            continue
        plan.files.append(FilePlan(rel_path, before, after, newline, make_diff(rel_path, before, after)))

    if plan.ok:
        added, removed = plan.stats
        if added + removed > limits.max_changed_lines:
            plan.errors.append(
                f"patch changes {added + removed} lines; the limit is {limits.max_changed_lines}. "
                "Make a smaller, more targeted change."
            )
    return plan


def revert_plan(root: Path, plan: PatchPlan, guard: PathGuard | None = None) -> list[Path]:
    """Restore every file in ``plan`` to its pre-patch text (used after a failed verification)."""
    reverted: list[Path] = []
    root = Path(root)
    guard = guard or PathGuard(root)
    for file_plan in plan.files:
        target = guard.require(file_plan.path, mode="write")
        data = file_plan.before.replace("\n", file_plan.newline).encode("utf-8")
        tmp = target.with_name(f".{target.name}.fixmate.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, target)
        reverted.append(target)
    return reverted


def write_plan(root: Path, plan: PatchPlan, guard: PathGuard | None = None) -> list[Path]:
    """Write a validated plan to disk (call only after approval). Re-checks every path."""
    if not plan.ok:
        raise ValueError("cannot write a plan that has errors or no files")
    root = Path(root)
    guard = guard or PathGuard(root)
    written: list[Path] = []
    for file_plan in plan.files:
        target = guard.require(file_plan.path, mode="write")
        data = file_plan.after.replace("\n", file_plan.newline).encode("utf-8")
        tmp = target.with_name(f".{target.name}.fixmate.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, target)
        written.append(target)
    return written
