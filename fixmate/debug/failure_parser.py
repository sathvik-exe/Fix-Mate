"""Turn pytest output or a Python traceback into a structured ``FailureInfo``.

Regex is the primary parser because tracebacks are regular: it is exact, free and
deterministic. SIE Extract (``fixmate.sie.extract``) then adds identifiers that regex
cannot see inside free-form messages. Supported inputs:

  * classic tracebacks:  ``File "x.py", line 12, in func`` + code line,
  * pytest ``--tb=short`` / ``--tb=auto`` frames: ``pkg/x.py:12: in func`` + code line,
  * pytest ``E   ...`` error lines and ``FAILED path::test - Exc: message`` summaries.
"""

from __future__ import annotations

import re
from collections.abc import Collection
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

EXCERPT_CHARS = 4000

_PY_FRAME = re.compile(r'^\s*File "(?P<path>.+?)", line (?P<line>\d+), in (?P<fn>.+?)\s*$')
_PYTEST_FRAME = re.compile(
    r"^(?P<path>(?:[A-Za-z]:)?[^\s:][^:\n]*\.py):(?P<line>\d+): (?:in (?P<fn>.+?)|(?P<exc>\S.*))\s*$"
)
_E_LINE = re.compile(r"^E\s{1,3}(?P<text>.*)$")
_EXC_LINE = re.compile(
    r"^(?P<type>(?:[A-Za-z_][\w.]*)?(?:Error|Exception|Warning|Exit|Interrupt|Failed))(?::\s*(?P<msg>.*))?$"
)
_FAILED_LINE = re.compile(r"^(?:FAILED|ERROR)\s+(?P<id>\S+?\.py::\S+)(?:\s+-\s+(?P<rest>.*))?$")
_TEST_HEADER = re.compile(r"^_{3,}\s+(?P<name>\S.*?)\s+_{3,}$")
_NODE_ID = re.compile(r"(?P<id>[\w./\\-]+\.py::[\w\[\]:.,<>\-\"' ]+)")
_NOISE_PATH = re.compile(r"(site-packages|_pytest|pluggy|<frozen|\bpython3?\.\d+\b|\\lib\\python|/lib/python)", re.I)


@dataclass(frozen=True)
class Frame:
    path: str
    lineno: int
    function: str
    code: str = ""
    in_repo: bool = False


@dataclass
class FailureInfo:
    test_id: str | None
    exception_type: str | None
    message: str
    frames: list[Frame]
    assertion_lines: list[str]
    excerpt: str
    category: str | None = None
    entities: list[dict[str, object]] = field(default_factory=list)

    @property
    def repo_frames(self) -> list[Frame]:
        return [f for f in self.frames if f.in_repo]

    def summary(self, *, max_frames: int = 6) -> str:
        lines = []
        if self.test_id:
            lines.append(f"Failing test: {self.test_id}")
        error = self.exception_type or "unknown error"
        lines.append(f"Error: {error}: {self.message}".rstrip(": "))
        for extra in self.assertion_lines[:4]:
            lines.append(f"  {extra}")
        frames = self.repo_frames or self.frames
        if frames:
            lines.append("Call chain (outermost first):")
            for frame in frames[-max_frames:]:
                code = f"  {frame.code}" if frame.code else ""
                lines.append(f"  {frame.path}:{frame.lineno} in {frame.function}{code}")
        return "\n".join(lines)


def _normalise_path(raw: str, repo_root: Path | None, known_files: Collection[str] | None) -> tuple[str, bool]:
    text = raw.replace("\\", "/")
    if repo_root is not None:
        root = repo_root.resolve().as_posix().rstrip("/") + "/"
        if text.lower().startswith(root.lower()):
            text = text[len(root) :]
    if known_files is not None:
        if text in known_files:
            return text, True
        parts = PurePosixPath(text).parts
        for start in range(len(parts)):  # longest suffix that is a repository file
            candidate = "/".join(parts[start:])
            if candidate in known_files:
                return candidate, True
        return text, False
    return text, not _NOISE_PATH.search(raw) and not PurePosixPath(text).is_absolute()


def parse_failure_text(
    text: str,
    *,
    repo_root: Path | None = None,
    known_files: Collection[str] | None = None,
) -> FailureInfo:
    """Parse pytest output or a traceback. Unrecognised text yields a FailureInfo with the raw excerpt."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")

    test_id: str | None = None
    for line in lines:
        match = _FAILED_LINE.match(line.strip())
        if match:
            test_id = match.group("id")
            break
    if test_id is None:
        for line in lines:
            match = _TEST_HEADER.match(line.strip())
            if match and not match.group("name").startswith(("ERROR", "FAILURES")):
                test_id = match.group("name")
                break
    if test_id is None:
        match = _NODE_ID.search(text)
        test_id = match.group("id").strip() if match else None

    frames: list[Frame] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        py = _PY_FRAME.match(line)
        pytest_frame = None if py else _PYTEST_FRAME.match(line)
        if py or (pytest_frame and pytest_frame.group("fn")):
            match = py or pytest_frame
            assert match is not None
            code = ""
            if index + 1 < len(lines):
                following = lines[index + 1]
                if following.startswith(("    ", "\t")) and not _E_LINE.match(following):
                    code = following.strip()
            path, in_repo = _normalise_path(match.group("path"), repo_root, known_files)
            frames.append(Frame(path, int(match.group("line")), match.group("fn").strip(), code, in_repo))
        index += 1

    e_lines = [m.group("text").rstrip() for m in (_E_LINE.match(line) for line in lines) if m]
    exception_type: str | None = None
    message = ""
    assertion_lines: list[str] = []
    if e_lines:
        first = e_lines[0]
        match = _EXC_LINE.match(first.strip())
        if match:
            exception_type, message = match.group("type"), (match.group("msg") or "")
            assertion_lines = [e.strip() for e in e_lines[1:6] if e.strip()]
        else:
            message = first.strip()
            assertion_lines = [e.strip() for e in e_lines[1:6] if e.strip()]
            if first.lstrip().startswith("assert"):
                exception_type = "AssertionError"
    if exception_type is None:
        for line in reversed(lines):  # classic traceback: the last "SomeError: msg" line
            match = _EXC_LINE.match(line.strip())
            if match:
                exception_type, message = match.group("type"), (match.group("msg") or "")
                break
    if exception_type is None:
        for line in lines:
            failed = _FAILED_LINE.match(line.strip())
            if failed and failed.group("rest"):
                match = _EXC_LINE.match(failed.group("rest").strip())
                if match:
                    exception_type, message = match.group("type"), match.group("msg") or ""
                    break

    return FailureInfo(
        test_id=test_id,
        exception_type=exception_type,
        message=message.strip(),
        frames=frames,
        assertion_lines=assertion_lines,
        excerpt=text.strip()[-EXCERPT_CHARS:],
    )
