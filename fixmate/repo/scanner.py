"""Repository scanning and Track 2 qualification.

Track 2 requires "a repository of 50,000+ lines". ``scan_repository`` measures the
repository honestly: physical lines and code lines (non-blank, non-comment) in
tracked-style Python files, split into source and test code. ``qualify`` compares the
physical Python line count to the configured threshold. Nothing here estimates.
"""

from __future__ import annotations

import os
import re
import subprocess
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from fixmate.errors import FixMateError

_TEST_DIR_NAMES = frozenset({"tests", "test", "testing"})
_TEST_FILE = re.compile(r"(^test_.*\.py$)|(.*_test\.py$)|(^conftest\.py$)")
_SAFE_REPO_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


class RepoError(FixMateError):
    """Repository cannot be found, cloned or scanned."""


def is_test_path(rel_posix: str) -> bool:
    """True for files under tests/ directories or named test_*.py / *_test.py / conftest.py."""
    path = PurePosixPath(rel_posix)
    if any(part.lower() in _TEST_DIR_NAMES for part in path.parts[:-1]):
        return True
    return bool(_TEST_FILE.match(path.name))


def iter_python_files(root: Path, ignore_dirs: Sequence[str]) -> Iterator[Path]:
    """Yield .py files under ``root`` (sorted for determinism), skipping ignored directories."""
    ignored = {d.lower() for d in ignore_dirs}
    for current, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d.lower() not in ignored and not d.endswith(".egg-info"))
        for name in sorted(files):
            if name.endswith(".py"):
                yield Path(current) / name


def _count_lines(path: Path) -> tuple[int, int]:
    """(physical lines, code lines). Code lines exclude blanks and ``#`` comment-only lines."""
    physical = code = 0
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                physical += 1
                stripped = line.strip()
                if stripped and not stripped.startswith("#"):
                    code += 1
    except OSError:
        return 0, 0
    return physical, code


@dataclass(frozen=True)
class RepoScan:
    root: Path
    python_files: int
    python_lines: int
    python_code_lines: int
    source_files: int
    source_lines: int
    test_files: int
    test_lines: int
    head_commit: str | None
    files: tuple[str, ...] = field(default=(), repr=False)  # repo-relative posix paths

    def as_dict(self) -> dict[str, object]:
        return {
            "root": str(self.root),
            "python_files": self.python_files,
            "python_lines": self.python_lines,
            "python_code_lines": self.python_code_lines,
            "source_files": self.source_files,
            "source_lines": self.source_lines,
            "test_files": self.test_files,
            "test_lines": self.test_lines,
            "head_commit": self.head_commit,
        }


@dataclass(frozen=True)
class Qualification:
    ok: bool
    python_lines: int
    required: int
    reason: str


def git_head(root: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=30, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    sha = out.stdout.strip()
    return sha if out.returncode == 0 and re.fullmatch(r"[0-9a-f]{40}", sha) else None


def scan_repository(root: Path, ignore_dirs: Sequence[str]) -> RepoScan:
    root = Path(root).resolve()
    if not root.is_dir():
        raise RepoError(f"Repository path does not exist: {root}")
    files: list[str] = []
    totals = {"phys": 0, "code": 0, "src_files": 0, "src_lines": 0, "test_files": 0, "test_lines": 0}
    for path in iter_python_files(root, ignore_dirs):
        rel = path.relative_to(root).as_posix()
        physical, code = _count_lines(path)
        files.append(rel)
        totals["phys"] += physical
        totals["code"] += code
        if is_test_path(rel):
            totals["test_files"] += 1
            totals["test_lines"] += physical
        else:
            totals["src_files"] += 1
            totals["src_lines"] += physical
    return RepoScan(
        root=root,
        python_files=len(files),
        python_lines=totals["phys"],
        python_code_lines=totals["code"],
        source_files=totals["src_files"],
        source_lines=totals["src_lines"],
        test_files=totals["test_files"],
        test_lines=totals["test_lines"],
        head_commit=git_head(root),
        files=tuple(files),
    )


def qualify(scan: RepoScan, minimum_python_lines: int) -> Qualification:
    ok = scan.python_lines >= minimum_python_lines
    reason = (
        f"{scan.python_lines} Python lines >= {minimum_python_lines}"
        if ok
        else f"only {scan.python_lines} Python lines; Track 2 needs at least {minimum_python_lines}"
    )
    return Qualification(ok, scan.python_lines, minimum_python_lines, reason)


def validate_repo_name(name: str) -> str:
    if not _SAFE_REPO_NAME.match(name):
        raise RepoError("Repository name may only contain letters, digits, '.', '_' and '-'")
    return name


def clone_repository(url: str, destination: Path, *, timeout_s: int = 1800) -> None:
    """``git clone`` a public repository into ``destination`` (must not exist)."""
    if not re.match(r"^(https://|git@)[\w.\-@:/]+$", url):
        raise RepoError("Clone URL must be an https:// or git@ URL")
    destination = Path(destination)
    if destination.exists():
        raise RepoError(f"Destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        result = subprocess.run(
            ["git", "clone", url, str(destination)], capture_output=True, text=True, timeout=timeout_s, check=False
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RepoError(f"git clone failed: {type(exc).__name__}") from exc
    if result.returncode != 0:
        raise RepoError(f"git clone failed: {result.stderr.strip()[:300]}")
