"""Filesystem access guard.

Every path an agent tool wants to read or write is checked here. The guard:

  * resolves the path (following symlinks/junctions) and requires the result to stay
    inside the sandbox root, which defeats ``..`` traversal and symlink escapes,
  * denies sensitive names anywhere in the path (``.git``, ``.env``, ``.venv``, SSH/cloud
    credential folders),
  * rejects Windows tricks: alternate data streams (``file.py:stream``), device names
    (``CON``, ``NUL`` ...), UNC / extended-length prefixes, trailing dots and spaces,
  * for WRITES, additionally refuses test files, CI configuration and dependency
    manifests (the classic way an agent "fixes" a failing test is by editing the test),
    and refuses to write through any symlink.

``extra_writable_globs`` lets the orchestrator open one narrow area for generated
reproduction tests without relaxing any other rule.
"""

from __future__ import annotations

import fnmatch
import os
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal

from fixmate.errors import PathViolation

Mode = Literal["read", "write"]

DENIED_NAMES = frozenset(
    {".git", ".env", ".venv", "venv", ".ssh", ".aws", ".gnupg", ".kube", ".docker"}
)
# `.env.example` and friends carry no secrets and stay readable.
ENV_ALLOWED_SUFFIXES = (".env.example", ".env.sample", ".env.template")

PROTECTED_DIR_NAMES = frozenset({"tests", "test", ".github", ".circleci", ".gitlab"})
PROTECTED_FILE_PATTERNS = (
    "test_*.py",
    "*_test.py",
    "conftest.py",
    "pytest.ini",
    "tox.ini",
    "noxfile.py",
    "setup.py",
    "setup.cfg",
    "pyproject.toml",
    "requirements*.txt",
    "constraints*.txt",
    "pipfile*",
    "poetry.lock",
    "*.lock",
    "manifest.in",
    "makefile",
    "dockerfile*",
    "docker-compose*",
    ".pre-commit-config.yaml",
    ".gitlab-ci.yml",
    "azure-pipelines.yml",
    "jenkinsfile",
    ".gitignore",
    ".gitattributes",
)

_RESERVED_DEVICE_NAMES = frozenset(
    {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}
)
_DRIVE_PREFIX = re.compile(r"^[A-Za-z]:")
MAX_PATH_CHARS = 4096


@dataclass(frozen=True)
class PathDecision:
    allowed: bool
    rule: str
    reason: str
    path: Path | None = None


def _deny(rule: str, reason: str) -> PathDecision:
    return PathDecision(False, rule, reason, None)


def _within(child: str, parent: str) -> bool:
    child_n, parent_n = os.path.normcase(child), os.path.normcase(parent)
    try:
        return os.path.commonpath([child_n, parent_n]) == parent_n
    except ValueError:  # different drives
        return False


def _matches_any(relative_posix: str, patterns: tuple[str, ...]) -> bool:
    name = PurePosixPath(relative_posix).name.lower()
    rel = relative_posix.lower()
    for pattern in patterns:
        pattern = pattern.lower()
        target = rel if "/" in pattern else name
        if fnmatch.fnmatchcase(target, pattern):
            return True
    return False


class PathGuard:
    def __init__(
        self,
        root: Path | str,
        *,
        extra_denied_names: tuple[str, ...] = (),
        extra_protected_patterns: tuple[str, ...] = (),
        extra_writable_globs: tuple[str, ...] = (),
    ) -> None:
        self.root = os.path.realpath(root)
        self._denied_names = DENIED_NAMES | {n.lower() for n in extra_denied_names}
        self._protected_patterns = PROTECTED_FILE_PATTERNS + tuple(extra_protected_patterns)
        self._writable_globs = tuple(extra_writable_globs)

    # ------------------------------------------------------------------ checks

    def check(self, path: str | os.PathLike[str], *, mode: Mode = "read") -> PathDecision:
        try:
            raw = os.fspath(path)
        except TypeError:
            return _deny("path-type", "path must be a string or path-like object")
        if not isinstance(raw, str):
            return _deny("path-type", "bytes paths are not accepted")
        if not raw.strip():
            return _deny("path-empty", "empty path")
        if "\x00" in raw:
            return _deny("path-nul", "path contains a NUL character")
        if len(raw) > MAX_PATH_CHARS:
            return _deny("path-length", "path is too long")

        normalised = raw.replace("\\", "/")
        if normalised.startswith("//") or normalised.startswith("/?/") or normalised.startswith("/./"):
            return _deny("path-unc", "UNC or extended-length paths are not allowed")

        without_drive = _DRIVE_PREFIX.sub("", raw, count=1)
        if ":" in without_drive:
            return _deny("path-stream", "colon in path (alternate data stream) is not allowed")

        for part in (p for p in normalised.split("/") if p not in ("", ".", "..")):
            stem = part.split(".", 1)[0].lower()
            if stem in _RESERVED_DEVICE_NAMES:
                return _deny("path-device", f"reserved device name '{part}'")
            if part != part.rstrip(" .") or part != part.strip():
                return _deny("path-trailing", f"component '{part}' ends with a dot or space")

        candidate = raw if os.path.isabs(raw) else os.path.join(self.root, raw)
        resolved = os.path.realpath(candidate)
        if not _within(resolved, self.root):
            return _deny("path-outside-root", "path resolves outside the sandbox root")

        relative = os.path.relpath(resolved, self.root)
        parts = [] if relative == "." else relative.replace("\\", "/").split("/")
        for part in parts:
            lowered = part.lower()
            if lowered in self._denied_names:
                return _deny("path-denied-name", f"access to '{part}' is not allowed")
            if lowered.startswith(".env") and not lowered.endswith(ENV_ALLOWED_SUFFIXES):
                return _deny("path-denied-name", f"access to '{part}' is not allowed")

        if mode == "write":
            write_denial = self._check_write(candidate, resolved, parts)
            if write_denial is not None:
                return write_denial
        return PathDecision(True, "path-ok", "inside sandbox root", Path(resolved))

    def _check_write(self, candidate: str, resolved: str, parts: list[str]) -> PathDecision | None:
        if not parts:
            return _deny("write-root", "cannot write to the sandbox root itself")
        # Refuse to write through any symlink or junction, even one that stays inside the root.
        lexical = os.path.abspath(candidate)
        if os.path.normcase(lexical) != os.path.normcase(resolved):
            return _deny("write-via-link", "write path passes through a symlink or junction")
        relative_posix = "/".join(parts)
        if _matches_any(relative_posix, self._writable_globs):
            return None
        if any(part.lower() in PROTECTED_DIR_NAMES for part in parts[:-1]) or parts[-1].lower() in PROTECTED_DIR_NAMES:
            return _deny("write-protected", "tests and CI configuration are read-only")
        if _matches_any(relative_posix, self._protected_patterns):
            return _deny("write-protected", "test files, CI and dependency files are read-only")
        return None

    # ------------------------------------------------------------- convenience

    def require(self, path: str | os.PathLike[str], *, mode: Mode = "read") -> Path:
        """Return the resolved path or raise ``PathViolation``."""
        decision = self.check(path, mode=mode)
        if not decision.allowed or decision.path is None:
            raise PathViolation(decision.reason, rule=decision.rule)
        return decision.path
