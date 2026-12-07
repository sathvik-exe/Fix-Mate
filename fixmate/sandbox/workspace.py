"""Disposable git-worktree workspaces.

Every run edits and tests a private checkout, never the developer's repository:

    data/workspaces/<run_id>/repo      a detached ``git worktree`` at the base commit

What "preserve the original repository" means here, precisely:
  * The original working tree and its HEAD, branches and tags are never touched.
  * ``git worktree add`` DOES write a small registration record into the original's
    ``.git/worktrees/`` directory (git's own bookkeeping), and ``cleanup`` removes it again.
    New commit objects would also land in the shared object store; FixMate never commits.
  * ``repo_fingerprint`` proves the claim: HEAD, working-tree status and all refs are hashed
    before and after a run and compared.

Safety checks: run ids and git refs are validated before they reach a command line, the
workspace path must resolve inside the configured workspaces directory, a source repository
inside the workspaces directory is refused, and ``cleanup`` only deletes a directory after
re-checking that containment.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import stat
import subprocess
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from fixmate.errors import FixMateError
from fixmate.safety.paths import PathGuard

_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{3,63}$")
# `git worktree add/remove/prune` edit shared files in the source repository's .git directory;
# concurrent calls from parallel benchmark workers must not interleave.
_GIT_WORKTREE_LOCK = threading.RLock()
_REF = re.compile(r"^[0-9A-Za-z][0-9A-Za-z._/\-]{0,99}$")  # no leading '-', so never parsed as an option
GIT_TIMEOUT_S = 300


class WorkspaceError(FixMateError):
    """A workspace could not be created, inspected or removed safely."""


def _git(args: Sequence[str], cwd: Path, *, timeout: int = GIT_TIMEOUT_S) -> subprocess.CompletedProcess[str]:
    try:
        result = subprocess.run(
            ["git", *args], cwd=str(cwd), capture_output=True, text=True, timeout=timeout, check=False, errors="replace"
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise WorkspaceError(f"git {args[0]} could not run: {type(exc).__name__}") from exc
    return result


def _git_ok(args: Sequence[str], cwd: Path, *, timeout: int = GIT_TIMEOUT_S) -> str:
    result = _git(args, cwd, timeout=timeout)
    if result.returncode != 0:
        raise WorkspaceError(f"git {args[0]} failed: {result.stderr.strip()[:300] or 'no error output'}")
    return result.stdout


def validate_ref(ref: str) -> str:
    if not _REF.match(ref) or ".." in ref:
        raise WorkspaceError(f"Invalid git ref '{ref[:40]}'")
    return ref


def resolve_commit(repo: Path, ref: str) -> str:
    """Full 40-hex commit id for ``ref`` in ``repo``."""
    out = _git_ok(["rev-parse", "--verify", f"{validate_ref(ref)}^{{commit}}"], repo).strip()
    if not re.fullmatch(r"[0-9a-f]{40}", out):
        raise WorkspaceError(f"'{ref}' did not resolve to a commit")
    return out


@dataclass(frozen=True)
class Fingerprint:
    head: str
    status_digest: str
    refs_digest: str


def repo_fingerprint(repo: Path) -> Fingerprint:
    """Hash of HEAD, working-tree status and every ref. Equal fingerprints = nothing changed."""
    head = _git_ok(["rev-parse", "HEAD"], repo).strip()
    status = _git_ok(["status", "--porcelain=v1", "-z", "--untracked-files=all"], repo)
    refs = _git_ok(["for-each-ref", "--format=%(refname) %(objectname)"], repo)
    return Fingerprint(
        head,
        hashlib.sha256(status.encode("utf-8", "replace")).hexdigest(),
        hashlib.sha256(refs.encode("utf-8", "replace")).hexdigest(),
    )


@dataclass(frozen=True)
class Workspace:
    run_id: str
    path: Path  # the checked-out working tree
    source_repo: Path
    base_commit: str
    overlay_commit: str | None = None
    overlay_paths: tuple[str, ...] = ()


def _force_remove(function, path, _exc) -> None:  # noqa: ANN001
    """rmtree error hook: clear the read-only flag git sets on object files (Windows), retry."""
    try:
        os.chmod(path, stat.S_IWRITE)
        function(path)
    except OSError:
        pass


class WorkspaceManager:
    def __init__(self, workspaces_dir: Path) -> None:
        self._root = Path(workspaces_dir)
        self._root.mkdir(parents=True, exist_ok=True)
        self._real_root = os.path.realpath(self._root)

    @property
    def root(self) -> Path:
        return self._root

    def _inside_root(self, path: Path | str) -> bool:
        real = os.path.normcase(os.path.realpath(path))
        base = os.path.normcase(self._real_root)
        return real != base and real.startswith(base + os.sep)

    def create(
        self,
        source_repo: Path,
        base_ref: str,
        run_id: str,
        *,
        overlay_commit: str | None = None,
        overlay_paths: Sequence[str] = (),
    ) -> Workspace:
        """Create a detached worktree of ``source_repo`` at ``base_ref``.

        ``overlay_commit``/``overlay_paths`` copy those files from another commit into the
        workspace (used to bring a fix commit's NEW TESTS onto its buggy parent, so the
        failing test exists). Overlay paths must stay inside the workspace.
        """
        if not _RUN_ID.match(run_id):
            raise WorkspaceError("run id may contain only letters, digits, '_' and '-' (4 to 64 characters)")
        source = Path(source_repo).resolve()
        if not (source / ".git").exists():
            raise WorkspaceError(f"{source} is not a git repository")
        if self._inside_root(source):
            raise WorkspaceError("the source repository must not live inside the workspaces directory")
        base = resolve_commit(source, base_ref)
        overlay = resolve_commit(source, overlay_commit) if overlay_commit else None

        run_dir = self._root / run_id
        target = run_dir / "repo"
        if run_dir.exists():
            raise WorkspaceError(f"workspace '{run_id}' already exists")
        if not self._inside_root(target):
            raise WorkspaceError("workspace path escapes the workspaces directory")
        run_dir.mkdir(parents=True)
        try:
            with _GIT_WORKTREE_LOCK:
                _git_ok(["worktree", "add", "--detach", str(target), base], source)
            workspace = Workspace(run_id, target.resolve(), source, base, overlay, tuple(overlay_paths))
            if overlay and overlay_paths:
                self._apply_overlay(workspace, overlay, overlay_paths)
        except Exception:
            self._discard(source, target, run_dir)
            raise
        return workspace

    def _apply_overlay(self, workspace: Workspace, commit: str, paths: Sequence[str]) -> None:
        guard = PathGuard(workspace.path)
        checked: list[str] = []
        for rel in paths:
            decision = guard.check(rel, mode="read")
            if not decision.allowed:
                raise WorkspaceError(f"overlay path '{rel}' rejected: {decision.reason}")
            checked.append(rel.replace("\\", "/"))
        _git_ok(["checkout", commit, "--", *checked], workspace.path)

    def cleanup(self, workspace: Workspace) -> None:
        """Remove the worktree and its directory. Only ever deletes inside the workspaces dir."""
        run_dir = workspace.path.parent
        if run_dir.name != workspace.run_id or not self._inside_root(workspace.path):
            raise WorkspaceError("refusing to clean up a path outside the workspaces directory")
        self._discard(workspace.source_repo, workspace.path, run_dir)

    def _discard(self, source: Path, target: Path, run_dir: Path) -> None:
        if not (self._inside_root(target) and os.path.normcase(os.path.realpath(run_dir.parent)) == os.path.normcase(self._real_root)):
            raise WorkspaceError("refusing to delete a path outside the workspaces directory")
        with _GIT_WORKTREE_LOCK:
            if target.exists():
                _git(["worktree", "remove", "--force", str(target)], source)
            if run_dir.exists():
                shutil.rmtree(run_dir, onexc=_force_remove)
            _git(["worktree", "prune"], source)

    def list_workspaces(self) -> list[str]:
        return sorted(p.name for p in self._root.iterdir() if p.is_dir())
