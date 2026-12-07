from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from fixmate.sandbox.workspace import (
    Workspace,
    WorkspaceError,
    WorkspaceManager,
    repo_fingerprint,
    resolve_commit,
    validate_ref,
)
from tests.conftest import git


@pytest.fixture
def manager(tmp_path: Path) -> WorkspaceManager:
    return WorkspaceManager(tmp_path / "ws")


def _worktrees(repo: Path) -> list[str]:
    return [line for line in git(repo, "worktree", "list", "--porcelain").splitlines() if line.startswith("worktree ")]


def test_create_checks_out_the_base_commit_in_a_detached_worktree(manager, git_repo):
    head = git(git_repo, "rev-parse", "HEAD")
    ws = manager.create(git_repo, "HEAD", "run-0001")
    assert ws.base_commit == head and ws.path == (manager.root / "run-0001" / "repo").resolve()
    assert (ws.path / "pkg" / "util.py").read_text(encoding="utf-8") == (git_repo / "pkg" / "util.py").read_text(encoding="utf-8")
    assert git(ws.path, "rev-parse", "HEAD") == head
    assert git(ws.path, "branch", "--show-current") == ""  # detached: no branch is created in the original
    assert len(_worktrees(git_repo)) == 2


def test_editing_the_workspace_never_touches_the_original(manager, git_repo):
    before = repo_fingerprint(git_repo)
    original = (git_repo / "pkg" / "util.py").read_bytes()
    ws = manager.create(git_repo, "HEAD", "run-0002")
    (ws.path / "pkg" / "util.py").write_text("# changed in the workspace\n", encoding="utf-8")
    (ws.path / "new_file.py").write_text("x = 1\n", encoding="utf-8")
    assert (git_repo / "pkg" / "util.py").read_bytes() == original
    assert not (git_repo / "new_file.py").exists()
    assert repo_fingerprint(git_repo) == before
    manager.cleanup(ws)
    assert repo_fingerprint(git_repo) == before


def test_cleanup_removes_the_directory_and_the_worktree_registration(manager, git_repo):
    ws = manager.create(git_repo, "HEAD", "run-0003")
    (ws.path / "pkg" / "util.py").write_text("changed\n", encoding="utf-8")  # dirty: cleanup must still work
    manager.cleanup(ws)
    assert not ws.path.exists() and not (manager.root / "run-0003").exists()
    assert len(_worktrees(git_repo)) == 1
    assert manager.list_workspaces() == []


def test_cleanup_handles_read_only_files(manager, git_repo):
    import os
    import stat

    ws = manager.create(git_repo, "HEAD", "run-0004")
    os.chmod(ws.path / "pkg" / "util.py", stat.S_IREAD)
    manager.cleanup(ws)
    assert not (manager.root / "run-0004").exists()


def test_overlay_brings_new_tests_onto_the_buggy_parent(manager, git_repo):
    parent = git(git_repo, "rev-parse", "HEAD")
    (git_repo / "pkg" / "tests" / "test_util.py").write_text("# test changed in the fix commit\n", encoding="utf-8")
    (git_repo / "pkg" / "util.py").write_text("# source changed in the fix commit\n", encoding="utf-8")
    git(git_repo, "commit", "-qam", "fix")
    fix = git(git_repo, "rev-parse", "HEAD")
    ws = manager.create(git_repo, parent, "run-0005", overlay_commit=fix, overlay_paths=["pkg/tests/test_util.py"])
    assert ws.overlay_commit == fix
    assert (ws.path / "pkg" / "tests" / "test_util.py").read_text(encoding="utf-8").startswith("# test changed")
    assert "clamp" in (ws.path / "pkg" / "util.py").read_text(encoding="utf-8")  # source stays at the buggy parent


@pytest.mark.parametrize("run_id", ["", "ab", "../escape", "a b c d", "-lead-dash", "x" * 80, "a/b/c/d"])
def test_invalid_run_ids_are_rejected(manager, git_repo, run_id):
    with pytest.raises(WorkspaceError):
        manager.create(git_repo, "HEAD", run_id)


@pytest.mark.parametrize("ref", ["--output=evil", "-x", "a..b", "", "a b", "x;rm", "$(whoami)"])
def test_invalid_refs_never_reach_git(ref):
    with pytest.raises(WorkspaceError):
        validate_ref(ref)


def test_unknown_ref_is_a_clean_error(manager, git_repo):
    with pytest.raises(WorkspaceError):
        manager.create(git_repo, "no-such-branch", "run-0006")
    assert manager.list_workspaces() == []


def test_source_must_be_a_git_repo_outside_the_workspaces_dir(manager, tmp_path, git_repo):
    plain = tmp_path / "plain"
    plain.mkdir()
    with pytest.raises(WorkspaceError, match="not a git repository"):
        manager.create(plain, "HEAD", "run-0007")
    ws = manager.create(git_repo, "HEAD", "run-0008")
    with pytest.raises(WorkspaceError, match="must not live inside"):
        manager.create(ws.path, "HEAD", "run-0009")  # a workspace cannot be a source for another


def test_duplicate_run_id_is_refused(manager, git_repo):
    manager.create(git_repo, "HEAD", "run-0010")
    with pytest.raises(WorkspaceError, match="already exists"):
        manager.create(git_repo, "HEAD", "run-0010")


def test_bad_overlay_path_cleans_up_the_half_built_workspace(manager, git_repo):
    with pytest.raises(WorkspaceError, match="overlay path"):
        manager.create(git_repo, "HEAD", "run-0011", overlay_commit="HEAD", overlay_paths=["../outside.py"])
    assert manager.list_workspaces() == [] and len(_worktrees(git_repo)) == 1


def test_overlay_cannot_reach_secrets_or_git_internals(manager, git_repo):
    for bad in (".env", ".git/config"):
        with pytest.raises(WorkspaceError):
            manager.create(git_repo, "HEAD", "run-0012", overlay_commit="HEAD", overlay_paths=[bad])
    assert manager.list_workspaces() == []


def test_cleanup_refuses_paths_outside_the_workspaces_dir(manager, tmp_path, git_repo):
    victim = tmp_path / "precious"
    victim.mkdir()
    (victim / "data.txt").write_text("keep me", encoding="utf-8")
    fake = Workspace("run-0013", victim, git_repo, "x" * 40)
    with pytest.raises(WorkspaceError, match="refusing"):
        manager.cleanup(fake)
    assert (victim / "data.txt").read_text(encoding="utf-8") == "keep me"
    sneaky = Workspace("run-0014", manager.root / "run-0014" / ".." / ".." / "precious", git_repo, "x" * 40)
    with pytest.raises(WorkspaceError):
        manager.cleanup(sneaky)
    assert (victim / "data.txt").exists()


def test_resolve_commit_returns_full_sha(git_repo):
    assert resolve_commit(git_repo, "HEAD") == git(git_repo, "rev-parse", "HEAD")
    assert resolve_commit(git_repo, "main") == git(git_repo, "rev-parse", "HEAD")
    with pytest.raises(WorkspaceError):
        resolve_commit(git_repo, "nonexistent")


def test_fingerprint_detects_edits_untracked_files_and_new_refs(git_repo):
    base = repo_fingerprint(git_repo)
    (git_repo / "untracked.txt").write_text("x", encoding="utf-8")
    after_untracked = repo_fingerprint(git_repo)
    assert after_untracked != base and after_untracked.head == base.head
    (git_repo / "untracked.txt").unlink()
    assert repo_fingerprint(git_repo) == base
    git(git_repo, "branch", "side")
    assert repo_fingerprint(git_repo).refs_digest != base.refs_digest
    git(git_repo, "branch", "-D", "side")
    (git_repo / "pkg" / "util.py").write_text("changed", encoding="utf-8")
    assert repo_fingerprint(git_repo).status_digest != base.status_digest


def test_git_failures_do_not_leak_a_traceback(manager, tmp_path):
    broken = tmp_path / "broken"
    (broken / ".git").mkdir(parents=True)
    with pytest.raises(WorkspaceError):
        manager.create(broken, "HEAD", "run-0015")
    assert isinstance(subprocess.run(["git", "--version"], capture_output=True).returncode, int)
