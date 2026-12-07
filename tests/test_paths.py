from __future__ import annotations

import os
from pathlib import Path

import pytest

from fixmate.errors import PathViolation
from fixmate.safety.paths import PathGuard


@pytest.fixture
def root(tmp_path: Path) -> Path:
    project = tmp_path / "project"
    (project / "pkg").mkdir(parents=True)
    (project / "pkg" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (project / "tests").mkdir()
    return project


@pytest.fixture
def guard(root: Path) -> PathGuard:
    return PathGuard(root)


def test_reading_inside_root_is_allowed(guard: PathGuard, root: Path):
    decision = guard.check("pkg/mod.py")
    assert decision.allowed
    assert decision.path == Path(os.path.realpath(root / "pkg" / "mod.py"))


def test_absolute_path_inside_root_is_allowed(guard: PathGuard, root: Path):
    assert guard.check(str(root / "pkg" / "mod.py")).allowed


@pytest.mark.parametrize("bad", ["../secret.txt", "pkg/../../secret.txt", "..\\secret.txt", "pkg\\..\\..\\x"])
def test_traversal_is_blocked(guard: PathGuard, bad: str):
    decision = guard.check(bad)
    assert not decision.allowed
    assert decision.rule == "path-outside-root"


def test_absolute_path_outside_root_is_blocked(guard: PathGuard, root: Path):
    assert not guard.check(str(root.parent / "elsewhere.txt")).allowed


@pytest.mark.parametrize(
    "denied",
    [".env", "pkg/.env", ".env.local", ".env.production", ".git/config", "pkg/.git/HEAD", ".venv/Scripts/python.exe", ".ssh/id_rsa"],
)
def test_sensitive_names_are_denied(guard: PathGuard, denied: str):
    decision = guard.check(denied)
    assert not decision.allowed
    assert decision.rule == "path-denied-name"


def test_env_example_is_readable(guard: PathGuard):
    assert guard.check(".env.example").allowed


@pytest.mark.parametrize(
    "tricky",
    ["pkg/mod.py:stream", "CON", "pkg/nul.txt", "pkg/aux", "pkg/mod.py.", "pkg/mod.py ", "\\\\server\\share\\x", "//server/share/x"],
)
def test_windows_tricks_are_blocked(guard: PathGuard, tricky: str):
    assert not guard.check(tricky).allowed


@pytest.mark.parametrize("bad", ["", "   ", "pkg/\x00mod.py"])
def test_empty_and_nul_paths_are_blocked(guard: PathGuard, bad: str):
    assert not guard.check(bad).allowed


def test_bytes_paths_are_rejected(guard: PathGuard):
    assert not guard.check(b"pkg/mod.py").allowed  # type: ignore[arg-type]


def test_very_long_paths_are_rejected(guard: PathGuard):
    assert not guard.check("a/" * 3000).allowed


def test_source_files_are_writable(guard: PathGuard):
    assert guard.check("pkg/mod.py", mode="write").allowed
    assert guard.check("pkg/new_module.py", mode="write").allowed


@pytest.mark.parametrize(
    "protected",
    [
        "tests/test_a.py",
        "pkg/tests/helper.py",
        "pkg/test_mod.py",
        "pkg/mod_test.py",
        "pkg/conftest.py",
        "setup.py",
        "pyproject.toml",
        "requirements.txt",
        "requirements-dev.txt",
        ".github/workflows/ci.yml",
        "Dockerfile",
        "poetry.lock",
    ],
)
def test_tests_ci_and_dependency_files_are_read_only(guard: PathGuard, protected: str):
    assert guard.check(protected, mode="read").allowed or protected.startswith(".github")
    decision = guard.check(protected, mode="write")
    assert not decision.allowed
    assert decision.rule == "write-protected"


def test_cannot_write_to_root_itself(guard: PathGuard):
    assert not guard.check(".", mode="write").allowed


def test_writable_override_opens_only_the_named_area(root: Path):
    guard = PathGuard(root, extra_writable_globs=(".fixmate/repro/*",))
    assert guard.check(".fixmate/repro/test_repro_1.py", mode="write").allowed
    assert not guard.check("tests/test_a.py", mode="write").allowed
    assert not guard.check(".git/config", mode="write").allowed
    assert not guard.check("../outside.py", mode="write").allowed


def test_symlink_escape_is_blocked(root: Path, tmp_path: Path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("s", encoding="utf-8")
    link = root / "pkg" / "link"
    try:
        os.symlink(outside, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation needs privileges on this machine")
    guard = PathGuard(root)
    assert not guard.check("pkg/link/secret.txt").allowed


def test_write_through_internal_symlink_is_blocked(root: Path):
    link = root / "alias"
    try:
        os.symlink(root / "pkg", link, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation needs privileges on this machine")
    guard = PathGuard(root)
    assert guard.check("alias/mod.py", mode="read").allowed
    assert guard.check("alias/mod.py", mode="write").rule == "write-via-link"


def _make_junction(link: Path, target: Path) -> None:
    """Windows directory junctions need no special privileges, unlike symlinks."""
    if os.name != "nt":
        pytest.skip("junctions are Windows-only")
    import subprocess

    result = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        pytest.skip(f"could not create junction: {result.stderr.strip()}")


def test_junction_escape_is_blocked(root: Path, tmp_path: Path):
    outside = tmp_path / "outside_junction"
    outside.mkdir()
    (outside / "secret.txt").write_text("s", encoding="utf-8")
    _make_junction(root / "pkg" / "jlink", outside)
    guard = PathGuard(root)
    assert not guard.check("pkg/jlink/secret.txt").allowed
    assert not guard.check("pkg/jlink/new.py", mode="write").allowed


def test_write_through_internal_junction_is_blocked(root: Path):
    _make_junction(root / "jalias", root / "pkg")
    guard = PathGuard(root)
    assert guard.check("jalias/mod.py", mode="read").allowed
    assert guard.check("jalias/mod.py", mode="write").rule == "write-via-link"


def test_require_returns_path_or_raises(guard: PathGuard):
    assert guard.require("pkg/mod.py").name == "mod.py"
    with pytest.raises(PathViolation) as exc:
        guard.require("../x")
    assert exc.value.rule == "path-outside-root"
