"""Choose which tests form the regression set for a patch.

The set is the failing test's own file(s), plus the conventional test files of every changed
source module (``<dir>/tests/test_<stem>.py`` or ``<dir>/test_<stem>.py``), plus the test files
of modules that import a changed module (from the static dependency graph), up to a limit.
Only files that exist in the workspace are returned. The same set is run BEFORE and AFTER the
patch, and a regression is a test that passed before and does not pass after.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path, PurePosixPath

from fixmate.repo.ast_parser import module_name_for
from fixmate.repo.depgraph import DependencyGraph


def files_of_tests(failing_tests: Sequence[str]) -> list[str]:
    files: list[str] = []
    for test_id in failing_tests:
        path = test_id.split("::", 1)[0].replace("\\", "/")
        if path not in files:
            files.append(path)
    return files


def _candidate_tests(source_path: str) -> list[str]:
    path = PurePosixPath(source_path)
    stem = path.stem
    if stem == "__init__":
        return []
    return [str(path.parent / "tests" / f"test_{stem}.py"), str(path.parent / f"test_{stem}.py")]


def _module_to_path(module: str, workspace: Path) -> str | None:
    base = module.replace(".", "/")
    for candidate in (f"{base}.py", f"{base}/__init__.py"):
        if (workspace / candidate).is_file():
            return candidate
    return None


def regression_targets(
    workspace: Path,
    failing_tests: Sequence[str],
    changed_paths: Sequence[str],
    graph: DependencyGraph | None,
    *,
    limit: int,
) -> list[str]:
    targets = files_of_tests(failing_tests)  # the failing tests' files are always included
    extras: list[str] = []
    for changed in changed_paths:
        extras.extend(_candidate_tests(changed))
        if graph is not None:
            for importer in sorted(graph.imported_by.get(module_name_for(changed), ())):
                importer_path = _module_to_path(importer, workspace)
                if importer_path:
                    extras.extend(_candidate_tests(importer_path))
    for candidate in extras:
        if len(targets) >= max(limit, len(files_of_tests(failing_tests))):
            break
        if candidate not in targets and (workspace / candidate).is_file():
            targets.append(candidate)
    return targets

