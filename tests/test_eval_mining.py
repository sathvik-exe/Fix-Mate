from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from fixmate.eval.cases import load_cases
from fixmate.eval.gold import changed_old_lines, code_lines_changed, gold_symbols
from fixmate.eval.mine_cases import CaseMiner, list_candidates
from fixmate.eval.normalize import normalise_failure_text
from fixmate.errors import FixMateError
from tests.conftest import UTIL_PY, git

DIFF_U0 = """\
diff --git a/pkg/util.py b/pkg/util.py
--- a/pkg/util.py
+++ b/pkg/util.py
@@ -9 +9 @@ def clamp(value, low, high):
-        return low
+        return high
@@ -14,0 +15 @@ def unrelated_formatter(text):
+    # trailing comment
"""


def test_changed_old_lines_handles_edits_and_insertions():
    assert changed_old_lines(DIFF_U0) == [(9, 9), (14, 15)]


def test_gold_symbols_are_the_innermost_changed_functions():
    gold = gold_symbols(UTIL_PY, "pkg/util.py", [(9, 9)])
    assert [g.key() for g in gold] == ["pkg/util.py::clamp"] and gold[0].kind == "function"
    assert gold_symbols(UTIL_PY, "pkg/util.py", [(1, 1)]) == []  # module docstring: no function-level gold


def test_methods_are_located_by_qualname():
    source = "class A:\n    def f(self):\n        return 1\n\n    def g(self):\n        return 2\n"
    assert [g.key() for g in gold_symbols(source, "m.py", [(6, 6)])] == ["m.py::A.g"]


def test_code_lines_changed_ignores_blanks_and_comments():
    assert code_lines_changed("--- a\n+++ b\n-x = 1\n+x = 2\n+\n+# note\n context\n") == 2


def test_normalisation_removes_timings_and_paths(tmp_path):
    ws = tmp_path / "ws"
    text = f"FAILED pkg/t.py::test_a - AssertionError\n1 failed, 2 passed in 3.21s\n{ws}\\pkg\\util.py:9: in clamp\n"
    cleaned = normalise_failure_text(text, ws)
    assert "3.21" not in cleaned and "in Xs" in cleaned and str(ws) not in cleaned
    assert "pkg\\util.py:9: in clamp" in cleaned
    assert normalise_failure_text(text, ws) == normalise_failure_text(text.replace("3.21", "9.99"), ws)


def _history(repo: Path) -> tuple[str, str]:
    """Add a fix commit: it corrects clamp and adds a test that fails on the parent."""
    parent = git(repo, "rev-parse", "HEAD")
    util = repo / "pkg" / "util.py"
    util.write_text(util.read_text(encoding="utf-8").replace("        return low\n    return value", "        return high\n    return value"), encoding="utf-8")
    tests = repo / "pkg" / "tests" / "test_util.py"
    tests.write_text(tests.read_text(encoding="utf-8") + "\n\ndef test_clamp_new():\n    assert clamp(99, 0, 5) == 5\n", encoding="utf-8")
    git(repo, "commit", "-qam", "BUG: fix clamp upper bound")
    return parent, git(repo, "rev-parse", "HEAD")


def test_candidates_are_fix_commits_with_one_source_and_tests(git_repo):
    _history(git_repo)
    (git_repo / "README.md").write_text("docs\n", encoding="utf-8")
    git(git_repo, "add", "-A")
    git(git_repo, "commit", "-qm", "docs: fix typo")  # no python change: not a candidate
    found = list_candidates(git_repo)
    assert [c.subject for c in found] == ["BUG: fix clamp upper bound"]
    assert found[0].source_files == ["pkg/util.py"] and found[0].test_files == ["pkg/tests/test_util.py"]


@pytest.fixture
def miner_settings(settings):
    return dataclasses.replace(settings, sandbox=dataclasses.replace(settings.sandbox, trusted_repos=("tiny",)))


def test_a_real_fix_commit_becomes_a_verified_case(git_repo, miner_settings, tmp_path):
    parent, fix = _history(git_repo)
    out = tmp_path / "cases"
    miner = CaseMiner(miner_settings, "tiny", git_repo, out)
    outcomes = miner.mine(list_candidates(git_repo))
    assert [o.status for o in outcomes] == ["verified"], outcomes
    case = load_cases(out)[0]
    assert case.parent_commit == parent and case.fix_commit == fix
    assert case.gold_keys() == {"pkg/util.py::clamp"}
    assert "pkg/tests/test_util.py::test_clamp_new" in case.failing_tests
    assert "pkg/tests/test_util.py::test_clamp_upper" in case.failing_tests  # fails before, passes after the fix
    assert "pkg/tests/test_util.py::test_clamp_lower" not in case.failing_tests
    assert "+        return high" in case.gold_patch and "in Xs" in case.failure_text
    assert case.verification["fix"]["status"] == "passed" and case.verification["recheck"]["status"] == "failed"
    assert (out / "_mining_log.json").exists()
    assert miner_settings.workspaces_dir.exists() and list(miner_settings.workspaces_dir.iterdir()) == []


def test_mining_resumes_without_rerunning_decided_commits(git_repo, miner_settings, tmp_path):
    _history(git_repo)
    out = tmp_path / "cases"
    CaseMiner(miner_settings, "tiny", git_repo, out).mine(list_candidates(git_repo))
    log_dir = miner_settings.data_dir / "mining"
    runs_before = len(list(log_dir.rglob("*.report.json")))
    again = CaseMiner(miner_settings, "tiny", git_repo, out).mine(list_candidates(git_repo))
    assert [o.status for o in again] == ["verified"] and len(list(log_dir.rglob("*.report.json"))) == runs_before


def test_a_commit_that_does_not_fix_the_failing_test_is_excluded(git_repo, miner_settings, tmp_path):
    # Touches a function body (docstring) and a test file, but the planted clamp bug stays:
    # test_clamp_upper fails on both the parent and the "fix" commit, so it is not a clean fix.
    tests = git_repo / "pkg" / "tests" / "test_util.py"
    tests.write_text(tests.read_text(encoding="utf-8") + "\n\ndef test_extra_inside():\n    assert clamp(3, 0, 5) == 3\n", encoding="utf-8")
    util = git_repo / "pkg" / "util.py"
    util.write_text(util.read_text(encoding="utf-8").replace('"""Pad text with spaces."""', '"""Pad text."""'), encoding="utf-8")
    git(git_repo, "commit", "-qam", "fix docstring and add test")
    outcomes = CaseMiner(miner_settings, "tiny", git_repo, tmp_path / "c").mine(list_candidates(git_repo))
    assert outcomes[0].status == "excluded"
    assert "also fail on the fix commit" in outcomes[0].reason
    assert outcomes[0].details["still_failing"] == ["pkg/tests/test_util.py::test_clamp_upper"]
    assert load_cases(tmp_path / "c") == []


def test_a_fix_with_no_function_level_change_is_excluded(git_repo, miner_settings, tmp_path):
    util = git_repo / "pkg" / "util.py"
    util.write_text(util.read_text(encoding="utf-8").replace('"""Numeric helpers."""', '"""Numeric helpers (fixed)."""'), encoding="utf-8")
    tests = git_repo / "pkg" / "tests" / "test_util.py"
    tests.write_text(tests.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    git(git_repo, "commit", "-qam", "fix module docstring")
    outcomes = CaseMiner(miner_settings, "tiny", git_repo, tmp_path / "c").mine(list_candidates(git_repo))
    assert outcomes[0].status == "excluded" and "no function or method body" in outcomes[0].reason


def test_untrusted_repositories_cannot_be_mined(git_repo, settings, tmp_path):
    with pytest.raises(FixMateError, match="trusted_repos"):
        CaseMiner(settings, "tiny", git_repo, tmp_path / "c")
