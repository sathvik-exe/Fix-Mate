from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from fixmate.agent.verify import regression_targets
from fixmate.config import RepoTestProfile
from fixmate.repo.depgraph import DependencyGraph
from fixmate.sandbox.results import ERROR, FAILED, NO_TESTS, PASSED, TIMEOUT, CaseOutcome, RunResult, compare
from fixmate.sandbox.runner import ISOLATION_LABEL, PytestRunner, RunnerError, scrubbed_environment


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    path = tmp_path / "workspace"
    path.mkdir()
    return path


def make_runner(ws: Path, tmp_path: Path, **kwargs) -> PytestRunner:
    return PytestRunner(ws, tmp_path / "logs", **kwargs)


def write(ws: Path, name: str, text: str) -> None:
    target = ws / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def _pid_alive(pid: int) -> bool:
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        return str(pid) in out
    try:  # pragma: no cover
        os.kill(pid, 0)
        return True
    except OSError:
        return False


# ------------------------------------------------------------------- outcomes


def test_passing_tests(ws, tmp_path):
    write(ws, "test_ok.py", "def test_a():\n    assert 1 + 1 == 2\n\n\ndef test_b():\n    assert True\n")
    result = make_runner(ws, tmp_path).run(["test_ok.py"], label="pass")
    assert result.status == PASSED and result.passed and result.exit_code == 0
    assert result.counts["passed"] == 2 and {c.nodeid for c in result.cases} == {"test_ok.py::test_a", "test_ok.py::test_b"}
    assert result.isolation == ISOLATION_LABEL and "restricted-local" in result.isolation
    assert Path(result.stdout_path).exists() and result.command[1:4] == ("-m", "pytest", "-p")


def test_failing_tests_report_node_ids_and_messages(ws, tmp_path):
    write(ws, "test_bad.py", "def test_good():\n    pass\n\n\ndef test_bad():\n    assert 1 == 2, 'one is not two'\n")
    result = make_runner(ws, tmp_path).run(["test_bad.py"], label="fail")
    assert result.status == FAILED and not result.passed and result.exit_code == 1
    assert result.outcome_of("test_bad.py::test_good") == "passed"
    failing = result.failing_cases()
    assert [c.nodeid for c in failing] == ["test_bad.py::test_bad"] and "one is not two" in failing[0].message
    assert "test_bad" in result.stdout and result.summary()["failures"][0]["nodeid"] == "test_bad.py::test_bad"


def test_a_single_node_id_can_be_targeted(ws, tmp_path):
    write(ws, "test_two.py", "def test_x():\n    assert False\n\n\ndef test_y():\n    pass\n")
    result = make_runner(ws, tmp_path).run(["test_two.py::test_y"], label="one")
    assert result.status == PASSED and [c.nodeid for c in result.cases] == ["test_two.py::test_y"]


def test_collection_errors_are_errors_not_passes(ws, tmp_path):
    write(ws, "test_broken.py", "def test_x(:\n    pass\n")
    result = make_runner(ws, tmp_path).run(["test_broken.py"], label="collect")
    assert result.status == ERROR and not result.passed
    assert [c.outcome for c in result.cases] == ["error"]  # the collection error is recorded as a case


def test_no_tests_collected_is_not_success(ws, tmp_path):
    write(ws, "test_empty.py", "x = 1\n")
    result = make_runner(ws, tmp_path).run(["test_empty.py"], label="empty")
    assert result.status == NO_TESTS and not result.passed


def test_missing_third_party_modules_are_reported_never_installed(ws, tmp_path):
    write(ws, "test_dep.py", "import definitely_not_installed_pkg_xyz\n\n\ndef test_x():\n    pass\n")
    result = make_runner(ws, tmp_path).run(["test_dep.py"], label="dep")
    assert result.status == ERROR and result.missing_modules == ("definitely_not_installed_pkg_xyz",)
    assert "never auto-installed" in result.detail


def test_setup_errors_and_skips_are_classified(ws, tmp_path):
    write(
        ws,
        "test_misc.py",
        "import pytest\n\n\n@pytest.fixture\ndef boom():\n    raise RuntimeError('setup failed')\n\n\n"
        "def test_uses_boom(boom):\n    pass\n\n\n@pytest.mark.skip(reason='later')\ndef test_skipped():\n    pass\n",
    )
    result = make_runner(ws, tmp_path).run(["test_misc.py"], label="misc")
    assert result.outcome_of("test_misc.py::test_uses_boom") == "error"
    assert result.outcome_of("test_misc.py::test_skipped") == "skipped"
    assert result.status == FAILED


# --------------------------------------------------------------------- timeout


def test_timeout_kills_the_whole_process_tree(ws, tmp_path):
    pid_file = tmp_path / "grandchild.pid"
    write(
        ws,
        "test_hang.py",
        "import subprocess, sys, time\n\n\ndef test_hang():\n"
        "    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
        f"    open({str(pid_file)!r}, 'w').write(str(child.pid))\n"
        "    time.sleep(120)\n",
    )
    started = time.monotonic()
    result = make_runner(ws, tmp_path, timeout_s=4).run(["test_hang.py"], label="hang")
    assert result.status == TIMEOUT and not result.passed and "killed after 4s" in result.detail
    assert time.monotonic() - started < 40
    assert pid_file.exists(), "the test never started its child process"
    pid = int(pid_file.read_text())
    deadline = time.monotonic() + 15
    while _pid_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.5)
    assert not _pid_alive(pid), "grandchild process survived the timeout"


# ------------------------------------------------------------------ environment


def test_secrets_in_the_parent_environment_never_reach_the_tests(ws, tmp_path, monkeypatch):
    for name in ("SIE_API_KEY", "LLM_API_KEY", "OPENAI_API_KEY", "GITHUB_TOKEN", "MY_SECRET"):
        monkeypatch.setenv(name, "sk-should-never-leak-1234567890")
    write(
        ws,
        "test_env.py",
        "import os\n\n\ndef test_no_secrets():\n"
        "    leaked = [k for k, v in os.environ.items() if 'should-never-leak' in v or k.endswith(('_KEY', '_TOKEN', '_SECRET'))]\n"
        "    assert leaked == [], leaked\n\n\n"
        "def test_cwd_and_temp():\n"
        f"    assert os.path.normcase(os.getcwd()) == os.path.normcase({str(ws.resolve())!r})\n"
        "    assert 'test-runs' in os.environ['TEMP'] and 'test-runs' in os.environ['HOME']\n"
        "    assert os.environ['PYTEST_DISABLE_PLUGIN_AUTOLOAD'] == '1'\n",
    )
    result = make_runner(ws, tmp_path).run(["test_env.py"], label="env")
    assert result.passed and result.counts["passed"] == 2, result.stdout


def test_scrubbed_environment_is_an_allow_list(ws, tmp_path):
    parent = {"PATH": "C:/evil", "SYSTEMROOT": "C:/Windows", "SIE_API_KEY": "sk-x-123456789", "FOO": "bar", "PYTHONPATH": "C:/evil"}
    env = scrubbed_environment(
        workspace=ws, temp_dir=tmp_path / "t", report_path=tmp_path / "r.json", python_exe=sys.executable,
        profile=RepoTestProfile(pythonpath=("src",)), parent_env=parent,
    )
    assert "SIE_API_KEY" not in env and "FOO" not in env and "C:/evil" not in env["PATH"] and "C:/evil" not in env["PYTHONPATH"]
    assert env["PYTHONPATH"].split(os.pathsep)[0] == str(ws) and env["PYTHONPATH"].endswith(str(ws / "src"))
    assert env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] == "1" and env["SYSTEMROOT"] == "C:/Windows"


def test_audit_events_list_env_names_but_never_values(ws, tmp_path, monkeypatch):
    monkeypatch.setenv("SIE_API_KEY", "sk-should-never-leak-1234567890")
    write(ws, "test_ok.py", "def test_a():\n    pass\n")
    events: list[tuple[str, dict]] = []
    make_runner(ws, tmp_path, on_event=lambda name, data: events.append((name, data))).run(["test_ok.py"], label="audit")
    assert [e[0] for e in events] == ["test.run.start", "test.run.end"]
    blob = json.dumps(events, default=str)
    assert "should-never-leak" not in blob and "SIE_API_KEY" not in blob
    assert "PYTHONPATH" in events[0][1]["env_names"] and events[0][1]["cwd"] == str(ws.resolve())


# ------------------------------------------------------- repo-specific handling


def test_repository_modules_resolve_from_the_workspace_without_installing(ws, tmp_path):
    write(ws, "mylib/__init__.py", "VALUE = 41\n")
    write(ws, "tests/test_lib.py", "import mylib\n\n\ndef test_value():\n    assert mylib.VALUE == 41\n")
    result = make_runner(ws, tmp_path).run(["tests/test_lib.py"], label="lib")
    assert result.passed, result.stdout


def test_noconftest_profile_skips_a_conftest_that_needs_an_installed_package(ws, tmp_path):
    write(ws, "conftest.py", "import definitely_not_installed_pkg_xyz\n")
    write(ws, "test_a.py", "def test_a():\n    pass\n")
    assert make_runner(ws, tmp_path).run(["test_a.py"], label="with").status == ERROR
    result = make_runner(ws, tmp_path, profile=RepoTestProfile(noconftest=True)).run(["test_a.py"], label="without")
    assert result.passed, result.stdout


def test_profile_extra_args_are_passed(ws, tmp_path):
    runner = make_runner(ws, tmp_path, profile=RepoTestProfile(pytest_args=("-W", "ignore")))
    assert runner.build_argv(["t.py"])[-3:] == ["-W", "ignore", "t.py"]


def test_an_unrelated_parent_config_is_never_adopted(tmp_path):
    """Regression test: the workspace has no pytest config, but a directory above it does.
    pytest must stay rooted at the workspace (node ids relative to it, parent options ignored)."""
    outer = tmp_path / "outer"
    ws = outer / "nested" / "workspace"
    ws.mkdir(parents=True)
    (outer / "pyproject.toml").write_text(
        "[tool.pytest.ini_options]\naddopts = \"-m 'never_selected'\"\n", encoding="utf-8"
    )
    write(ws, "pkg/tests/test_a.py", "def test_a():\n    pass\n")
    result = make_runner(ws, tmp_path).run(["pkg/tests/test_a.py"], label="rooted")
    assert result.passed, result.stdout  # the outer addopts would have deselected the test
    assert [c.nodeid for c in result.cases] == ["pkg/tests/test_a.py::test_a"]
    assert "-c" in result.command and f"--rootdir={ws.resolve()}" in result.command


def test_pytest_never_scans_outside_the_workspace(tmp_path):
    """Regression test for the parallel-benchmark race: a sibling directory that disappears during
    the run must not affect collection, and no config may live outside the workspace."""
    import threading

    parent = tmp_path / "workspaces"
    ws = parent / "run-a" / "repo"
    ws.mkdir(parents=True)
    write(ws, "pkg/tests/test_a.py", "def test_a():\n    pass\n")
    stop = threading.Event()

    def churn():  # create and delete sibling run directories like other workers do
        n = 0
        while not stop.is_set():
            sibling = parent / f"run-x{n}" / "repo" / "pkg"
            sibling.mkdir(parents=True, exist_ok=True)
            (sibling / "m.py").write_text("x = 1\n", encoding="utf-8")
            import shutil

            shutil.rmtree(parent / f"run-x{n}", ignore_errors=True)
            n += 1

    worker = threading.Thread(target=churn, daemon=True)
    worker.start()
    try:
        results = [make_runner(ws, tmp_path).run(["pkg/tests/test_a.py"], label=f"race{i}") for i in range(3)]
    finally:
        stop.set()
        worker.join(timeout=10)
    assert all(r.passed for r in results), [r.stdout[-500:] for r in results]
    command = results[0].command
    config = command[command.index("-c") + 1]
    assert config == str(ws.resolve() / ".fixmate-pytest.ini") and f"--confcutdir={ws.resolve()}" in command


def test_the_repositorys_own_config_is_used(ws, tmp_path):
    write(ws, "pyproject.toml", "[tool.pytest.ini_options]\nmarkers = [\"slowish: custom\"]\n")
    write(ws, "test_m.py", "import pytest\n\n\n@pytest.mark.slowish\ndef test_m():\n    pass\n")
    result = make_runner(ws, tmp_path, profile=RepoTestProfile(pytest_args=("--strict-markers",))).run(["test_m.py"], label="own")
    assert result.passed, result.stdout  # the marker is only known through the repository's config
    assert str(ws.resolve() / "pyproject.toml") in result.command


# ------------------------------------------------------------- output handling


def test_large_output_is_truncated_but_kept_on_disk(ws, tmp_path):
    write(ws, "test_big.py", "def test_big():\n    print('x' * 200000)\n    assert False\n")
    result = make_runner(ws, tmp_path, max_output_chars=3000).run(["test_big.py"], label="big")
    assert len(result.stdout) < 3500 and "characters omitted" in result.stdout
    assert len(Path(result.stdout_path).read_text(encoding="utf-8")) > 100000


@pytest.mark.parametrize(
    "target",
    ["", "--rootdir=/", "-x", "../outside.py", "a/../../b.py", "t.py; rm -rf /", "t.py && del *", "t.py | tee x", "`whoami`", "$(id)"],
)
def test_unsafe_targets_are_rejected_before_any_process_starts(ws, tmp_path, target):
    with pytest.raises(RunnerError):
        make_runner(ws, tmp_path).run([target], label="bad")
    assert not (tmp_path / "logs").exists()


def test_empty_target_list_is_rejected(ws, tmp_path):
    with pytest.raises(RunnerError):
        make_runner(ws, tmp_path).run([], label="none")


# ------------------------------------------------------------ result comparison


def _result(label: str, outcomes: dict[str, str], status: str = FAILED) -> RunResult:
    return RunResult(label, status, 1, 0.1, (), (), [CaseOutcome(k, v) for k, v in outcomes.items()])


def test_compare_finds_regressions_fixes_and_pre_existing_failures():
    before = _result("b", {"t::a": "passed", "t::b": "failed", "t::c": "passed", "t::d": "failed"})
    after = _result("a", {"t::a": "failed", "t::b": "passed", "t::c": "passed", "t::d": "failed"})
    comparison = compare(before, after)
    assert comparison.regressions == ("t::a",) and comparison.fixed == ("t::b",) and comparison.still_failing == ("t::d",)
    assert not comparison.clean
    assert compare(before, before).clean and compare(before, before).fixed == ()


def test_a_test_that_vanishes_counts_as_a_regression():
    before = _result("b", {"t::a": "passed", "t::b": "passed"})
    after = _result("a", {"t::a": "passed"})
    assert compare(before, after).regressions == ("t::b",)


# ---------------------------------------------------------- regression targets


def test_regression_targets_include_failing_files_sibling_tests_and_importers(tmp_path):
    for rel in (
        "pkg/chordal.py", "pkg/tests/test_chordal.py", "pkg/treewidth.py", "pkg/tests/test_treewidth.py",
        "other/user.py", "other/tests/test_user.py", "pkg/__init__.py",
    ):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("", encoding="utf-8")
    graph = DependencyGraph()
    graph.imported_by = {"pkg.chordal": {"pkg.treewidth", "other.user", "pkg"}}
    targets = regression_targets(
        tmp_path, ["pkg/tests/test_chordal.py::TestA::test_x"], ["pkg/chordal.py"], graph, limit=8
    )
    assert targets == [
        "pkg/tests/test_chordal.py", "pkg/tests/test_treewidth.py", "other/tests/test_user.py"
    ] or set(targets) == {"pkg/tests/test_chordal.py", "pkg/tests/test_treewidth.py", "other/tests/test_user.py"}
    assert targets[0] == "pkg/tests/test_chordal.py"
    limited = regression_targets(tmp_path, ["pkg/tests/test_chordal.py::T::t"], ["pkg/chordal.py"], graph, limit=1)
    assert limited == ["pkg/tests/test_chordal.py"]  # the failing file is always kept
    assert regression_targets(tmp_path, ["pkg/tests/test_chordal.py"], [], None, limit=8) == ["pkg/tests/test_chordal.py"]
