from __future__ import annotations

from pathlib import Path

import pytest

from fixmate.config import Settings, load_settings
from fixmate.sie.budget import CreditBudget, CreditLedger
from fixmate.sie.cache import ResponseCache
from fixmate.sie.client import SIEService
from tests.fakes import FakeSIE

SENTINEL_KEY = "sk-sie-SENTINELKEY1234567890"


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Settings rooted in a temp dir with an explicit, fake environment (never the real .env)."""
    return load_settings(
        root=tmp_path,
        environ={"SIE_API_KEY": SENTINEL_KEY, "SIE_MAX_CREDITS": "1000"},
        use_dotenv=False,
    )


@pytest.fixture
def fake_sie() -> FakeSIE:
    return FakeSIE(credits_per_call=5)


UTIL_PY = '''"""Numeric helpers."""


def clamp(value, low, high):
    """Limit value to the range [low, high]."""
    if value < low:
        return low
    if value > high:
        return low
    return value


def unrelated_formatter(text):
    """Pad text with spaces."""
    return "  " + text + "  "
'''

STATS_PY = '''"""Statistics built on the helpers."""
from .util import clamp


def normalise(values, low, high):
    """Clamp every value into the range."""
    return [clamp(v, low, high) for v in values]


class Summary:
    """Running summary of numbers."""

    def __init__(self, values):
        self.values = list(values)

    def mean(self):
        """Arithmetic mean."""
        return sum(self.values) / len(self.values)

    def bounded_mean(self, low, high):
        return Summary(normalise(self.values, low, high)).mean()
'''

TEST_PY = '''from pkg.util import clamp


def test_clamp_upper():
    assert clamp(15, 0, 10) == 10
'''

FAILURE_TEXT = """\
_____________________________ test_clamp_upper _____________________________

    def test_clamp_upper():
>       assert clamp(15, 0, 10) == 10
E       assert 0 == 10
E        +  where 0 = clamp(15, 0, 10)

pkg/tests/test_util.py:5: AssertionError
=========================== short test summary info ============================
FAILED pkg/tests/test_util.py::test_clamp_upper - assert 0 == 10
"""


EXTRA_UTIL_TESTS = '''

def test_clamp_lower():
    assert clamp(-5, 0, 10) == 0


def test_clamp_inside():
    assert clamp(5, 0, 10) == 5
'''

STATS_TESTS = '''from pkg.stats import Summary, normalise


def test_normalise_lower():
    assert normalise([-1], 0, 10) == [0]


def test_mean():
    assert Summary([1, 2, 3]).mean() == 2
'''


def git(root: Path, *args: str) -> str:
    import subprocess

    result = subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", *args],
        cwd=root, capture_output=True, text=True, check=True,
    )
    return result.stdout.strip()


@pytest.fixture
def git_repo(tiny_repo: Path) -> Path:
    """The tiny repository as a real git repo (one commit): one failing test, several passing ones."""
    util_test = tiny_repo / "pkg" / "tests" / "test_util.py"
    util_test.write_text(util_test.read_text(encoding="utf-8") + EXTRA_UTIL_TESTS, encoding="utf-8")
    (tiny_repo / "pkg" / "tests" / "test_stats.py").write_text(STATS_TESTS, encoding="utf-8")
    git(tiny_repo, "init", "-q", "-b", "main")
    git(tiny_repo, "add", "-A")
    git(tiny_repo, "commit", "-q", "-m", "initial")
    return tiny_repo


@pytest.fixture
def tiny_repo(tmp_path: Path) -> Path:
    """A small Python repository with one planted bug (clamp returns `low` above the range)."""
    root = tmp_path / "tiny"
    (root / "pkg" / "tests").mkdir(parents=True)
    (root / "pkg" / "__init__.py").write_text("from .util import clamp\n", encoding="utf-8")
    (root / "pkg" / "util.py").write_text(UTIL_PY, encoding="utf-8")
    (root / "pkg" / "stats.py").write_text(STATS_PY, encoding="utf-8")
    (root / "pkg" / "tests" / "__init__.py").write_text("", encoding="utf-8")
    (root / "pkg" / "tests" / "test_util.py").write_text(TEST_PY, encoding="utf-8")
    return root


@pytest.fixture
def service_factory(tmp_path: Path):
    def make(backend: FakeSIE, *, limit: int = 1000, batch_size: int = 64) -> SIEService:
        return SIEService(
            backend,
            cache=ResponseCache(tmp_path / "cache"),
            budget=CreditBudget(limit, CreditLedger(tmp_path / "ledger.jsonl")),
            batch_size=batch_size,
        )

    return make
