from __future__ import annotations

from pathlib import Path

import pytest

from fixmate.repo.ast_parser import module_name_for, parse_python_source
from fixmate.repo.chunker import chunk_module
from fixmate.repo.depgraph import build_graph
from fixmate.repo.scanner import (
    RepoError,
    clone_repository,
    is_test_path,
    qualify,
    scan_repository,
    validate_repo_name,
)

IGNORE = (".git", ".venv", "__pycache__")


# ------------------------------------------------------------------ scanner


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("pkg/tests/test_x.py", True),
        ("tests/helper.py", True),
        ("pkg/test_x.py", True),
        ("pkg/x_test.py", True),
        ("pkg/conftest.py", True),
        ("pkg/testing/helpers.py", True),
        ("pkg/contest.py", False),
        ("pkg/latest.py", False),
        ("pkg/util.py", False),
    ],
)
def test_is_test_path(path, expected):
    assert is_test_path(path) is expected


def test_scan_counts_lines_honestly(tiny_repo: Path):
    scan = scan_repository(tiny_repo, IGNORE)
    assert scan.python_files == 5
    assert (scan.source_files, scan.test_files) == (3, 2)
    real_total = sum(len(p.read_text(encoding="utf-8").splitlines()) for p in tiny_repo.rglob("*.py"))
    assert scan.python_lines == real_total
    assert scan.python_code_lines < scan.python_lines  # blanks and comments are excluded
    assert scan.head_commit is None  # not a git repository


def test_scan_skips_ignored_directories(tiny_repo: Path):
    (tiny_repo / ".venv").mkdir()
    (tiny_repo / ".venv" / "junk.py").write_text("x = 1\n" * 100, encoding="utf-8")
    scan = scan_repository(tiny_repo, IGNORE)
    assert all(not f.startswith(".venv") for f in scan.files)


def test_qualification_threshold(tiny_repo: Path):
    scan = scan_repository(tiny_repo, IGNORE)
    assert not qualify(scan, 50000).ok
    assert "only" in qualify(scan, 50000).reason
    assert qualify(scan, 10).ok


def test_scan_missing_directory_raises(tmp_path: Path):
    with pytest.raises(RepoError):
        scan_repository(tmp_path / "nope", IGNORE)


@pytest.mark.parametrize("name", ["", "../x", "a b", "-lead", "x" * 80, "a/b"])
def test_invalid_repo_names_are_rejected(name):
    with pytest.raises(RepoError):
        validate_repo_name(name)


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://x/y", "https://x/y; rm -rf /", "-oProxyCommand=evil"])
def test_clone_rejects_unsafe_urls(tmp_path: Path, url):
    with pytest.raises(RepoError):
        clone_repository(url, tmp_path / "dest")


def test_clone_refuses_existing_destination(tmp_path: Path):
    (tmp_path / "dest").mkdir()
    with pytest.raises(RepoError):
        clone_repository("https://github.com/example/example", tmp_path / "dest")


# ---------------------------------------------------------------------- ast

SOURCE = '''"""Module doc."""
import os
import numpy as np
from . import sibling
from .util import clamp, helper
from ..other import thing


@decorator
def top(a, b=2, *args, **kw) -> int:
    """Top doc."""
    def inner():
        return hidden()
    return clamp(a, 0, b) + os.getpid() + obj.method()


class Base(Parent):
    """Base doc."""

    @property
    def value(self):
        return self._load()

    async def fetch(self):
        return await get()

    def _load(self):
        return 1
'''


def test_module_names():
    assert module_name_for("networkx/algorithms/flow.py") == "networkx.algorithms.flow"
    assert module_name_for("pkg/__init__.py") == "pkg"
    assert module_name_for("top.py") == "top"


def test_parse_extracts_symbols_imports_and_calls():
    module = parse_python_source(SOURCE, "pkg/mod.py")
    assert module.error is None and module.docstring == "Module doc."
    by_name = {s.qualname: s for s in module.symbols}
    assert set(by_name) == {"top", "Base", "Base.value", "Base.fetch", "Base._load"}
    assert by_name["top"].kind == "function" and by_name["Base.value"].kind == "method"
    assert by_name["Base"].kind == "class" and by_name["Base.fetch"].parent == "Base"
    assert by_name["top"].signature.startswith("def top(a, b=2, *args, **kw) -> int")
    assert by_name["Base.fetch"].signature.startswith("async def fetch")
    assert by_name["top"].docstring == "Top doc."
    assert by_name["top"].start_line == 9  # the decorator line is included
    assert {"clamp", "getpid", "method", "hidden"} <= by_name["top"].calls  # nested calls stay with the parent
    assert "_load" in by_name["Base.value"].calls
    imports = {(i.module, i.names, i.level) for i in module.imports}
    assert ("os", (), 0) in imports and ("", ("sibling",), 1) in imports
    assert (".util".lstrip("."), ("clamp", "helper"), 1) in imports
    assert ("other", ("thing",), 2) in imports


def test_nested_functions_are_not_symbols():
    module = parse_python_source(SOURCE, "pkg/mod.py")
    assert "inner" not in {s.name for s in module.symbols}


def test_syntax_errors_are_reported_not_raised():
    module = parse_python_source("def broken(:\n", "bad.py")
    assert module.error and "SyntaxError" in module.error
    assert module.symbols == []


# ------------------------------------------------------------------ chunking


def test_chunks_cover_functions_methods_classes_and_module():
    module = parse_python_source(SOURCE, "pkg/mod.py")
    chunks = chunk_module(module, is_test=False, max_chunk_chars=6000, include_module_chunks=True)
    assert "pkg/mod.py::<module>" not in {c.id for c in chunk_module(module, is_test=False, max_chunk_chars=6000)}
    ids = {c.id for c in chunks}
    assert ids == {
        "pkg/mod.py::<module>",
        "pkg/mod.py::top",
        "pkg/mod.py::Base",
        "pkg/mod.py::Base.value",
        "pkg/mod.py::Base.fetch",
        "pkg/mod.py::Base._load",
    }
    top = next(c for c in chunks if c.qualname == "top")
    assert top.text.startswith("@decorator") and "def inner" in top.text
    assert (top.start_line, top.end_line) == (9, 14)
    cls = next(c for c in chunks if c.kind == "class")
    assert "def fetch" in cls.text and "return await get()" not in cls.text  # signatures only
    assert "Module doc." in next(c for c in chunks if c.kind == "module").text


def test_embed_text_has_location_header():
    module = parse_python_source(SOURCE, "pkg/mod.py")
    chunk = next(c for c in chunk_module(module, is_test=False, max_chunk_chars=6000) if c.qualname == "top")
    assert chunk.embed_text().startswith("# file: pkg/mod.py\n# symbol: top (function)\n")


def test_large_function_is_split_into_numbered_parts_within_the_limit():
    body = "\n".join(f"    value_{i} = {i}" for i in range(400))
    module = parse_python_source(f"def big():\n{body}\n", "big.py")
    chunks = [c for c in chunk_module(module, is_test=False, max_chunk_chars=1000) if c.qualname == "big"]
    assert len(chunks) > 3
    assert all(len(c.text) <= 1000 for c in chunks)
    assert [c.part for c in chunks] == list(range(1, len(chunks) + 1))
    assert chunks[0].id == "big.py::big#p1" and all(c.parts == len(chunks) for c in chunks)
    assert chunks[0].start_line == 1 and chunks[-1].end_line == 401


def test_redefined_symbols_get_unique_ids():
    module = parse_python_source("def f():\n    return 1\n\n\ndef f():\n    return 2\n", "dup.py")
    ids = [c.id for c in chunk_module(module, is_test=False, max_chunk_chars=6000) if c.qualname == "f"]
    assert len(ids) == 2 and len(set(ids)) == 2


# ----------------------------------------------------------------- dependency graph


def _modules():
    sources = {
        "pkg/__init__.py": "from .util import clamp\n",
        "pkg/util.py": "def clamp(v, lo, hi):\n    return helper_internal(v)\n\n\ndef helper_internal(v):\n    return v\n",
        "pkg/stats.py": (
            "from .util import clamp\nfrom . import util\nimport os\n\n\n"
            "def normalise(vs):\n    return [clamp(v, 0, 1) for v in vs]\n\n\n"
            "class S:\n    def a(self):\n        return self.b()\n\n    def b(self):\n        return util.helper_internal(1)\n"
        ),
        "pkg/sub/__init__.py": "",
        "pkg/sub/deep.py": "from ..util import clamp\nfrom ..stats import S\n\n\ndef go():\n    return clamp(1, 2, 3)\n",
    }
    return [parse_python_source(src, path) for path, src in sources.items()]


def test_import_graph_resolves_relative_and_absolute_imports():
    graph = build_graph(_modules())
    assert graph.imports["pkg.stats"] == {"pkg.util"}  # `from . import util` -> submodule, `import os` ignored
    assert graph.imports["pkg"] == {"pkg.util"}
    assert graph.imports["pkg.sub.deep"] == {"pkg.util", "pkg.stats"}
    assert graph.imported_by["pkg.util"] == {"pkg", "pkg.stats", "pkg.sub.deep"}


def test_call_edges_resolve_locally_through_imports_and_within_a_class():
    graph = build_graph(_modules())
    assert graph.callees_of("pkg/util.py::clamp") == ["pkg/util.py::helper_internal"]
    assert graph.callees_of("pkg/stats.py::normalise") == ["pkg/util.py::clamp"]
    assert graph.callees_of("pkg/stats.py::S.a") == ["pkg/stats.py::S.b"]
    assert graph.callees_of("pkg/sub/deep.py::go") == ["pkg/util.py::clamp"]
    assert "pkg/stats.py::normalise" in graph.callers_of("pkg/util.py::clamp")


def test_ambiguous_names_are_left_unresolved():
    modules = [
        parse_python_source("def dup():\n    pass\n", "a.py"),
        parse_python_source("def dup():\n    pass\n", "b.py"),
        parse_python_source("def caller():\n    dup()\n", "c.py"),
    ]
    assert build_graph(modules).callees_of("c.py::caller") == []


def test_graph_stats():
    stats = build_graph(_modules()).stats()
    assert stats["modules"] == 5 and stats["call_edges"] >= 4
