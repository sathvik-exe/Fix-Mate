from __future__ import annotations

from pathlib import Path

from fixmate.debug.failure_parser import parse_failure_text
from fixmate.sie.extract import ErrorExtractor, extraction_text
from tests.conftest import FAILURE_TEXT
from tests.fakes import FakeSIE

PYTEST_SHORT = """\
_______________________ test_shortest_path_weights ________________________

    def test_shortest_path_weights():
>       result = nx.dijkstra_path_length(G, 0, 3, weight="cost")

networkx/algorithms/tests/test_weighted.py:41:
networkx/algorithms/shortest_paths/weighted.py:215: in dijkstra_path_length
    return _dijkstra(G, source, weight, target=target)
networkx/algorithms/shortest_paths/weighted.py:790: in _dijkstra
    return _dijkstra_multisource(G, [source], weight_fn, target=target)
E   KeyError: 'cost'

=========================== short test summary info ============================
FAILED networkx/algorithms/tests/test_weighted.py::test_shortest_path_weights - KeyError: 'cost'
"""

CLASSIC = """\
Traceback (most recent call last):
  File "C:\\work\\proj\\pkg\\stats.py", line 7, in normalise
    return [clamp(v, low, high) for v in values]
  File "C:\\work\\proj\\pkg\\util.py", line 6, in clamp
    if value < low:
TypeError: '<' not supported between instances of 'str' and 'int'
"""


def test_parses_pytest_assertion_failure():
    info = parse_failure_text(FAILURE_TEXT, known_files={"pkg/tests/test_util.py", "pkg/util.py"})
    assert info.test_id == "pkg/tests/test_util.py::test_clamp_upper"
    assert info.exception_type == "AssertionError"
    assert info.message == "assert 0 == 10"
    assert info.assertion_lines == ["+  where 0 = clamp(15, 0, 10)"]
    assert "clamp(15, 0, 10)" in info.summary()


def test_parses_pytest_short_traceback_frames_and_exception():
    files = {
        "networkx/algorithms/shortest_paths/weighted.py",
        "networkx/algorithms/tests/test_weighted.py",
    }
    info = parse_failure_text(PYTEST_SHORT, known_files=files)
    assert info.test_id == "networkx/algorithms/tests/test_weighted.py::test_shortest_path_weights"
    assert (info.exception_type, info.message) == ("KeyError", "'cost'")
    functions = [(f.path, f.lineno, f.function) for f in info.frames]
    assert ("networkx/algorithms/shortest_paths/weighted.py", 215, "dijkstra_path_length") in functions
    assert ("networkx/algorithms/shortest_paths/weighted.py", 790, "_dijkstra") in functions
    assert all(f.in_repo for f in info.frames)
    code = {f.function: f.code for f in info.frames}
    assert code["_dijkstra"].startswith("return _dijkstra_multisource")


def test_parses_classic_traceback_with_windows_paths_and_relativises():
    root = Path("C:/work/proj")
    info = parse_failure_text(CLASSIC, repo_root=root, known_files={"pkg/stats.py", "pkg/util.py"})
    assert (info.exception_type, info.message.startswith("'<' not supported")) == ("TypeError", True)
    assert [(f.path, f.lineno, f.function) for f in info.frames] == [
        ("pkg/stats.py", 7, "normalise"),
        ("pkg/util.py", 6, "clamp"),
    ]
    assert all(f.in_repo for f in info.frames)
    assert info.frames[1].code == "if value < low:"


def test_frames_outside_the_repository_are_not_in_repo():
    text = (
        'Traceback (most recent call last):\n'
        '  File "C:\\Python\\Lib\\site-packages\\pluggy\\_callers.py", line 10, in _multicall\n'
        "    res = hook_impl.function(*args)\n"
        '  File "pkg/util.py", line 3, in clamp\n'
        "    return v\n"
        "ValueError: bad value\n"
    )
    info = parse_failure_text(text, known_files={"pkg/util.py"})
    assert [f.in_repo for f in info.frames] == [False, True]
    assert [f.path for f in info.repo_frames] == ["pkg/util.py"]


def test_unrecognised_text_still_yields_an_excerpt():
    info = parse_failure_text("something went wrong, no traceback here")
    assert info.exception_type is None and info.frames == []
    assert "something went wrong" in info.excerpt


def test_failed_summary_line_supplies_the_exception_when_no_e_lines():
    info = parse_failure_text("FAILED tests/test_a.py::test_b - ZeroDivisionError: division by zero\n")
    assert info.test_id == "tests/test_a.py::test_b"
    assert (info.exception_type, info.message) == ("ZeroDivisionError", "division by zero")


def test_captured_logs_in_utf16_or_with_bom_are_decoded():
    from fixmate.commands import decode_text_file

    text = "FAILED tests/test_a.py::test_b - KeyError: 'x'\n"
    for encoded in (
        text.encode("utf-16"),  # BOM + UTF-16, what PowerShell redirection produces
        text.encode("utf-16-le"),  # no BOM
        text.encode("utf-8-sig"),
        text.encode("utf-8"),
    ):
        assert decode_text_file(encoded) == text


def test_pytest_failed_and_did_not_raise_are_recognised():
    text = (
        "networkx/algorithms/tests/test_chordal.py:138: in test_chordal_find_cliques\n"
        '    with pytest.raises(nx.NetworkXError, match="Input graph is not chordal"):\n'
        "E   Failed: DID NOT RAISE <class 'networkx.exception.NetworkXError'>\n"
    )
    info = parse_failure_text(text, known_files={"networkx/algorithms/tests/test_chordal.py"})
    assert info.exception_type == "Failed" and info.message.startswith("DID NOT RAISE")
    assert info.frames[0].function == "test_chordal_find_cliques"
    plain = parse_failure_text("E   NetworkXError: Input graph is not chordal.\n")
    assert (plain.exception_type, plain.message) == ("NetworkXError", "Input graph is not chordal.")


def test_crlf_input_is_handled():
    info = parse_failure_text(PYTEST_SHORT.replace("\n", "\r\n"), known_files=None)
    assert info.exception_type == "KeyError"


# --------------------------------------------------------------- SIE extraction


def test_extraction_text_is_short_enough_for_the_512_token_models():
    info = parse_failure_text(PYTEST_SHORT * 20, known_files=None)
    assert len(extraction_text(info)) <= 1400


def test_enrich_adds_entities_and_category_and_survives_sie_errors(service_factory, fake_sie):
    info = parse_failure_text("Traceback...\nValueError: bad\n", known_files=None)
    service = service_factory(fake_sie)
    ErrorExtractor(service, "fake/extract", "fake/classify").enrich(info)
    assert [e["text"] for e in info.entities] == ["ValueError"]
    assert info.category == "wrong result"  # best-scoring statement from the fake classifier
    assert [c[0] for c in fake_sie.calls] == ["extract", "extract"]


def test_enrich_leaves_info_untouched_when_sie_fails(service_factory):
    from sie_sdk import SIEError

    info = parse_failure_text("ValueError: bad\n", known_files=None)
    ErrorExtractor(service_factory(FakeSIE(fail_with=SIEError("down"))), "m", "c").enrich(info)
    assert info.entities == [] and info.category is None
