from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from fixmate.agent.diagnose import DiagnosisPipeline
from fixmate.config import DiagnosisSettings, LlmTuning, Settings
from fixmate.debug.failure_parser import parse_failure_text
from fixmate.debug.hypotheses import build_prompt, decide, diagnose, score_hypothesis
from fixmate.llm.base import LLMError
from fixmate.repair.diffing import diff_stats, make_diff
from fixmate.repair.edits import Edit, PatchLimits, apply_edit, plan_edits, write_plan
from fixmate.repair.patcher import generate_patch
from fixmate.repo.indexer import build_index
from fixmate.retrieval.keyword import Hit, KeywordRetriever
from tests.conftest import FAILURE_TEXT
from tests.fakes import FakeLLM, FakeSIE

TUNING = LlmTuning()
DIAG = DiagnosisSettings(min_confidence=0.55, min_margin=0.10)
OLD = "    if value > high:\n        return low"
NEW = "    if value > high:\n        return high"


# ------------------------------------------------------------------------ edits


def test_apply_edit_requires_exactly_one_match():
    text = "a = 1\nb = 2\nb = 2\n"
    assert apply_edit(text, Edit("f.py", "a = 1", "a = 3")) == ("a = 3\nb = 2\nb = 2\n", None)
    assert "not found" in apply_edit(text, Edit("f.py", "zzz", "y"))[1]
    assert "2 times" in apply_edit(text, Edit("f.py", "b = 2", "b = 3"))[1]
    assert "empty" in apply_edit(text, Edit("f.py", "  ", "y"))[1]
    assert "identical" in apply_edit(text, Edit("f.py", "a = 1", "a = 1"))[1]


SRC = "class A:\n    def f(self, x):\n        if x > 1:   \n            return 1\n        return 0\n"


def test_model_snippet_with_dedented_code_is_matched_and_reindented():
    # The model copied the body without the class/method indentation (a real failure mode).
    edit = Edit("a.py", "if x > 1:\n    return 1", "if x > 2:\n    return 1")
    new_text, error = apply_edit(SRC, edit)
    assert error is None and "        if x > 2:\n            return 1\n" in new_text and "class A:" in new_text


def test_trailing_whitespace_in_the_file_does_not_block_a_match():
    new_text, error = apply_edit(SRC, Edit("a.py", "        if x > 1:\n            return 1", "        if x >= 1:\n            return 1"))
    assert error is None and "if x >= 1:" in new_text


def test_snippet_with_extra_indentation_and_blank_edges_is_matched():
    edit = Edit("a.py", "\n            return 0\n", "\n            return -1\n")
    new_text, error = apply_edit(SRC, edit)
    assert error is None and new_text.endswith("        return -1\n")


def test_content_is_never_fuzzy_matched():
    _, error = apply_edit(SRC, Edit("a.py", "if x > 3:\n    return 1", "pass"))
    assert error and "not found" in error


def test_ambiguous_line_match_is_rejected():
    text = "def a():\n    return 1\n\n\ndef b():\n        return 1\n"
    _, error = apply_edit(text, Edit("a.py", "return 1", "return 2"))
    assert error and ("2 times" in error or "matches 2 places" in error)


def test_inconsistent_indentation_is_rejected():
    # Lines shifted by different amounts are not a uniform shift: refuse rather than guess.
    _, error = apply_edit(SRC, Edit("a.py", "if x > 1:\n        return 1", "if x > 1:\n        return 2"))
    assert error and "not found" in error


def test_plan_edits_builds_a_diff_without_writing(tiny_repo: Path):
    before = (tiny_repo / "pkg" / "util.py").read_text(encoding="utf-8")
    plan = plan_edits(tiny_repo, [Edit("pkg/util.py", OLD, NEW)])
    assert plan.ok and plan.stats == (1, 1)
    assert "-        return low" in plan.diff and "+        return high" in plan.diff
    assert (tiny_repo / "pkg" / "util.py").read_text(encoding="utf-8") == before  # dry run only


def test_plan_edits_rejects_unsafe_or_oversized_patches(tiny_repo: Path):
    assert not plan_edits(tiny_repo, []).ok
    test_edit = plan_edits(tiny_repo, [Edit("pkg/tests/test_util.py", "== 10", "== 0")])
    assert not test_edit.ok and "not editable" in test_edit.errors[0]
    outside = plan_edits(tiny_repo, [Edit("../evil.py", "x", "y")])
    assert not outside.ok
    missing = plan_edits(tiny_repo, [Edit("pkg/nope.py", "x", "y")])
    assert "does not exist" in missing.errors[0]
    many = plan_edits(
        tiny_repo,
        [Edit("pkg/util.py", "a", "b"), Edit("pkg/stats.py", "a", "b"), Edit("pkg/__init__.py", "a", "b"), Edit("x.py", "a", "b")],
        limits=PatchLimits(max_files=3),
    )
    assert "limit is 3" in many.errors[0]
    big = plan_edits(tiny_repo, [Edit("pkg/util.py", OLD, NEW)], limits=PatchLimits(max_changed_lines=1))
    assert not big.ok and "limit is 1" in big.errors[0]


def test_multiple_edits_in_one_file_apply_in_order(tiny_repo: Path):
    plan = plan_edits(
        tiny_repo,
        [Edit("pkg/util.py", OLD, NEW), Edit("pkg/util.py", "return value\n", "return value  # ok\n")],
    )
    assert plan.ok and plan.files[0].after.count("return high") == 1 and "# ok" in plan.files[0].after


def test_write_plan_writes_atomically_and_preserves_crlf(tiny_repo: Path):
    path = tiny_repo / "pkg" / "util.py"
    path.write_bytes(path.read_text(encoding="utf-8").replace("\n", "\r\n").encode("utf-8"))
    plan = plan_edits(tiny_repo, [Edit("pkg/util.py", OLD, NEW)])  # LF snippets match CRLF files
    assert plan.ok
    written = write_plan(tiny_repo, plan)
    raw = path.read_bytes()
    assert written == [path.resolve()] and b"return high" in raw and b"\r\n" in raw
    assert raw.count(b"\n") == raw.count(b"\r\n")  # no mixed newlines
    assert not list(tiny_repo.rglob("*.fixmate.tmp"))


def test_write_plan_refuses_invalid_plans(tiny_repo: Path):
    with pytest.raises(ValueError):
        write_plan(tiny_repo, plan_edits(tiny_repo, []))


def test_diff_helpers():
    diff = make_diff("a.py", "x = 1\ny = 2\n", "x = 1\ny = 3\nz = 4\n")
    assert diff.startswith("--- a/a.py\n+++ b/a.py\n") and diff_stats(diff) == (2, 1)


# ------------------------------------------------------------------- hypotheses


@pytest.fixture
def index(tiny_repo: Path, settings: Settings, service_factory):
    return build_index("tiny", tiny_repo, settings, service_factory(FakeSIE()))[0]


def _context(index):
    info = parse_failure_text(FAILURE_TEXT, known_files=set(index.meta["files"]))
    hits = KeywordRetriever(index).retrieve("clamp value range", 5)
    return info, hits, [h.chunk for h in hits]


def _label(prompt: str, symbol: str) -> str:
    match = re.search(rf"\[(C\d+)\] [^\n]*::{re.escape(symbol)} ", prompt)
    assert match, f"{symbol} not in prompt"
    return match.group(1)


def _diagnosis_reply(prompt: str, **overrides):
    label = _label(prompt, "clamp")
    body = {
        "hypotheses": [
            {
                "chunk": label,
                "location_hint": "pkg/util.py clamp",
                "mechanism": "clamp returns low when value exceeds high",
                "evidence": [label],
                "confidence": 0.9,
            }
        ],
        "clarifying_questions": [],
    }
    body.update(overrides)
    return json.dumps(body)


def test_prompt_labels_snippets_and_includes_failure(index):
    info, hits, context = _context(index)
    prompt, labels = build_prompt(info, context)
    assert "assert 0 == 10" in prompt and "pkg/tests/test_util.py::test_clamp_upper" in prompt
    assert set(labels) == {f"C{i}" for i in range(1, len(context) + 1)}
    assert "```python" in prompt


def test_confident_grounded_hypothesis_proceeds(index):
    info, hits, context = _context(index)
    llm = FakeLLM(lambda messages, n: _diagnosis_reply(messages[1]["content"]))
    result = diagnose(llm, info, context, hits, set(), diagnosis_settings=DIAG, tuning=TUNING)
    top = result.top
    assert result.action == "proceed" and top is not None and top.grounded
    assert top.chunk.id == "pkg/util.py::clamp" and 0.7 < top.score <= 1.0
    assert result.usage.input_tokens == 100
    assert llm.schemas[0]["required"] == ["hypotheses", "clarifying_questions"]  # structured output requested


def test_traceback_frame_support_beats_retrieval_rank(index):
    info, hits, context = _context(index)
    prompt_label = lambda m: _label(m[1]["content"], "clamp")  # noqa: E731
    llm = FakeLLM(lambda m, n: _diagnosis_reply(m[1]["content"]))
    framed = diagnose(llm, info, context, hits, {"pkg/util.py::clamp"}, diagnosis_settings=DIAG, tuning=TUNING)
    unframed = diagnose(llm, info, context, hits, set(), diagnosis_settings=DIAG, tuning=TUNING)
    assert framed.top.retrieval_support == 1.0 and framed.top.score >= unframed.top.score
    assert prompt_label(llm.calls[0])


def test_hypothesis_outside_the_snippets_is_ungrounded_and_asks(index):
    info, hits, context = _context(index)
    reply = json.dumps(
        {
            "hypotheses": [
                {"chunk": "none", "location_hint": "maybe config.py", "mechanism": "unknown", "evidence": [], "confidence": 0.95}
            ],
            "clarifying_questions": ["Which config file does the test load?"],
        }
    )
    result = diagnose(FakeLLM(lambda m, n: reply), info, context, hits, set(), diagnosis_settings=DIAG, tuning=TUNING)
    assert result.action == "ask" and not result.top.grounded
    assert any("not in any retrieved" in r for r in result.reasons)
    assert result.questions == ["Which config file does the test load?"]


def test_invented_labels_are_not_trusted(index):
    info, hits, context = _context(index)
    reply = json.dumps(
        {
            "hypotheses": [
                {"chunk": "C99", "location_hint": "", "mechanism": "made up", "evidence": ["C98", "C97"], "confidence": 1.0}
            ],
            "clarifying_questions": [],
        }
    )
    result = diagnose(FakeLLM(lambda m, n: reply), info, context, hits, set(), diagnosis_settings=DIAG, tuning=TUNING)
    assert result.action == "ask" and not result.top.grounded and result.top.evidence == []
    assert result.questions  # default questions are supplied when the model gave none


def test_two_close_hypotheses_in_different_places_ask(index):
    info, hits, context = _context(index)

    def reply(messages, n):
        a, b = _label(messages[1]["content"], "clamp"), _label(messages[1]["content"], "normalise")
        return json.dumps(
            {
                "hypotheses": [
                    {"chunk": a, "location_hint": "", "mechanism": "m1", "evidence": [a], "confidence": 0.8},
                    {"chunk": b, "location_hint": "", "mechanism": "m2", "evidence": [b], "confidence": 0.78},
                ],
                "clarifying_questions": [],
            }
        )

    frames = {"pkg/util.py::clamp", "pkg/stats.py::normalise"}  # equal traceback support for both
    result = diagnose(FakeLLM(reply), info, context, hits, frames, diagnosis_settings=DIAG, tuning=TUNING)
    assert result.action == "ask" and any("nearly tied" in r for r in result.reasons)
    # With clearly different support the same pair is NOT a tie and the agent proceeds.
    separated = diagnose(FakeLLM(reply), info, context, hits, {"pkg/util.py::clamp"}, diagnosis_settings=DIAG, tuning=TUNING)
    assert separated.top.chunk.id == "pkg/util.py::clamp" and separated.top.score - separated.hypotheses[1].score >= DIAG.min_margin


def test_low_confidence_asks_even_when_grounded(index):
    info, hits, context = _context(index)
    llm = FakeLLM(lambda m, n: _diagnosis_reply(m[1]["content"], hypotheses=json.loads(_diagnosis_reply(m[1]["content"]))["hypotheses"]))
    strict = DiagnosisSettings(min_confidence=0.99, min_margin=0.1)
    assert diagnose(llm, info, context, hits, set(), diagnosis_settings=strict, tuning=TUNING).action == "ask"


def test_hypotheses_are_ranked_by_combined_score_not_model_order(index):
    info, hits, context = _context(index)

    def reply(messages, n):
        a, b = _label(messages[1]["content"], "normalise"), _label(messages[1]["content"], "clamp")
        return json.dumps(
            {
                "hypotheses": [
                    {"chunk": a, "location_hint": "", "mechanism": "weak", "evidence": [], "confidence": 0.3},
                    {"chunk": b, "location_hint": "", "mechanism": "strong", "evidence": [b], "confidence": 0.9},
                ],
                "clarifying_questions": [],
            }
        )

    result = diagnose(FakeLLM(reply), info, context, hits, set(), diagnosis_settings=DIAG, tuning=TUNING)
    assert [h.mechanism for h in result.hypotheses] == ["strong", "weak"] and [h.rank for h in result.hypotheses] == [1, 2]


def test_truncated_or_malformed_replies_raise(index):
    info, hits, context = _context(index)
    with pytest.raises(LLMError, match="cut off"):
        diagnose(FakeLLM(lambda m, n: ('{"hypotheses": [', "length")), info, context, hits, set(), diagnosis_settings=DIAG, tuning=TUNING)
    with pytest.raises(LLMError):
        diagnose(FakeLLM(lambda m, n: "not json"), info, context, hits, set(), diagnosis_settings=DIAG, tuning=TUNING)
    with pytest.raises(LLMError, match="hypotheses"):
        diagnose(FakeLLM(lambda m, n: '{"other": 1}'), info, context, hits, set(), diagnosis_settings=DIAG, tuning=TUNING)


def test_empty_hypothesis_list_asks():
    action, reasons, questions = decide([], [], DIAG)
    assert action == "ask" and reasons and questions


def test_score_formula_weights():
    from fixmate.debug.hypotheses import Hypothesis

    h = Hypothesis(1, None, "", "", [], confidence=1.0, grounded=True, evidence_fraction=1.0, retrieval_support=1.0)
    assert score_hypothesis(h) == pytest.approx(1.0)
    h.grounded = False
    assert score_hypothesis(h) == pytest.approx(0.8)  # an ungrounded hypothesis loses the evidence term


# ---------------------------------------------------------------------- patcher


def _patch_reply(old=OLD, new=NEW, path="pkg/util.py"):
    return json.dumps({"explanation": "return the upper bound", "edits": [{"path": path, "old": old, "new": new}]})


def _top(index):
    info, hits, context = _context(index)
    llm = FakeLLM(lambda m, n: _diagnosis_reply(m[1]["content"]))
    return info, diagnose(llm, info, context, hits, set(), diagnosis_settings=DIAG, tuning=TUNING).top


def test_patch_generation_validates_against_the_real_file(index, tiny_repo):
    info, top = _top(index)
    llm = FakeLLM(lambda m, n: _patch_reply())
    proposal = generate_patch(llm, info, top, tiny_repo, index.chunks, tuning=TUNING)
    assert proposal.ok and proposal.attempts == 1
    assert "+        return high" in proposal.plan.diff
    assert "return low" in llm.calls[0][1]["content"]  # the model saw the faulty source
    assert proposal.to_dict()["lines_added"] == 1


def test_patch_with_a_bad_old_text_is_retried_once_with_feedback(index, tiny_repo):
    info, top = _top(index)
    replies = [_patch_reply(old="    if value > hi:\n        return low"), _patch_reply()]
    llm = FakeLLM(lambda m, n: replies[n - 1])
    proposal = generate_patch(llm, info, top, tiny_repo, index.chunks, tuning=TUNING)
    assert proposal.ok and proposal.attempts == 2
    assert "rejected" in llm.calls[1][-1]["content"] and "not found" in llm.calls[1][-1]["content"]
    assert proposal.usage.input_tokens == 200  # both attempts are counted


def test_patch_that_stays_invalid_is_reported_not_looped(index, tiny_repo):
    info, top = _top(index)
    llm = FakeLLM(lambda m, n: _patch_reply(old="nothing matches this"))
    proposal = generate_patch(llm, info, top, tiny_repo, index.chunks, tuning=TUNING)
    assert not proposal.ok and proposal.attempts == 2 and len(llm.calls) == 2


def test_model_that_edits_a_test_is_refused(index, tiny_repo):
    info, top = _top(index)
    llm = FakeLLM(lambda m, n: _patch_reply(old="== 10", new="== 0", path="pkg/tests/test_util.py"))
    proposal = generate_patch(llm, info, top, tiny_repo, index.chunks, tuning=TUNING)
    assert not proposal.ok and any("not editable" in e for e in proposal.plan.errors)
    assert "== 10" in (tiny_repo / "pkg" / "tests" / "test_util.py").read_text(encoding="utf-8")


def test_empty_edit_list_is_a_failed_patch(index, tiny_repo):
    info, top = _top(index)
    llm = FakeLLM(lambda m, n: json.dumps({"explanation": "cannot see the fault", "edits": []}))
    proposal = generate_patch(llm, info, top, tiny_repo, index.chunks, tuning=TUNING)
    assert not proposal.ok and proposal.plan.errors == ["no edits were proposed"] and len(llm.calls) == 1


def test_patching_an_ungrounded_hypothesis_is_impossible(index, tiny_repo):
    from fixmate.debug.hypotheses import Hypothesis

    info, _ = _top(index)
    ghost = Hypothesis(1, None, "somewhere", "unknown", [], 0.9, False, 0.0, 0.0)
    with pytest.raises(LLMError, match="no code location"):
        generate_patch(FakeLLM(lambda m, n: "{}"), info, ghost, tiny_repo, index.chunks, tuning=TUNING)


# --------------------------------------------------------------------- pipeline


def _pipeline(tiny_repo, settings, service_factory, index, responder):
    backend = FakeSIE()
    service = service_factory(backend)
    llm = FakeLLM(responder)
    return DiagnosisPipeline(settings, service, index, llm, tiny_repo), backend, llm


def _scripted(messages, n):
    content = messages[1]["content"]
    if "Return JSON with \"hypotheses\"" in content:
        return _diagnosis_reply(content)
    return _patch_reply()


@pytest.mark.parametrize("arm", ["keyword", "dense", "rerank"])
def test_pipeline_runs_every_arm_end_to_end(arm, tiny_repo, settings, service_factory, index):
    pipeline, backend, llm = _pipeline(tiny_repo, settings, service_factory, index, _scripted)
    report = pipeline.run(FAILURE_TEXT, arm=arm)
    assert report.diagnosis.action == "proceed" and report.diagnosis.top.chunk.id == "pkg/util.py::clamp"
    assert report.patch is not None and report.patch.ok
    assert report.llm_usage.total == 240  # diagnosis + patch calls
    json.dumps(report.to_dict())  # the report must be JSON-serialisable
    kinds = [c[0] for c in backend.calls]
    if arm == "keyword":
        assert kinds == []  # the baseline makes no SIE calls at all
    else:
        assert "extract" in kinds and "encode" in kinds
    assert ("score" in kinds) is (arm == "rerank")


def test_pipeline_never_writes_to_the_repository(tiny_repo, settings, service_factory, index):
    before = {p: p.read_bytes() for p in tiny_repo.rglob("*.py")}
    pipeline, *_ = _pipeline(tiny_repo, settings, service_factory, index, _scripted)
    pipeline.run(FAILURE_TEXT, arm="rerank")
    assert {p: p.read_bytes() for p in tiny_repo.rglob("*.py")} == before


def test_pipeline_asks_instead_of_patching_when_unsure(tiny_repo, settings, service_factory, index):
    ghost = json.dumps(
        {"hypotheses": [{"chunk": "none", "location_hint": "?", "mechanism": "?", "evidence": [], "confidence": 0.9}],
         "clarifying_questions": ["Which input triggers this?"]}
    )
    pipeline, _, llm = _pipeline(tiny_repo, settings, service_factory, index, lambda m, n: ghost)
    report = pipeline.run(FAILURE_TEXT, arm="rerank")
    assert report.diagnosis.action == "ask" and report.patch is None and len(llm.calls) == 1
    assert report.diagnosis.questions == ["Which input triggers this?"]


def test_pipeline_can_skip_the_patch_and_reports_patch_errors(tiny_repo, settings, service_factory, index):
    pipeline, _, llm = _pipeline(tiny_repo, settings, service_factory, index, _scripted)
    assert pipeline.run(FAILURE_TEXT, arm="keyword", with_patch=False).patch is None
    broken = lambda m, n: _diagnosis_reply(m[1]["content"]) if n == 1 else "not json"  # noqa: E731
    pipeline2, *_ = _pipeline(tiny_repo, settings, service_factory, index, broken)
    report = pipeline2.run(FAILURE_TEXT, arm="keyword")
    assert report.patch is None and "JSON" in (report.patch_error or "")
