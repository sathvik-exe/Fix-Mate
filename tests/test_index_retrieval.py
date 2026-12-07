from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fixmate.config import Settings, load_settings
from fixmate.debug.failure_parser import parse_failure_text
from fixmate.errors import BudgetExceededError
from fixmate.repo.indexer import build_index, collect_repository, estimate_cost
from fixmate.repo.store import CodeIndex, IndexError_
from fixmate.retrieval.arms import ARM_NAMES, build_arm, build_context, frame_chunks
from fixmate.retrieval.keyword import BM25, KeywordRetriever
from fixmate.retrieval.query import build_query, tokenize_identifiers
from fixmate.sie.embed import CodeEmbedder
from fixmate.sie.rerank import ChunkReranker
from tests.conftest import FAILURE_TEXT
from tests.fakes import FakeSIE

EMBED, RERANK = "fake/embed", "fake/rerank"


@pytest.fixture
def built(tiny_repo: Path, settings: Settings, service_factory):
    backend = FakeSIE(credits_per_call=3)
    service = service_factory(backend)
    index, directory = build_index("tiny", tiny_repo, settings, service)
    return index, directory, backend, service


def _failure(index: CodeIndex):
    return parse_failure_text(FAILURE_TEXT, known_files=set(index.meta["files"]))


# ------------------------------------------------------------------- collection


def test_collect_excludes_tests_by_default_and_counts_everything(tiny_repo, settings):
    collected = collect_repository(tiny_repo, settings)
    assert {c.path for c in collected.chunks} == {"pkg/util.py", "pkg/stats.py"}  # __init__ has only an import
    assert all(c.kind != "module" for c in collected.chunks)
    assert collected.scan.test_files == 2
    assert collected.parse_errors == []


def test_unparseable_files_are_reported_not_fatal(tiny_repo, settings):
    (tiny_repo / "pkg" / "broken.py").write_text("def x(:\n", encoding="utf-8")
    collected = collect_repository(tiny_repo, settings)
    assert [path for path, _ in collected.parse_errors] == ["pkg/broken.py"]
    assert any(c.path == "pkg/util.py" for c in collected.chunks)


def test_cost_estimate_scales_with_text(tiny_repo, settings):
    chunks = collect_repository(tiny_repo, settings).chunks
    estimate = estimate_cost(chunks)
    assert estimate.chunks == len(chunks) and estimate.est_tokens > 0 and estimate.est_credits >= 1
    assert estimate_cost(chunks[:1]).est_tokens < estimate.est_tokens


# ------------------------------------------------------------------------ index


def test_build_index_embeds_every_chunk_and_saves(built, settings):
    index, directory, backend, service = built
    assert len(index.chunks) == index.embeddings.shape[0] > 0
    assert np.allclose(np.linalg.norm(index.embeddings, axis=1), 1.0, atol=1e-5)
    assert CodeIndex.exists(directory)
    assert index.meta["credits_spent"] == service.budget.spent > 0
    assert "pkg/tests/test_util.py" in index.meta["files"]  # tests are known files but not chunks
    assert index.get("pkg/util.py::clamp") is not None


def test_index_roundtrips_through_disk(built):
    index, directory, *_ = built
    loaded = CodeIndex.load(directory)
    assert [c.id for c in loaded.chunks] == [c.id for c in index.chunks]
    assert np.allclose(loaded.embeddings, index.embeddings)
    assert loaded.graph.callees_of("pkg/stats.py::normalise") == ["pkg/util.py::clamp"]
    assert loaded.graph.callers_of("pkg/util.py::clamp")


def test_existing_index_is_reused_without_sie_calls(built, tiny_repo, settings, service_factory):
    _, _, _, _ = built
    backend = FakeSIE()
    again, _ = build_index("tiny", tiny_repo, settings, service_factory(backend))
    assert backend.calls == [] and len(again.chunks) > 0


def test_forced_rebuild_is_free_thanks_to_the_embedding_cache(built, tiny_repo, settings, service_factory):
    index, _, backend, service = built
    calls_before = len(backend.calls)
    spent_before = service.budget.spent
    build_index("tiny", tiny_repo, settings, service, force=True)
    assert len(backend.calls) == calls_before and service.budget.spent == spent_before


def test_build_refuses_when_budget_cannot_cover_the_estimate(tiny_repo, settings, service_factory):
    backend = FakeSIE()
    service = service_factory(backend, limit=10)
    service.budget.record(op="earlier", model="m", credits=10)  # budget fully used
    with pytest.raises(BudgetExceededError):
        build_index("tiny", tiny_repo, settings, service)
    assert backend.calls == []  # refused before any paid call


def test_loading_a_missing_index_explains_what_to_do(tmp_path):
    with pytest.raises(IndexError_, match="python -m fixmate index"):
        CodeIndex.load(tmp_path / "missing")


def test_corrupt_index_is_detected(built):
    _, directory, *_ = built
    np.save(directory / "embeddings.npy", np.zeros((1, 4), dtype=np.float32))
    with pytest.raises(IndexError_, match="inconsistent"):
        CodeIndex.load(directory)


# ------------------------------------------------------------------- tokenising


def test_tokenizer_splits_snake_and_camel_case():
    tokens = set(tokenize_identifiers("shortest_path_length HTTPServerError self def"))
    assert {"shortest", "path", "length", "shortest_path_length", "http", "server", "httpservererror"} <= tokens
    assert "self" not in tokens and "def" not in tokens
    assert "error" not in tokens  # generic noise word


def test_bm25_ranks_the_matching_document_first_and_ignores_unknown_terms():
    docs = [["alpha", "beta"], ["gamma", "delta"], ["alpha", "alpha", "gamma"]]
    scores = BM25(docs).scores(["alpha", "zzz"])
    assert scores[2] > scores[0] > scores[1] == 0


# -------------------------------------------------------------------- retrieval


def test_keyword_arm_finds_the_planted_bug(built):
    index, *_ = built
    result = build_arm("keyword", index, load_settings(root=Path("."), environ={}, use_dotenv=False).retrieval).retrieve(
        _failure(index), 5
    )
    ids = [h.chunk.id for h in result.hits]
    assert ids[0] == "pkg/util.py::clamp"
    assert [h.rank for h in result.hits] == list(range(len(ids)))


def test_baseline_query_never_contains_sie_entities(built):
    index, *_ = built
    info = _failure(index)
    info.entities.append({"text": "SECRETENTITY", "label": "x", "score": 0.9})
    info.category = "wrong result"
    assert "SECRETENTITY" not in build_query(info, include_entities=False).keyword_text
    assert "SECRETENTITY" in build_query(info, include_entities=True).semantic_text


def test_dense_arm_uses_cosine_similarity_and_checks_the_model(built, settings, service_factory):
    index, _, backend, service = built
    embedder = CodeEmbedder(service, index.model)
    arm = build_arm("dense", index, settings.retrieval, embedder=embedder)
    hits = arm.retrieve(_failure(index), 4).hits
    assert len(hits) == 4 and hits[0].score >= hits[-1].score
    with pytest.raises(ValueError, match="differs from the index model"):
        build_arm("dense", index, settings.retrieval, embedder=CodeEmbedder(service, "other/model"))


def test_rerank_arm_reorders_dense_candidates_with_sie_score(built, settings):
    index, _, backend, service = built
    arm = build_arm(
        "rerank",
        index,
        settings.retrieval,
        embedder=CodeEmbedder(service, index.model),
        reranker=ChunkReranker(service, RERANK),
    )
    result = arm.retrieve(_failure(index), 3)
    assert [c[0] for c in backend.calls if c[0] == "score"] == ["score"]
    assert result.hits[0].chunk.id == "pkg/util.py::clamp"  # the fake reranker scores token overlap
    assert len(result.hits) == 3
    scores = [h.score for h in result.hits]
    assert scores == sorted(scores, reverse=True) and [h.rank for h in result.hits] == [0, 1, 2]


def test_unknown_arm_and_missing_dependencies_are_rejected(built, settings):
    index, *_ = built
    with pytest.raises(ValueError):
        build_arm("magic", index, settings.retrieval)
    with pytest.raises(ValueError):
        build_arm("dense", index, settings.retrieval)
    with pytest.raises(ValueError):
        build_arm("rerank", index, settings.retrieval, embedder=CodeEmbedder(None, "m"))  # type: ignore[arg-type]
    assert ARM_NAMES == ("keyword", "dense", "rerank")


# ----------------------------------------------------------------------- context


TRACEBACK_WITH_FRAME = """\
Traceback (most recent call last):
  File "pkg/stats.py", line 7, in normalise
    return [clamp(v, low, high) for v in values]
  File "pkg/util.py", line 6, in clamp
    if value < low:
TypeError: '<' not supported
"""


def test_frame_chunks_map_traceback_lines_to_functions(built):
    index, *_ = built
    info = parse_failure_text(TRACEBACK_WITH_FRAME, known_files=set(index.meta["files"]))
    assert [c.id for c in frame_chunks(info, index)] == ["pkg/util.py::clamp", "pkg/stats.py::normalise"]


def test_context_puts_frame_chunks_first_dedupes_and_respects_the_budget(built):
    index, *_ = built
    info = parse_failure_text(TRACEBACK_WITH_FRAME, known_files=set(index.meta["files"]))
    keyword = KeywordRetriever(index).retrieve("clamp normalise summary mean", 6)
    context = build_context(info, keyword, index, top_k=6, char_budget=100_000)
    assert [c.id for c in context[:2]] == ["pkg/util.py::clamp", "pkg/stats.py::normalise"]
    assert len({c.id for c in context}) == len(context)
    small = build_context(info, keyword, index, top_k=6, char_budget=1)
    assert len(small) == 1  # the first chunk is always kept, the rest do not fit
