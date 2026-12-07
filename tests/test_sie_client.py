from __future__ import annotations

import numpy as np
import pytest
from sie_sdk import SIEError

from fixmate.config import Redactor
from fixmate.errors import BudgetExceededError, SIEServiceError
from fixmate.sie.budget import CreditBudget, CreditLedger
from fixmate.sie.cache import ResponseCache
from fixmate.sie.client import SIEService
from tests.fakes import DIMS, FakeSIE, fake_vector

MODEL = "fake/embed"


def test_encode_returns_vectors_in_input_order(service_factory, fake_sie):
    service = service_factory(fake_sie)
    rows = service.encode(MODEL, ["alpha", "beta"])
    assert [r["dense"].shape for r in rows] == [(DIMS,), (DIMS,)]
    assert np.allclose(rows[0]["dense"], fake_vector("alpha"))
    assert np.allclose(rows[1]["dense"], fake_vector("beta"))


def test_encode_cache_prevents_repeat_calls_and_credits(service_factory, fake_sie):
    service = service_factory(fake_sie)
    service.encode(MODEL, ["a", "b", "c"])
    assert len(fake_sie.calls) == 1
    before = service.usage()
    service.encode(MODEL, ["a", "b", "c"])
    assert len(fake_sie.calls) == 1  # fully served from cache
    delta = service.usage() - before
    assert delta.cache_hits == 3 and delta.calls == 0 and delta.credits == 0
    assert service.budget.spent == 5


def test_encode_only_requests_cache_misses(service_factory, fake_sie):
    service = service_factory(fake_sie)
    service.encode(MODEL, ["a", "b"])
    service.encode(MODEL, ["a", "b", "c"])
    assert fake_sie.calls == [("encode", MODEL, 2), ("encode", MODEL, 1)]


def test_encode_deduplicates_identical_texts(service_factory, fake_sie):
    service = service_factory(fake_sie)
    rows = service.encode(MODEL, ["same", "same", "other"])
    assert fake_sie.calls == [("encode", MODEL, 2)]
    assert np.allclose(rows[0]["dense"], rows[1]["dense"])


def test_encode_batches_and_counts_credits_once_per_request(service_factory, fake_sie):
    service = service_factory(fake_sie, batch_size=2)
    service.encode(MODEL, ["a", "b", "c", "d", "e"])
    assert [c[2] for c in fake_sie.calls] == [2, 2, 1]
    assert service.usage().credits == 15  # 3 requests x 5 credits, not 5 items x 5
    assert service.budget.spent == 15


def test_query_and_document_encodings_are_cached_separately(service_factory, fake_sie):
    service = service_factory(fake_sie)
    service.encode(MODEL, ["x"], is_query=True)
    service.encode(MODEL, ["x"], is_query=False)
    assert len(fake_sie.calls) == 2


def test_encode_dense_stacks_float32_matrix(service_factory, fake_sie):
    matrix = service_factory(fake_sie).encode_dense(MODEL, ["a", "b", "c"])
    assert matrix.shape == (3, DIMS)
    assert matrix.dtype == np.float32


def test_encode_empty_input_makes_no_call(service_factory, fake_sie):
    assert service_factory(fake_sie).encode(MODEL, []) == []
    assert fake_sie.calls == []


def test_budget_is_enforced_before_the_call(service_factory):
    backend = FakeSIE(credits_per_call=5)
    service = service_factory(backend, limit=5)
    service.encode(MODEL, ["a"])  # spends exactly the budget
    with pytest.raises(BudgetExceededError):
        service.encode(MODEL, ["b"])
    assert len(backend.calls) == 1  # the second call never reached the backend


def test_cached_results_are_free_even_when_budget_is_exhausted(service_factory):
    backend = FakeSIE(credits_per_call=5)
    service = service_factory(backend, limit=5)
    service.encode(MODEL, ["a"])
    assert len(service.encode(MODEL, ["a"])) == 1


def test_sdk_errors_are_wrapped_and_redacted(tmp_path):
    secret = "sk-sie-LEAKYSECRET123456"
    backend = FakeSIE(fail_with=SIEError(f"boom with key {secret}"))
    service = SIEService(
        backend,
        cache=ResponseCache(tmp_path / "c"),
        budget=CreditBudget(100, CreditLedger(tmp_path / "l.jsonl")),
        redactor=Redactor([secret]),
    )
    with pytest.raises(SIEServiceError) as exc:
        service.encode(MODEL, ["a"])
    assert secret not in str(exc.value)
    assert exc.value.kind == "SIEError"
    assert service.budget.spent == 0  # a failed call is not ledgered


def test_incomplete_batch_is_detected(service_factory):
    class ShortBackend(FakeSIE):
        def encode(self, model, items, **kwargs):
            return super().encode(model, items, **kwargs)[:-1]

    with pytest.raises(SIEServiceError):
        service_factory(ShortBackend()).encode(MODEL, ["a", "b"])


def test_unmetered_backend_is_counted_not_charged(service_factory):
    backend = FakeSIE(include_request_metadata=False)
    service = service_factory(backend)
    service.encode(MODEL, ["a"])
    usage = service.usage()
    assert usage.unmetered_calls == 1 and usage.credits == 0


def test_score_sorts_best_first_and_caches(service_factory, fake_sie):
    service = service_factory(fake_sie)
    items = [("a", "parse json config file"), ("b", "render html table"), ("c", "json config parser error")]
    ranked = service.score("fake/rerank", "json config parser", items)
    assert [r["item_id"] for r in ranked][0] in {"a", "c"}
    assert [r["rank"] for r in ranked] == [0, 1, 2]
    again = service.score("fake/rerank", "json config parser", items)
    assert again == ranked
    assert len(fake_sie.calls) == 1


def test_score_with_no_items_makes_no_call(service_factory, fake_sie):
    assert service_factory(fake_sie).score("fake/rerank", "q", []) == []
    assert fake_sie.calls == []


def test_extract_returns_entities_and_caches(service_factory, fake_sie):
    service = service_factory(fake_sie)
    text = "Traceback: ValueError raised in parse()"
    first = service.extract("fake/extract", text, labels=["exception_type"])
    assert first["entities"][0]["text"] == "ValueError"
    assert "request" not in first
    service.extract("fake/extract", text, labels=["exception_type"])
    assert len(fake_sie.calls) == 1


def test_chat_is_not_cached_unless_requested(service_factory, fake_sie):
    service = service_factory(fake_sie)
    messages = [{"role": "user", "content": "hi"}]
    service.chat("fake/chat", messages)
    service.chat("fake/chat", messages)
    assert len(fake_sie.calls) == 2
    service.chat("fake/chat", messages, cache=True, temperature=0)
    service.chat("fake/chat", messages, cache=True, temperature=0)
    assert len(fake_sie.calls) == 3
    reply = service.chat("fake/chat", messages, cache=True, temperature=0)
    assert reply["usage"]["total_tokens"] == 11


def test_list_models_errors_are_wrapped(tmp_path):
    backend = FakeSIE(fail_with=SIEError("down"))
    service = SIEService(
        backend,
        cache=ResponseCache(tmp_path / "c"),
        budget=CreditBudget(100, CreditLedger(tmp_path / "l.jsonl")),
    )
    with pytest.raises(SIEServiceError):
        service.list_models()
