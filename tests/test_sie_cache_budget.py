from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fixmate.errors import BudgetExceededError
from fixmate.sie.budget import CreditBudget, CreditLedger
from fixmate.sie.cache import ResponseCache


def test_cache_roundtrip_preserves_numpy_arrays(tmp_path: Path):
    cache = ResponseCache(tmp_path)
    key = cache.key("encode", "m", {"text": "hello"})
    assert cache.get(key) == (False, None)
    cache.put(key, {"dense": np.arange(4, dtype=np.float32), "n": 3})
    hit, value = cache.get(key)
    assert hit
    assert value["dense"].dtype == np.float32
    assert value["dense"].tolist() == [0.0, 1.0, 2.0, 3.0]
    assert (cache.hits, cache.misses, cache.writes) == (1, 1, 1)


def test_cache_key_is_order_independent_and_sensitive_to_content():
    a = ResponseCache.key("op", "m", {"x": 1, "y": 2})
    b = ResponseCache.key("op", "m", {"y": 2, "x": 1})
    assert a == b
    assert a != ResponseCache.key("op", "m", {"x": 1, "y": 3})
    assert a != ResponseCache.key("op", "other-model", {"x": 1, "y": 2})
    assert a != ResponseCache.key("other-op", "m", {"x": 1, "y": 2})


def test_cache_key_rejects_non_json_payloads():
    with pytest.raises(TypeError):
        ResponseCache.key("op", "m", {"bad": object()})


def test_cache_can_store_none_values(tmp_path: Path):
    cache = ResponseCache(tmp_path)
    key = cache.key("op", "m", {})
    cache.put(key, None)
    assert cache.get(key) == (True, None)


def test_corrupt_cache_entry_is_a_miss_and_removed(tmp_path: Path):
    cache = ResponseCache(tmp_path)
    key = cache.key("op", "m", {"a": 1})
    cache.put(key, {"ok": True})
    path = tmp_path / key[:2] / f"{key}.bin"
    path.write_bytes(b"\xc1\xc1 not msgpack")
    assert cache.get(key) == (False, None)
    assert not path.exists()


def test_disabled_cache_never_stores(tmp_path: Path):
    cache = ResponseCache(tmp_path, enabled=False)
    key = cache.key("op", "m", {})
    cache.put(key, {"a": 1})
    assert cache.get(key) == (False, None)
    assert not any(tmp_path.rglob("*.bin"))


def test_ledger_persists_across_instances(tmp_path: Path):
    path = tmp_path / "ledger.jsonl"
    first = CreditLedger(path)
    first.record(op="encode", model="m", credits=7)
    first.record(op="score", model="m", credits=3)
    assert first.total == 10
    assert CreditLedger(path).total == 10


def test_ledger_skips_malformed_lines(tmp_path: Path):
    path = tmp_path / "ledger.jsonl"
    path.write_text('{"credits": 4}\nnot json\n{"credits": "x"}\n{"other": 1}\n', encoding="utf-8")
    ledger = CreditLedger(path)
    assert ledger.total == 4
    assert ledger.malformed_lines == 3


def test_budget_blocks_once_limit_is_reached(tmp_path: Path):
    ledger = CreditLedger(tmp_path / "ledger.jsonl")
    budget = CreditBudget(10, ledger)
    budget.check()
    budget.record(op="encode", model="m", credits=10)
    assert budget.remaining == 0
    with pytest.raises(BudgetExceededError) as exc:
        budget.check()
    assert "10" in str(exc.value)


def test_budget_rejects_non_positive_limit(tmp_path: Path):
    with pytest.raises(ValueError):
        CreditBudget(0, CreditLedger(tmp_path / "l.jsonl"))
