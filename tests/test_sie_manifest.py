from __future__ import annotations

import json
from pathlib import Path

from fixmate.config import load_settings
from fixmate.sie.manifest import (
    FAIL,
    OK,
    WARN,
    check_models,
    find_model,
    probe_operations,
    write_manifest,
)
from tests.fakes import FakeSIE, served_models_for


def _models(tmp_path: Path):
    return load_settings(root=tmp_path, environ={}, use_dotenv=False).sie.models


def _by_role(checks):
    return {c.role: c for c in checks}


def test_all_roles_served_gives_no_failures(tmp_path):
    models = _models(tmp_path)
    checks = _by_role(check_models(served_models_for(models), models))
    assert all(c.status in (OK, WARN) for c in checks.values())
    assert checks["embed"].operation_check == "verified"
    assert checks["rerank"].operation_check == "verified"  # outputs=["score"]
    assert checks["extract"].operation_check == "verified"  # outputs=["json"]
    assert checks["chat_fallback"].status == OK
    assert checks["embed"].max_sequence_length == 512 and checks["embed"].dims == {"dense": 8}
    assert checks["chat_fallback"].context_length == 8192


def test_model_with_empty_outputs_is_reported_as_unverifiable(tmp_path):
    models = _models(tmp_path)
    served = served_models_for(models)
    for entry in served:
        if entry["name"] == models.rerank:
            entry["outputs"] = []
    check = _by_role(check_models(served, models))["rerank"]
    assert check.status == OK and check.operation_check == "unverifiable"


def test_reranker_without_score_output_fails(tmp_path):
    models = _models(tmp_path)
    served = served_models_for(models)
    for entry in served:
        if entry["name"] == models.rerank:
            entry["outputs"] = ["dense"]
    check = _by_role(check_models(served, models))["rerank"]
    assert check.status == FAIL and check.operation_check == "failed"


def test_missing_required_model_fails_and_missing_optional_warns(tmp_path):
    models = _models(tmp_path)
    served = served_models_for(models, skip=("rerank", "guard_alt"))
    checks = _by_role(check_models(served, models))
    assert checks["rerank"].status == FAIL
    assert checks["guard_alt"].status == WARN


def test_failed_model_state_is_a_failure(tmp_path):
    models = _models(tmp_path)
    served = served_models_for(models)
    for entry in served:
        if entry["name"] == models.embed:
            entry["state"] = "failed"
            entry["last_error"] = {"code": "GATED", "message": "x", "permanent": True}
    checks = _by_role(check_models(served, models))
    assert checks["embed"].status == FAIL
    assert "GATED" in checks["embed"].detail


def test_embedding_model_without_dense_output_fails(tmp_path):
    models = _models(tmp_path)
    served = served_models_for(models)
    for entry in served:
        if entry["name"] == models.embed:
            entry["outputs"] = ["sparse"]
    assert _by_role(check_models(served, models))["embed"].status == FAIL


def test_chat_model_without_tools_warns(tmp_path):
    models = _models(tmp_path)
    served = served_models_for(models)
    for entry in served:
        if entry["name"] == models.chat_fallback:
            entry["capabilities"]["tools"] = False
    assert _by_role(check_models(served, models))["chat_fallback"].status == WARN


def test_find_model_matches_case_insensitively_and_by_alias():
    served = [{"name": "Org/Model-A", "aliases": ["rerank-fast"]}]
    assert find_model(served, "org/model-a") is served[0]
    assert find_model(served, "rerank-fast") is served[0]
    assert find_model(served, "other") is None


def test_manifest_file_contains_metadata_but_no_secrets(tmp_path):
    models = _models(tmp_path)
    served = served_models_for(models)
    checks = check_models(served, models)
    path = tmp_path / "data" / "model_manifest.json"
    write_manifest(path, checks, served, sdk_version="0.11.6", endpoint_host="https://api.superlinked.com")
    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["served_model_count"] == len(served)
    assert {r["role"] for r in document["roles"]} == set(models.as_roles())
    assert "sk-" not in path.read_text(encoding="utf-8")


def test_probe_runs_one_call_per_primary_role_and_reports_credits(service_factory):
    models = load_settings(root=Path("."), environ={}, use_dotenv=False).sie.models
    backend = FakeSIE(credits_per_call=4)
    results = probe_operations(service_factory(backend), models)
    assert [r.role for r in results] == ["embed", "rerank", "extract"]
    assert all(r.ok for r in results)
    assert [r.credits for r in results] == [4, 4, 4]
    assert [c[0] for c in backend.calls] == ["encode", "score", "extract"]
