"""API tests: real FastAPI app over HTTP (TestClient), real git + pytest, fake SIE and LLM."""

from __future__ import annotations

import dataclasses
import json
import shutil
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fixmate.api.main import create_app
from fixmate.api.service import FixMateService
from fixmate.repo.indexer import build_index
from tests.conftest import FAILURE_TEXT, SENTINEL_KEY, git
from tests.fakes import GOOD_NEW, GOOD_OLD, FakeLLM, FakeSIE, diagnosis_reply, patch_reply

FAILING = "pkg/tests/test_util.py::test_clamp_upper"


def responder(messages, n):
    content = messages[1]["content"]
    if 'Return JSON with "hypotheses"' in content:
        return diagnosis_reply(content)
    return patch_reply(GOOD_OLD, GOOD_NEW)


@pytest.fixture
def api(settings, git_repo, service_factory):
    settings = dataclasses.replace(settings, sandbox=dataclasses.replace(settings.sandbox, trusted_repos=("tiny",)))
    registered = settings.repos_dir / "tiny"
    registered.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(git_repo, registered)
    sie = service_factory(FakeSIE())
    build_index("tiny", registered, settings, sie)
    service = FixMateService(settings, sie_factory=lambda: sie, llm_factory=lambda s: FakeLLM(responder), approval_poll_s=0.05)
    with TestClient(create_app(service)) as client:
        yield client, settings, registered


def wait_for(client, run_id, predicate, timeout=90):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        data = client.get(f"/api/runs/{run_id}").json()
        if predicate(data):
            return data
        time.sleep(0.2)
    raise AssertionError(f"run {run_id} did not reach the expected state: {data}")


def test_health_and_status_never_expose_keys(api):
    client, *_ = api
    assert client.get("/health").json()["status"] == "ok"
    status = client.get("/api/status").json()
    assert status["sie_key_set"] is True and status["llm"]["inference"] == "sie"
    assert SENTINEL_KEY not in json.dumps(status) and "restricted-local" in status["isolation"]


def test_repositories_are_listed_and_qualified(api):
    client, *_ = api
    repos = client.get("/api/repos").json()
    assert [r["name"] for r in repos] == ["tiny"] and repos[0]["trusted"] and repos[0]["indexed_commits"]
    q = client.get("/api/repos/tiny/qualify").json()
    assert q["qualifies"] is False and q["scan"]["python_files"] == 6  # honest: the toy repo is far below 50k lines
    assert client.post("/api/repos", json={"name": "tiny", "url": "https://example.com/x.git"}).json()["status"] == "already registered"


@pytest.mark.parametrize("name", ["../etc", "a b", "-x"])
def test_invalid_repository_names_are_rejected(api, name):
    client, *_ = api
    assert client.post("/api/repos", json={"name": name, "url": "https://example.com/x.git"}).status_code == 422


def test_unknown_repository_is_404(api):
    client, *_ = api
    response = client.get("/api/repos/nope/qualify")
    assert response.status_code == 404 and "not registered" in response.json()["detail"]


def test_retrieval_endpoint_returns_ranked_code(api):
    client, *_ = api
    for arm in ("keyword", "dense", "rerank"):
        body = client.post("/api/retrieve", json={"repo": "tiny", "failure_text": FAILURE_TEXT, "arm": arm, "k": 3}).json()
        assert body["arm"] == arm and len(body["hits"]) == 3 and body["hits"][0]["rank"] == 1
    keyword = client.post("/api/retrieve", json={"repo": "tiny", "failure_text": FAILURE_TEXT, "arm": "keyword"}).json()
    assert keyword["hits"][0]["chunk_id"] == "pkg/util.py::clamp" and "return low" in keyword["hits"][0]["code"]
    assert keyword["sie_usage"]["calls"] == 0  # the baseline never calls SIE


def test_diagnosis_endpoint_returns_hypotheses_evidence_and_a_patch_without_writing(api):
    client, _, repo = api
    before = (repo / "pkg" / "util.py").read_bytes()
    body = client.post("/api/diagnose", json={"repo": "tiny", "failure_text": FAILURE_TEXT, "arm": "rerank"}).json()
    assert body["diagnosis"]["action"] == "proceed" and body["diagnosis"]["hypotheses"][0]["symbol"] == "clamp"
    assert body["patch"]["ok"] and "+        return high" in body["patch"]["diff"]
    assert any(e["symbol"] == "clamp" for e in body["evidence"]) and body["llm"]["inference"] == "sie"
    assert (repo / "pkg" / "util.py").read_bytes() == before


def test_oversized_or_empty_failure_text_is_rejected(api):
    client, *_ = api
    assert client.post("/api/diagnose", json={"repo": "tiny", "failure_text": ""}).status_code == 422
    assert client.post("/api/diagnose", json={"repo": "tiny", "failure_text": "x" * 200_001}).status_code == 422


def test_full_repair_run_waits_for_ui_approval_then_verifies(api):
    client, _, repo = api
    started = client.post("/api/runs", json={"repo": "tiny", "base": "HEAD", "failing_tests": [FAILING]})
    assert started.status_code == 202
    run_id = started.json()["run_id"]
    waiting = wait_for(client, run_id, lambda d: d["status"] == "awaiting_approval")
    pending = waiting["pending_approval"]["request"]
    assert "+        return high" in pending["diff"] and pending["diff_sha256"]
    assert [a["request"]["id"] for a in client.get("/api/approvals").json()] == [pending["id"]]
    assert "return low" in (repo / "pkg" / "util.py").read_text(encoding="utf-8")  # nothing applied yet

    answered = client.post(f"/api/approvals/{pending['id']}", json={"approved": True, "reviewer": "ui-test", "comment": "ok"})
    assert answered.json()["status"] == "approved"
    done = wait_for(client, run_id, lambda d: d["status"] in ("fixed", "error", "verification_failed"))
    assert done["status"] == "fixed", done.get("reason")
    attempt = done["attempts"][0]
    assert attempt["approval"]["reviewer"] == "ui-test" and attempt["target_run"]["status"] == "passed"
    assert done["original_unchanged"] is True and "return low" in (repo / "pkg" / "util.py").read_text(encoding="utf-8")
    assert any("patch applied" in line for line in done["progress"])

    audit = client.get(f"/api/runs/{run_id}/audit").json()
    events = [r["event"] for r in audit["records"]]
    assert audit["valid"] and "approval.decision" in events and "file.modified" in events
    assert SENTINEL_KEY not in json.dumps(audit)
    assert any(r["run_id"] == run_id and r["status"] == "fixed" for r in client.get("/api/runs").json())
    # answering twice is a conflict
    assert client.post(f"/api/approvals/{pending['id']}", json={"approved": False, "reviewer": "x"}).status_code == 409


def test_rejected_run_never_modifies_anything(api):
    client, _, repo = api
    run_id = client.post("/api/runs", json={"repo": "tiny", "base": "HEAD", "failing_tests": [FAILING]}).json()["run_id"]
    pending = wait_for(client, run_id, lambda d: d["status"] == "awaiting_approval")["pending_approval"]["request"]
    client.post(f"/api/approvals/{pending['id']}", json={"approved": False, "reviewer": "ui-test", "comment": "no"})
    done = wait_for(client, run_id, lambda d: d["status"] == "rejected")
    assert done["original_unchanged"] is True and not done["final_diff"]
    events = [r["event"] for r in client.get(f"/api/runs/{run_id}/audit").json()["records"]]
    assert "file.modified" not in events and git(repo, "status", "--porcelain") == ""


@pytest.mark.parametrize("bad", [["--rootdir=/"], ["-x"], [""]])
def test_run_submission_rejects_option_injection(api, bad):
    client, *_ = api
    assert client.post("/api/runs", json={"repo": "tiny", "base": "HEAD", "failing_tests": bad}).status_code == 422


def test_run_submission_rejects_bad_refs(api):
    client, *_ = api
    assert client.post("/api/runs", json={"repo": "tiny", "base": "--output=x", "failing_tests": [FAILING]}).status_code == 422
    assert client.post("/api/runs", json={"repo": "tiny", "base": "no-such-ref", "failing_tests": [FAILING]}).status_code == 400


def test_test_execution_endpoint_runs_in_a_disposable_worktree(api):
    client, settings, repo = api
    result = client.post("/api/tests", json={"repo": "tiny", "commit": "HEAD", "targets": ["pkg/tests/test_util.py"]}).json()
    assert result["status"] == "failed" and result["counts"]["failed"] == 1 and result["counts"]["passed"] == 2
    assert result["failures"][0]["nodeid"] == FAILING and "restricted-local" in result["isolation"]
    assert list(settings.workspaces_dir.iterdir()) == []


def test_tests_are_refused_for_untrusted_repositories(api):
    _, settings, _ = api
    service = FixMateService(dataclasses.replace(settings, sandbox=dataclasses.replace(settings.sandbox, trusted_repos=())))
    with TestClient(create_app(service)) as other:
        response = other.post("/api/tests", json={"repo": "tiny", "commit": "HEAD", "targets": ["pkg/tests/test_util.py"]})
    assert response.status_code == 400 and "trusted_repos" in response.json()["detail"]


def test_index_endpoint_requires_a_configured_admin_token(api, monkeypatch):
    client, *_ = api
    monkeypatch.delenv("FIXMATE_ADMIN_TOKEN", raising=False)
    assert client.post("/api/repos/tiny/index").status_code == 503  # disabled when no token is configured
    monkeypatch.setenv("FIXMATE_ADMIN_TOKEN", "correct-admin-token-123")
    assert client.post("/api/repos/tiny/index").status_code == 401
    assert client.post("/api/repos/tiny/index", headers={"X-Admin-Token": "wrong"}).status_code == 401
    assert client.post("/api/repos/../etc/index", headers={"X-Admin-Token": "correct-admin-token-123"}).status_code in (400, 404)


def test_index_endpoint_builds_the_index_with_the_existing_indexer_then_retrieval_works(api, monkeypatch):
    client, settings, repo = api
    monkeypatch.setenv("FIXMATE_ADMIN_TOKEN", "correct-admin-token-123")
    shutil.rmtree(settings.indexes_dir / "tiny")  # start from "registered but not indexed"
    missing = client.post("/api/retrieve", json={"repo": "tiny", "failure_text": FAILURE_TEXT, "arm": "rerank"})
    assert missing.status_code == 404 and "no index" in missing.json()["detail"]
    assert client.get("/api/repos/tiny/index").json()["indexed_at_head"] is False

    started = client.post("/api/repos/tiny/index", headers={"X-Admin-Token": "correct-admin-token-123"})
    assert started.status_code == 202
    deadline = time.monotonic() + 60
    while (status := client.get("/api/repos/tiny/index").json())["status"] in ("queued", "running") and time.monotonic() < deadline:
        time.sleep(0.1)
    assert status["status"] == "done" and status["indexed_at_head"] is True and status["chunks"] > 0, status
    assert "correct-admin-token-123" not in json.dumps(status)  # the admin token is never echoed back

    hits = client.post("/api/retrieve", json={"repo": "tiny", "failure_text": FAILURE_TEXT, "arm": "rerank"}).json()["hits"]
    assert hits and any(h["chunk_id"] == "pkg/util.py::clamp" for h in hits)


def test_cases_and_benchmarks_endpoints(api):
    client, settings, _ = api
    assert client.get("/api/benchmarks").json() == []
    assert client.get("/api/benchmarks/latest").status_code == 404
    result_dir = settings.root / "evaluation" / "results" / "20260101-000000"
    result_dir.mkdir(parents=True)
    summary = {"config": {"stages": ["retrieval"], "arms": ["keyword"], "repeats": 1}, "cases": [], "retrieval": {}}
    (result_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (result_dir / "retrieval.jsonl").write_text(json.dumps({"case_id": "c", "arm": "keyword", "rank": 1}) + "\n", encoding="utf-8")
    assert client.get("/api/benchmarks").json()[0]["id"] == "20260101-000000"
    latest = client.get("/api/benchmarks/latest").json()
    assert latest["retrieval_rows"][0]["rank"] == 1 and latest["end_to_end_rows"] == []
    assert client.get("/api/benchmarks/..%2F..").status_code == 404
    assert client.get("/api/cases").json() == []
