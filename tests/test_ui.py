"""Frontend/backend tests: a real uvicorn server on localhost, the real Streamlit script run
headlessly with AppTest, talking to it over HTTP. Fake SIE/LLM, real git and pytest."""

from __future__ import annotations

import dataclasses
import shutil
import socket
import threading
import time
from pathlib import Path

import pytest
import uvicorn
from streamlit.testing.v1 import AppTest

from fixmate.api.main import create_app
from fixmate.api.service import FixMateService
from fixmate.repo.indexer import build_index
from fixmate.ui.client import ApiError, FixMateApi
from tests.conftest import FAILURE_TEXT
from tests.fakes import GOOD_NEW, GOOD_OLD, FakeLLM, FakeSIE, diagnosis_reply, patch_reply

APP = str(Path(__file__).resolve().parents[1] / "fixmate" / "ui" / "app.py")


def responder(messages, n):
    content = messages[1]["content"]
    if 'Return JSON with "hypotheses"' in content:
        return diagnosis_reply(content)
    return patch_reply(GOOD_OLD, GOOD_NEW)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def live_api(settings, git_repo, service_factory, monkeypatch):
    settings = dataclasses.replace(settings, sandbox=dataclasses.replace(settings.sandbox, trusted_repos=("tiny",)))
    registered = settings.repos_dir / "tiny"
    registered.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(git_repo, registered)
    sie = service_factory(FakeSIE())
    build_index("tiny", registered, settings, sie)
    service = FixMateService(settings, sie_factory=lambda: sie, llm_factory=lambda s: FakeLLM(responder), approval_poll_s=0.05)
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(create_app(service), host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 20
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.05)
    url = f"http://127.0.0.1:{port}"
    monkeypatch.setenv("FIXMATE_API_URL", url)
    yield url
    server.should_exit = True
    thread.join(timeout=10)


def test_client_reports_an_unreachable_api_clearly():
    with pytest.raises(ApiError, match="cannot reach"):
        FixMateApi(f"http://127.0.0.1:{free_port()}", timeout_s=2).health()


def test_client_round_trips_over_real_http(live_api):
    api = FixMateApi(live_api)
    assert api.health()["status"] == "ok"
    assert [r["name"] for r in api.repos()] == ["tiny"]
    hits = api.retrieve("tiny", FAILURE_TEXT, "keyword", 3)["hits"]
    assert hits[0]["chunk_id"] == "pkg/util.py::clamp"
    with pytest.raises(ApiError) as exc:
        api.qualify("missing")
    assert exc.value.status == 404


def test_dashboard_renders_against_the_live_api(live_api):
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any("SIE" in m.value for m in at.sidebar.markdown)
    assert at.sidebar.selectbox[0].value == "tiny"
    assert at.header[0].value == "Diagnose a failure"


def test_dashboard_diagnoses_and_shows_hypotheses_and_the_diff(live_api):
    at = AppTest.from_file(APP, default_timeout=90).run()
    at.text_area[0].input(FAILURE_TEXT).run()
    diagnose = next(b for b in at.button if b.label == "Diagnose")
    diagnose.click().run()
    assert not at.exception
    assert any("clamp" in m.value for m in at.markdown)
    diffs = [c.value for c in at.code if c.language == "diff"]
    assert diffs and "+        return high" in diffs[0]
    assert any("proceed" in s.value for s in at.success)


def test_dashboard_approval_flow_end_to_end(live_api):
    api = FixMateApi(live_api)
    run_id = api.start_run(repo="tiny", base="HEAD", failing_tests=["pkg/tests/test_util.py::test_clamp_upper"])["run_id"]
    deadline = time.monotonic() + 90
    while api.run(run_id)["status"] != "awaiting_approval" and time.monotonic() < deadline:
        time.sleep(0.2)
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.radio[0].set_value("Approvals").run()
    assert not at.exception
    assert any("+        return high" in c.value for c in at.code)
    next(b for b in at.button if b.label == "Approve").click().run()
    deadline = time.monotonic() + 90
    while api.run(run_id)["status"] not in ("fixed", "error", "verification_failed") and time.monotonic() < deadline:
        time.sleep(0.2)
    run = api.run(run_id)
    assert run["status"] == "fixed" and run["attempts"][0]["approval"]["reviewer"] == "dashboard-user"
    assert run["original_unchanged"] is True


def test_dashboard_shows_an_offline_message_when_the_api_is_down(monkeypatch):
    monkeypatch.setenv("FIXMATE_API_URL", f"http://127.0.0.1:{free_port()}")
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert any("API offline" in e.value for e in at.sidebar.error)
