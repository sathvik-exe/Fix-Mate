"""Which API base URL the dashboard uses, in every configuration."""

from __future__ import annotations

import httpx
import pytest

from fixmate.ui import client as client_module
from fixmate.ui.client import DEFAULT_URL, PRODUCTION_URL, FixMateApi, resolve_api_url


@pytest.fixture(autouse=True)
def clean(monkeypatch, tmp_path):
    monkeypatch.delenv("FIXMATE_API_URL", raising=False)
    monkeypatch.setattr(client_module, "_secret_api_url", lambda: None)
    monkeypatch.setattr(client_module, "STREAMLIT_CLOUD_SRC", tmp_path / "not-on-cloud")


def test_local_development_defaults_to_localhost():
    assert resolve_api_url() == DEFAULT_URL == "http://127.0.0.1:8000"


def test_streamlit_cloud_defaults_to_the_production_backend(monkeypatch, tmp_path):
    cloud = tmp_path / "mount-src"
    cloud.mkdir()
    monkeypatch.setattr(client_module, "STREAMLIT_CLOUD_SRC", cloud)
    assert resolve_api_url() == PRODUCTION_URL == "https://fix-mate-cioh.onrender.com"


def test_streamlit_secret_is_used(monkeypatch):
    monkeypatch.setattr(client_module, "_secret_api_url", lambda: "https://from-secrets.example.com/")
    assert resolve_api_url() == "https://from-secrets.example.com"


def test_environment_beats_secrets_and_explicit_beats_everything(monkeypatch):
    monkeypatch.setattr(client_module, "_secret_api_url", lambda: "https://from-secrets.example.com")
    monkeypatch.setenv("FIXMATE_API_URL", " https://from-env.example.com/ ")
    assert resolve_api_url() == "https://from-env.example.com"
    assert resolve_api_url("https://explicit.example.com") == "https://explicit.example.com"


def test_every_request_and_the_health_check_use_the_configured_url(monkeypatch):
    monkeypatch.setenv("FIXMATE_API_URL", PRODUCTION_URL)
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(200, json=[] if request.url.path.endswith(("repos", "approvals")) else {"status": "ok"})

    api = FixMateApi()
    api._http = httpx.Client(base_url=api.base_url, transport=httpx.MockTransport(handler))
    api.health()
    api.status()
    api.repos()
    api.approvals()
    assert api.base_url == PRODUCTION_URL
    assert seen and all(url.startswith(PRODUCTION_URL + "/") for url in seen)
    assert seen[0] == PRODUCTION_URL + "/health"


def test_real_secret_lookup_without_a_secrets_file_returns_none(monkeypatch, tmp_path):
    monkeypatch.undo()  # the real _secret_api_url, outside a Streamlit app run
    monkeypatch.chdir(tmp_path)  # no .streamlit/secrets.toml here
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    assert client_module._secret_api_url() is None
