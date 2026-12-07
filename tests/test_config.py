from __future__ import annotations

from pathlib import Path

import pytest

from fixmate.config import Redactor, Secret, load_settings
from fixmate.errors import ConfigError

KEY = "sk-sie-ABCDEFGH12345678"


def test_secret_never_reveals_itself():
    secret = Secret(KEY)
    assert KEY not in repr(secret)
    assert KEY not in str(secret)
    assert KEY not in f"{secret}"
    assert secret.reveal() == KEY


def test_settings_repr_does_not_leak_keys(tmp_path: Path):
    settings = load_settings(root=tmp_path, environ={"SIE_API_KEY": KEY, "LLM_API_KEY": "llm-key-ZZZZZZZZ99"}, use_dotenv=False)
    text = repr(settings)
    assert KEY not in text
    assert "llm-key-ZZZZZZZZ99" not in text


def test_defaults_without_environment(tmp_path: Path):
    settings = load_settings(root=tmp_path, environ={}, use_dotenv=False)
    assert settings.sie.api_key is None
    assert settings.sie.base_url is None
    assert settings.sie.max_credits == 300000
    assert settings.sie.models.embed == "Qwen/Qwen3-Embedding-4B"
    assert settings.data_dir == tmp_path / "data"
    assert settings.ledger_path == tmp_path / "data" / "sie_ledger.jsonl"


def test_env_overrides_budget_and_base_url(tmp_path: Path):
    settings = load_settings(
        root=tmp_path,
        environ={"SIE_MAX_CREDITS": "42", "SIE_BASE_URL": "http://localhost:8080/"},
        use_dotenv=False,
    )
    assert settings.sie.max_credits == 42
    assert settings.sie.base_url == "http://localhost:8080"


@pytest.mark.parametrize("value", ["0", "-5", "abc", "1.5"])
def test_invalid_budget_is_rejected(tmp_path: Path, value: str):
    with pytest.raises(ConfigError):
        load_settings(root=tmp_path, environ={"SIE_MAX_CREDITS": value}, use_dotenv=False)


@pytest.mark.parametrize("url", ["ftp://example.com", "not a url", "https://user:pw@example.com"])
def test_invalid_base_url_is_rejected(tmp_path: Path, url: str):
    with pytest.raises(ConfigError):
        load_settings(root=tmp_path, environ={"SIE_BASE_URL": url}, use_dotenv=False)


def test_dotenv_is_read_and_real_environment_wins(tmp_path: Path):
    (tmp_path / ".env").write_text("SIE_API_KEY=from-dotenv-1234\nSIE_MAX_CREDITS=10\n", encoding="utf-8")
    settings = load_settings(root=tmp_path, environ={"SIE_MAX_CREDITS": "20"})
    assert settings.env_file_present
    assert settings.sie.api_key is not None and settings.sie.api_key.reveal() == "from-dotenv-1234"
    assert settings.sie.max_credits == 20  # environment beats .env


def test_dotenv_ignored_when_disabled(tmp_path: Path):
    (tmp_path / ".env").write_text("SIE_API_KEY=from-dotenv-1234\n", encoding="utf-8")
    settings = load_settings(root=tmp_path, environ={}, use_dotenv=False)
    assert settings.sie.api_key is None


def test_missing_settings_file_is_a_config_error(tmp_path: Path):
    with pytest.raises(ConfigError):
        load_settings(root=tmp_path, environ={}, settings_file=tmp_path / "nope.yaml", use_dotenv=False)


def test_redactor_removes_known_and_generic_secrets():
    redact = Redactor(["custom-secret-value"])
    text = "key=custom-secret-value other sk-sie-AAAAAAAAAAAA and Bearer abcdefghijkl1234"
    cleaned = redact(text)
    assert "custom-secret-value" not in cleaned
    assert "sk-sie-AAAAAAAAAAAA" not in cleaned
    assert "abcdefghijkl1234" not in cleaned
    assert "[REDACTED]" in cleaned


def test_redactor_ignores_short_values():
    assert Redactor(["abc"])("abc def") == "abc def"
