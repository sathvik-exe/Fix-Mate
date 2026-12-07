"""Configuration loading.

Secrets come only from the environment or the project's ``.env`` file. Real
environment variables win over ``.env`` values (the python-dotenv convention).
Non-secret settings live in ``fixmate/settings.yaml``.

Design notes:
  * Secrets are wrapped in :class:`Secret`, whose ``repr``/``str`` never shows
    the value, so an accidental ``print(settings)`` or log line cannot leak it.
  * :class:`Redactor` scrubs known secret values and common key shapes from any
    text before it reaches a log, an audit record or an error message.
  * ``load_settings`` takes the environment as an argument so tests never touch
    the developer's real ``.env`` or process environment.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml
from dotenv import dotenv_values

from fixmate.errors import ConfigError

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
DEFAULT_SETTINGS_FILE = PACKAGE_DIR / "settings.yaml"

ENV_SIE_API_KEY = "SIE_API_KEY"
ENV_SIE_BASE_URL = "SIE_BASE_URL"
ENV_SIE_MAX_CREDITS = "SIE_MAX_CREDITS"
ENV_LLM_PROVIDER = "LLM_PROVIDER"
ENV_LLM_MODEL = "LLM_MODEL"
ENV_LLM_BASE_URL = "LLM_BASE_URL"
ENV_LLM_API_KEY = "LLM_API_KEY"

SECRET_ENV_NAMES = (ENV_SIE_API_KEY, ENV_LLM_API_KEY)


class Secret:
    """A string that refuses to show itself. Call :meth:`reveal` to use it."""

    __slots__ = ("_value",)

    def __init__(self, value: str) -> None:
        self._value = value

    def reveal(self) -> str:
        return self._value

    def __repr__(self) -> str:
        return "Secret(***)"

    __str__ = __repr__

    def __bool__(self) -> bool:
        return bool(self._value)

    def __len__(self) -> int:
        return len(self._value)


_GENERIC_SECRET_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{8,}"),
    re.compile(r"(?i)((?:api[_-]?key|token|secret|password)[\"'\s:=]+)[A-Za-z0-9._\-]{8,}"),
)


class Redactor:
    """Replace known secret values and common key shapes with ``[REDACTED]``."""

    def __init__(self, secrets: Iterable[str] = ()) -> None:
        # Very short strings would redact ordinary text, so require 8+ chars.
        self._secrets = sorted({s for s in secrets if s and len(s) >= 8}, key=len, reverse=True)

    def __call__(self, text: str) -> str:
        for secret in self._secrets:
            text = text.replace(secret, "[REDACTED]")
        for pattern in _GENERIC_SECRET_PATTERNS:
            if pattern.groups:
                text = pattern.sub(r"\1[REDACTED]", text)
            else:
                text = pattern.sub("[REDACTED]", text)
        return text


@dataclass(frozen=True)
class SieModels:
    """Model IDs per role. IDs come from the official catalog; `doctor` verifies them."""

    embed: str
    embed_fallback: str
    rerank: str
    rerank_fallback: str
    extract: str
    classify: str
    guard: str
    guard_alt: str
    chat_fallback: str

    def as_roles(self) -> dict[str, str]:
        return {
            "embed": self.embed,
            "embed_fallback": self.embed_fallback,
            "rerank": self.rerank,
            "rerank_fallback": self.rerank_fallback,
            "extract": self.extract,
            "classify": self.classify,
            "guard": self.guard,
            "guard_alt": self.guard_alt,
            "chat_fallback": self.chat_fallback,
        }


@dataclass(frozen=True)
class SieSettings:
    api_key: Secret | None
    base_url: str | None
    read_timeout_s: float
    max_credits: int
    cache_enabled: bool
    batch_size: int
    expected_sdk_version: str
    models: SieModels


@dataclass(frozen=True)
class LlmSettings:
    provider: str | None
    model: str | None
    base_url: str | None
    api_key: Secret | None


@dataclass(frozen=True)
class RepoSettings:
    qualification_min_python_lines: int = 50000
    index_test_files: bool = False
    max_chunk_chars: int = 6000
    ignore_dirs: tuple[str, ...] = (".git", ".venv", "venv", "build", "dist", "node_modules", "__pycache__")


@dataclass(frozen=True)
class RetrievalSettings:
    candidates: int = 30
    rerank_top: int = 8
    top_k: int = 8
    context_chars: int = 14000
    use_instruction: bool = True


@dataclass(frozen=True)
class DiagnosisSettings:
    min_confidence: float = 0.55
    min_margin: float = 0.10


@dataclass(frozen=True)
class LlmTuning:
    max_output_tokens: int = 1800
    temperature: float = 0.0
    max_attempts: int = 3


@dataclass(frozen=True)
class RepoTestProfile:
    """Per-repository test settings (how to run pytest without installing the repository)."""

    noconftest: bool = False
    pytest_args: tuple[str, ...] = ()
    pythonpath: tuple[str, ...] = ()


@dataclass(frozen=True)
class SandboxSettings:
    timeout_s: int = 300
    max_output_chars: int = 20000
    trusted_repos: tuple[str, ...] = ()
    profiles: Mapping[str, RepoTestProfile] = field(default_factory=dict)

    def profile_for(self, repo: str) -> RepoTestProfile:
        return self.profiles.get(repo, RepoTestProfile())


@dataclass(frozen=True)
class AgentSettings:
    max_attempts: int = 2
    max_regression_files: int = 8
    guard_untrusted_text: bool = True


@dataclass(frozen=True)
class Settings:
    root: Path
    data_dir: Path
    sie: SieSettings
    llm: LlmSettings
    env_file_present: bool
    repo: RepoSettings = RepoSettings()
    retrieval: RetrievalSettings = RetrievalSettings()
    diagnosis: DiagnosisSettings = DiagnosisSettings()
    llm_tuning: LlmTuning = LlmTuning()
    sandbox: SandboxSettings = field(default_factory=SandboxSettings)
    agent: AgentSettings = AgentSettings()

    @property
    def repos_dir(self) -> Path:
        return self.data_dir / "repos"

    @property
    def indexes_dir(self) -> Path:
        return self.data_dir / "indexes"

    @property
    def runs_dir(self) -> Path:
        return self.data_dir / "runs"

    @property
    def workspaces_dir(self) -> Path:
        return self.data_dir / "workspaces"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "sie_cache"

    @property
    def ledger_path(self) -> Path:
        return self.data_dir / "sie_ledger.jsonl"

    @property
    def audit_dir(self) -> Path:
        return self.data_dir / "audit"

    @property
    def manifest_path(self) -> Path:
        return self.data_dir / "model_manifest.json"

    def secret_values(self) -> list[str]:
        values = []
        for secret in (self.sie.api_key, self.llm.api_key):
            if secret:
                values.append(secret.reveal())
        return values

    def redactor(self) -> Redactor:
        return Redactor(self.secret_values())


def _read_env(root: Path, environ: Mapping[str, str], use_dotenv: bool) -> tuple[dict[str, str], bool]:
    """Merge ``.env`` (lowest priority) with the real environment (highest).

    The .env file is parsed in memory by python-dotenv and never printed.
    """
    values: dict[str, str] = {}
    env_path = root / ".env"
    present = env_path.is_file()
    if use_dotenv and present:
        try:
            parsed = dotenv_values(env_path)
        except (OSError, UnicodeDecodeError) as exc:
            raise ConfigError(f"Could not read {env_path.name}: {type(exc).__name__}") from exc
        for key, value in parsed.items():
            if value:
                values[key] = value
    for key, value in environ.items():
        if value:
            values[key] = value
    return values, present


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
    except FileNotFoundError as exc:
        raise ConfigError(f"Settings file not found: {path}") from exc
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"Settings file {path.name} is unreadable: {type(exc).__name__}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"Settings file {path.name} must contain a mapping at the top level")
    return data


def _require(mapping: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in mapping:
        raise ConfigError(f"Missing setting '{where}.{key}' in settings.yaml")
    return mapping[key]


def _as_int(value: Any, name: str, *, minimum: int, maximum: int | None = None) -> int:
    try:
        number = int(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{name} must be an integer") from exc
    if number < minimum or (maximum is not None and number > maximum):
        bound = f">= {minimum}" if maximum is None else f"between {minimum} and {maximum}"
        raise ConfigError(f"{name} must be {bound}")
    return number


def _validate_base_url(url: str, name: str) -> str:
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ConfigError(f"{name} must be an http(s) URL")
    if parts.username or parts.password:
        raise ConfigError(f"{name} must not embed credentials")
    return url.rstrip("/")


def load_settings(
    *,
    root: Path | None = None,
    environ: Mapping[str, str] | None = None,
    settings_file: Path | None = None,
    use_dotenv: bool = True,
) -> Settings:
    """Load settings from settings.yaml plus environment / .env secrets."""
    root = (root or PROJECT_ROOT).resolve()
    env, env_present = _read_env(root, os.environ if environ is None else environ, use_dotenv)
    data = _load_yaml(settings_file or DEFAULT_SETTINGS_FILE)

    paths = data.get("paths", {}) or {}
    data_dir = Path(str(paths.get("data_dir", "data")))
    if not data_dir.is_absolute():
        data_dir = root / data_dir

    sie_raw = _require(data, "sie", "root")
    models_raw = _require(sie_raw, "models", "sie")
    try:
        models = SieModels(**{k: str(v) for k, v in models_raw.items()})
    except TypeError as exc:
        raise ConfigError(f"sie.models in settings.yaml is incomplete or has unknown roles: {exc}") from exc

    max_credits = _as_int(
        env.get(ENV_SIE_MAX_CREDITS, _require(sie_raw, "max_credits", "sie")),
        "SIE max credits",
        minimum=1,
    )
    base_url_raw = env.get(ENV_SIE_BASE_URL)
    sie = SieSettings(
        api_key=Secret(env[ENV_SIE_API_KEY]) if env.get(ENV_SIE_API_KEY) else None,
        base_url=_validate_base_url(base_url_raw, ENV_SIE_BASE_URL) if base_url_raw else None,
        read_timeout_s=float(_require(sie_raw, "read_timeout_s", "sie")),
        max_credits=max_credits,
        cache_enabled=bool(_require(sie_raw, "cache_enabled", "sie")),
        batch_size=_as_int(_require(sie_raw, "batch_size", "sie"), "sie.batch_size", minimum=1, maximum=100),
        expected_sdk_version=str(_require(sie_raw, "expected_sdk_version", "sie")),
        models=models,
    )

    llm_base = env.get(ENV_LLM_BASE_URL)
    llm = LlmSettings(
        provider=env.get(ENV_LLM_PROVIDER),
        model=env.get(ENV_LLM_MODEL),
        base_url=_validate_base_url(llm_base, ENV_LLM_BASE_URL) if llm_base else None,
        api_key=Secret(env[ENV_LLM_API_KEY]) if env.get(ENV_LLM_API_KEY) else None,
    )
    repo_raw = data.get("repo", {}) or {}
    retrieval_raw = data.get("retrieval", {}) or {}
    diagnosis_raw = data.get("diagnosis", {}) or {}
    llm_raw = data.get("llm", {}) or {}
    defaults_repo, defaults_ret = RepoSettings(), RetrievalSettings()
    repo = RepoSettings(
        qualification_min_python_lines=_as_int(
            repo_raw.get("qualification_min_python_lines", defaults_repo.qualification_min_python_lines),
            "repo.qualification_min_python_lines",
            minimum=1,
        ),
        index_test_files=bool(repo_raw.get("index_test_files", defaults_repo.index_test_files)),
        max_chunk_chars=_as_int(repo_raw.get("max_chunk_chars", defaults_repo.max_chunk_chars), "repo.max_chunk_chars", minimum=500),
        ignore_dirs=tuple(str(d) for d in repo_raw.get("ignore_dirs", defaults_repo.ignore_dirs)),
    )
    retrieval = RetrievalSettings(
        candidates=_as_int(retrieval_raw.get("candidates", defaults_ret.candidates), "retrieval.candidates", minimum=1, maximum=200),
        rerank_top=_as_int(retrieval_raw.get("rerank_top", defaults_ret.rerank_top), "retrieval.rerank_top", minimum=1, maximum=100),
        top_k=_as_int(retrieval_raw.get("top_k", defaults_ret.top_k), "retrieval.top_k", minimum=1, maximum=100),
        context_chars=_as_int(retrieval_raw.get("context_chars", defaults_ret.context_chars), "retrieval.context_chars", minimum=1000),
        use_instruction=bool(retrieval_raw.get("use_instruction", defaults_ret.use_instruction)),
    )
    diagnosis = DiagnosisSettings(
        min_confidence=float(diagnosis_raw.get("min_confidence", 0.55)),
        min_margin=float(diagnosis_raw.get("min_margin", 0.10)),
    )
    tuning = LlmTuning(
        max_output_tokens=_as_int(llm_raw.get("max_output_tokens", 1800), "llm.max_output_tokens", minimum=64),
        temperature=float(llm_raw.get("temperature", 0)),
        max_attempts=_as_int(llm_raw.get("max_attempts", 3), "llm.max_attempts", minimum=1, maximum=10),
    )
    sandbox_raw = data.get("sandbox", {}) or {}
    agent_raw = data.get("agent", {}) or {}
    profiles = {
        str(name): RepoTestProfile(
            noconftest=bool((spec or {}).get("noconftest", False)),
            pytest_args=tuple(str(a) for a in (spec or {}).get("pytest_args", ())),
            pythonpath=tuple(str(p) for p in (spec or {}).get("pythonpath", ())),
        )
        for name, spec in (sandbox_raw.get("profiles", {}) or {}).items()
    }
    sandbox = SandboxSettings(
        timeout_s=_as_int(sandbox_raw.get("timeout_s", 300), "sandbox.timeout_s", minimum=1, maximum=3600),
        max_output_chars=_as_int(sandbox_raw.get("max_output_chars", 20000), "sandbox.max_output_chars", minimum=1000),
        trusted_repos=tuple(str(r) for r in sandbox_raw.get("trusted_repos", ())),
        profiles=profiles,
    )
    agent = AgentSettings(
        max_attempts=_as_int(agent_raw.get("max_attempts", 2), "agent.max_attempts", minimum=1, maximum=5),
        max_regression_files=_as_int(agent_raw.get("max_regression_files", 8), "agent.max_regression_files", minimum=0, maximum=50),
        guard_untrusted_text=bool(agent_raw.get("guard_untrusted_text", True)),
    )
    return Settings(
        root=root,
        data_dir=data_dir,
        sie=sie,
        llm=llm,
        env_file_present=env_present,
        repo=repo,
        retrieval=retrieval,
        diagnosis=diagnosis,
        llm_tuning=tuning,
        sandbox=sandbox,
        agent=agent,
    )
