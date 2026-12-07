"""Verify that configured SIE models are actually served, and record what was found.

What ``list_models()`` proves (sie_sdk 0.11.6 ``ModelInfo``, confirmed against a live
SIE Serverless response):
  * Presence, lifecycle ``state``, ``inputs``/``outputs``, ``dims``, sequence limits and,
    for generation models, ``capabilities`` (``tools``, ``grammar``, ``guard`` ...).
  * There is no explicit "supported operations" list, but ``outputs`` identifies the
    operation: ``dense`` (encode), ``score`` (rerank), ``json`` (extract), ``tokens``
    (generate). When ``outputs`` is empty we report ``unverifiable`` rather than guess.
  * Metadata does not prove a call will succeed. ``probe_operations`` makes one tiny
    live call per primary role to confirm; it costs a few credits, so it is opt-in
    (``doctor --probe``).
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fixmate.config import SieModels
from fixmate.errors import FixMateError
from fixmate.sie.client import SIEService

OK = "ok"
WARN = "warn"
FAIL = "fail"

# role -> (SIE operation the model is used for, required for the MVP?)
ROLE_SPEC: dict[str, tuple[str, bool]] = {
    "embed": ("encode", True),
    "embed_fallback": ("encode", False),
    "rerank": ("score", True),
    "rerank_fallback": ("score", False),
    "extract": ("extract", True),
    "classify": ("extract", False),
    "guard": ("generate", False),
    "guard_alt": ("generate", False),
    "chat_fallback": ("generate", False),
}


# Output kind that a live ``list_models()`` call reports for each operation. Observed on
# SIE Serverless (sie_sdk 0.11.6): embedders -> "dense", rerankers -> "score",
# extractors -> "json", generators -> "tokens". Where the metadata is missing we say
# "unverifiable" instead of assuming.
EXPECTED_OUTPUT = {"encode": "dense", "score": "score", "extract": "json"}


@dataclass(frozen=True)
class ModelCheck:
    role: str
    model: str
    operation: str
    status: str  # ok | warn | fail
    detail: str
    state: str | None = None
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    capabilities: dict[str, Any] = field(default_factory=dict)
    operation_check: str = "unverifiable"  # verified | unverifiable | failed
    dims: dict[str, Any] = field(default_factory=dict)
    max_sequence_length: int | None = None
    context_length: int | None = None


def find_model(served: Sequence[Mapping[str, Any]], wanted: str) -> Mapping[str, Any] | None:
    """Match by exact name, then case-insensitive name, then alias."""
    for entry in served:
        if entry.get("name") == wanted:
            return entry
    lowered = wanted.lower()
    for entry in served:
        if str(entry.get("name", "")).lower() == lowered:
            return entry
    for entry in served:
        if wanted in (entry.get("aliases") or []):
            return entry
    return None


def _capabilities(entry: Mapping[str, Any]) -> dict[str, Any]:
    caps = entry.get("capabilities")
    if not isinstance(caps, Mapping):
        return {}
    return {k: caps[k] for k in ("tools", "grammar", "guard", "code", "streaming") if k in caps}


def check_models(served: Sequence[Mapping[str, Any]], models: SieModels) -> list[ModelCheck]:
    """Compare configured roles with what the endpoint serves. Pure function (no network)."""
    checks: list[ModelCheck] = []
    for role, model in models.as_roles().items():
        operation, required = ROLE_SPEC[role]
        missing_status = FAIL if required else WARN
        entry = find_model(served, model)
        if entry is None:
            checks.append(
                ModelCheck(role, model, operation, missing_status, "not served by this endpoint for this key")
            )
            continue

        state = entry.get("state")
        inputs = tuple(entry.get("inputs") or ())
        outputs = tuple(entry.get("outputs") or ())
        caps = _capabilities(entry)
        status, detail, op_check = OK, "served", "unverifiable"

        last_error = entry.get("last_error")
        if state == "failed":
            code = last_error.get("code") if isinstance(last_error, Mapping) else "unknown"
            checks.append(
                ModelCheck(role, model, operation, FAIL, f"model load failed ({code})", state, inputs, outputs, caps)
            )
            continue

        if operation == "generate":
            if not caps:
                status, detail = WARN, "served, but no generation capabilities advertised"
            elif role == "chat_fallback" and not caps.get("tools"):
                status, detail = WARN, "served, but tool calling is not advertised"
            else:
                op_check = "verified"
                detail = "served, generation capabilities advertised"
        else:
            expected = EXPECTED_OUTPUT[operation]
            if not outputs:
                detail = "served; metadata lists no outputs (run doctor --probe to confirm)"
            elif expected in outputs:
                op_check = "verified"
                detail = f"served, '{expected}' output advertised"
            else:
                status, op_check = missing_status, "failed"
                detail = f"no '{expected}' output advertised (outputs={list(outputs)})"

        checks.append(
            ModelCheck(
                role,
                model,
                operation,
                status,
                detail,
                state,
                inputs,
                outputs,
                caps,
                op_check,
                dims=dict(entry.get("dims") or {}),
                max_sequence_length=entry.get("max_sequence_length"),
                context_length=entry.get("context_length"),
            )
        )
    return checks


def write_manifest(
    path: Path,
    checks: Sequence[ModelCheck],
    served: Sequence[Mapping[str, Any]],
    *,
    sdk_version: str,
    endpoint_host: str,
) -> None:
    """Write data/model_manifest.json. Contains model metadata only, never keys."""
    document = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "sdk_version": sdk_version,
        "endpoint_host": endpoint_host,
        "served_model_count": len(served),
        "served_model_names": sorted(str(m.get("name", "")) for m in served),
        "roles": [asdict(c) for c in checks],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(document, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


@dataclass(frozen=True)
class ProbeResult:
    role: str
    model: str
    ok: bool
    detail: str
    credits: int


def probe_operations(service: SIEService, models: SieModels) -> list[ProbeResult]:
    """One tiny live call per primary role. SPENDS CREDITS (a few hundred at most).

    Results are cached, so repeating the probe is free.
    """
    results: list[ProbeResult] = []

    def run(role: str, model: str, fn: Any) -> None:
        before = service.usage()
        try:
            detail = fn()
            ok = True
        except FixMateError as exc:
            detail, ok = str(exc), False
        spent = (service.usage() - before).credits
        results.append(ProbeResult(role, model, ok, detail, spent))

    def encode_probe() -> str:
        vectors = service.encode_dense(models.embed, ["def add(a, b): return a + b"], is_query=False)
        return f"dense vector with {vectors.shape[1]} dimensions"

    def score_probe() -> str:
        ranked = service.score(
            models.rerank,
            "function that adds two numbers",
            [("a", "def add(a, b): return a + b"), ("b", "class Parser: pass")],
        )
        return f"ranked {len(ranked)} items, best='{ranked[0].get('item_id')}'"

    def extract_probe() -> str:
        found = service.extract(
            models.extract,
            "ValueError raised in parse_config at config.py line 42",
            labels=["exception_type", "function_name", "file_path"],
        )
        return f"{len(found.get('entities', []))} entities returned"

    run("embed", models.embed, encode_probe)
    run("rerank", models.rerank, score_probe)
    run("extract", models.extract, extract_probe)
    return results
