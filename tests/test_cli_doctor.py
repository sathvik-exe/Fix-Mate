from __future__ import annotations

import io
import json
import subprocess
from pathlib import Path

from sie_sdk import SIEError

from fixmate.cli import main, run_doctor
from fixmate.config import load_settings
from fixmate.safety.audit import AuditLog
from tests.conftest import SENTINEL_KEY
from tests.fakes import FakeSIE, served_models_for


def _run(settings, backend=None, **kwargs) -> tuple[int, str]:
    out = io.StringIO()
    code = run_doctor(settings, backend=backend, out=out, **kwargs)
    return code, out.getvalue()


def test_doctor_passes_with_all_models_served(settings):
    backend = FakeSIE(served=served_models_for(settings.sie.models))
    code, text = _run(settings, backend)
    assert code == 0, text
    assert "SIE_API_KEY: set" in text
    assert "models served" in text
    assert "policy self-test" in text
    assert "[FAIL]" not in text
    assert backend.calls == []  # list_models only: no paid call


def test_doctor_never_prints_the_api_key(settings):
    backend = FakeSIE(served=served_models_for(settings.sie.models))
    _, text = _run(settings, backend)
    assert SENTINEL_KEY not in text
    assert "sk-sie-" not in text


def test_doctor_writes_manifest_without_secrets(settings):
    backend = FakeSIE(served=served_models_for(settings.sie.models))
    _run(settings, backend)
    raw = settings.manifest_path.read_text(encoding="utf-8")
    document = json.loads(raw)
    assert document["served_model_count"] == len(backend.served)
    assert SENTINEL_KEY not in raw


def test_doctor_no_manifest_flag(settings):
    backend = FakeSIE(served=served_models_for(settings.sie.models))
    _run(settings, backend, write_manifest_file=False)
    assert not settings.manifest_path.exists()


def test_doctor_fails_when_a_required_model_is_missing(settings):
    backend = FakeSIE(served=served_models_for(settings.sie.models, skip=("rerank",)))
    code, text = _run(settings, backend)
    assert code == 1
    assert "[FAIL]" in text and settings.sie.models.rerank in text


def test_doctor_reports_missing_api_key_without_calling_sie(tmp_path: Path):
    settings = load_settings(root=tmp_path, environ={}, use_dotenv=False)
    backend = FakeSIE()
    code, text = _run(settings, backend=None)
    assert code == 1
    assert "SIE_API_KEY: not set" in text
    assert backend.calls == []


def test_doctor_reports_sie_connection_errors_without_leaking(settings):
    backend = FakeSIE(fail_with=SIEError(f"unauthorized for {SENTINEL_KEY}"))
    code, text = _run(settings, backend)
    assert code == 1
    assert "SIE" in text and SENTINEL_KEY not in text


def test_doctor_reports_missing_git(settings):
    backend = FakeSIE(served=served_models_for(settings.sie.models))
    code, text = _run(settings, backend, which=lambda name: None)
    assert code == 1
    assert "git executable not found" in text


def test_doctor_reports_git_not_a_repository_as_warning(settings):
    def fake_run(cmd, **kwargs):
        if "rev-parse" in cmd:
            return subprocess.CompletedProcess(cmd, 128, stdout="", stderr="fatal")
        return subprocess.CompletedProcess(cmd, 0, stdout="git version 9.9.9\n", stderr="")

    backend = FakeSIE(served=served_models_for(settings.sie.models))
    _, text = _run(settings, backend, which=lambda name: f"/bin/{name}", run=fake_run)
    assert "git version 9.9.9" in text
    assert "[WARN] project repository: not a git repository" in text


def test_doctor_probe_spends_only_through_the_service(settings):
    backend = FakeSIE(served=served_models_for(settings.sie.models), credits_per_call=3)
    code, text = _run(settings, backend, probe=True)
    assert "SIE probe" in text
    assert [c[0] for c in backend.calls] == ["encode", "score", "extract"]
    assert "credits 3" in text
    assert code in (0, 1)


def test_budget_command_reports_spent_credits(settings):
    from fixmate.cli import _cmd_budget
    from fixmate.sie.budget import CreditLedger

    CreditLedger(settings.ledger_path).record(op="encode", model="m", credits=250)
    out = io.StringIO()
    # `main` loads settings from the real project root, so call the helper with our settings instead.
    assert _cmd_budget(settings, out) == 0
    assert "spent 250 of 1000" in out.getvalue()


def test_audit_verify_command(tmp_path: Path):
    log = AuditLog(tmp_path / "a.jsonl")
    log.append("x")
    out = io.StringIO()
    assert main(["audit-verify", str(tmp_path / "a.jsonl")], out=out) == 0
    assert "valid: 1 records" in out.getvalue()
    (tmp_path / "a.jsonl").write_text("garbage\n", encoding="utf-8")
    out = io.StringIO()
    assert main(["audit-verify", str(tmp_path / "a.jsonl")], out=out) == 1
