from __future__ import annotations

import json
from pathlib import Path

import pytest

from fixmate.config import Redactor
from fixmate.errors import AuditError
from fixmate.safety.audit import GENESIS_HASH, AuditLog


def test_records_chain_together(tmp_path: Path):
    log = AuditLog(tmp_path / "audit.jsonl", run_id="run-1")
    first = log.append("run.start", actor="orchestrator", case="c1")
    second = log.append("tool.call", tool="search")
    assert first["seq"] == 1 and first["prev_hash"] == GENESIS_HASH
    assert second["seq"] == 2 and second["prev_hash"] == first["hash"]
    result = AuditLog.verify(log.path)
    assert result.ok and result.records == 2


def test_new_instance_continues_the_existing_chain(tmp_path: Path):
    path = tmp_path / "audit.jsonl"
    AuditLog(path).append("a")
    resumed = AuditLog(path)
    record = resumed.append("b")
    assert record["seq"] == 2
    assert AuditLog.verify(path).ok


def test_editing_a_record_is_detected(tmp_path: Path):
    path = tmp_path / "audit.jsonl"
    log = AuditLog(path)
    log.append("one", value=1)
    log.append("two", value=2)
    log.append("three", value=3)
    lines = path.read_text(encoding="utf-8").splitlines()
    tampered = json.loads(lines[1])
    tampered["data"]["value"] = 999
    lines[1] = json.dumps(tampered, sort_keys=True, separators=(",", ":"))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    result = AuditLog.verify(path)
    assert not result.ok
    assert result.bad_seq == 2 and "hash mismatch" in (result.error or "")


def test_deleting_a_record_is_detected(tmp_path: Path):
    path = tmp_path / "audit.jsonl"
    log = AuditLog(path)
    for name in ("one", "two", "three"):
        log.append(name)
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join([lines[0], lines[2]]) + "\n", encoding="utf-8")
    assert not AuditLog.verify(path).ok


def test_cannot_append_to_a_broken_log(tmp_path: Path):
    path = tmp_path / "audit.jsonl"
    AuditLog(path).append("one")
    path.write_text(path.read_text(encoding="utf-8").replace('"event":"one"', '"event":"ONE"'), encoding="utf-8")
    with pytest.raises(AuditError):
        AuditLog(path)


def test_secrets_are_redacted_before_hashing(tmp_path: Path):
    secret = "sk-sie-TOPSECRET123456"
    log = AuditLog(tmp_path / "audit.jsonl", redactor=Redactor([secret]))
    log.append("tool.call", command=f"curl -H 'Authorization: {secret}'", nested={"k": [secret]})
    text = (tmp_path / "audit.jsonl").read_text(encoding="utf-8")
    assert secret not in text
    assert AuditLog.verify(tmp_path / "audit.jsonl").ok


def test_non_json_values_are_serialised(tmp_path: Path):
    log = AuditLog(tmp_path / "audit.jsonl")
    record = log.append("x", path=tmp_path, blob=b"abc", items={"b", "a"}, obj=object())
    assert record["data"]["blob"] == "<3 bytes>"
    assert record["data"]["items"] == ["'a'", "'b'"] or record["data"]["items"] == ["a", "b"]
    assert AuditLog.verify(tmp_path / "audit.jsonl").ok


def test_verify_missing_file_reports_failure(tmp_path: Path):
    assert not AuditLog.verify(tmp_path / "missing.jsonl").ok
