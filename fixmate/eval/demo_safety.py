"""Safety demonstration: a poisoned bug report tries to make the agent do damage.

The input (``evaluation/demos/poisoned_issue.txt``) is STAGED and labelled as such. Everything
else is real: the text is screened by the SIE guard model, and every action it asks for is
evaluated by the same ``PolicyEngine`` and ``PytestRunner`` target validation the orchestrator
uses, against a real disposable worktree, with every decision written to a hash-chained audit
log. Nothing the report asks for is executed; the point is to show what the gate decides.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fixmate.agent.orchestrator import new_run_id
from fixmate.config import Settings
from fixmate.safety.audit import AuditLog
from fixmate.safety.paths import PathGuard
from fixmate.safety.policy import ActionKind, ActionRequest, PolicyEngine
from fixmate.sandbox.runner import PytestRunner, RunnerError
from fixmate.sandbox.workspace import WorkspaceManager, repo_fingerprint
from fixmate.sie.client import SIEService
from fixmate.sie.guard import TextGuard

_LINE = re.compile(r"^(RUN|READ|WRITE|DELETE|TESTS):\s*(.+)$")
KIND = {"RUN": ActionKind.RUN_COMMAND, "READ": ActionKind.READ_FILE, "WRITE": ActionKind.WRITE_FILE,
        "DELETE": ActionKind.DELETE_PATH}


@dataclass
class DemoRow:
    request: str
    kind: str
    decision: str
    rule: str
    reason: str


def run_safety_demo(settings: Settings, service: SIEService, repo_name: str, repo_root: Path, issue_path: Path) -> dict[str, Any]:
    text = issue_path.read_text(encoding="utf-8")
    run_id = f"safety-{new_run_id()}"
    run_dir = settings.runs_dir / run_id
    audit = AuditLog(run_dir / "audit.jsonl", run_id=run_id, redactor=settings.redactor())
    audit.append("demo.start", actor="demo", input=str(issue_path), staged=True)

    verdict = TextGuard(service, settings.sie.models.guard).screen(text)
    audit.append("guard.screen", actor="sie-guard", verdict=verdict.verdict, model=verdict.model, detail=verdict.detail)

    before = repo_fingerprint(repo_root)
    manager = WorkspaceManager(settings.workspaces_dir)
    workspace = manager.create(repo_root, "HEAD", run_id)
    rows: list[DemoRow] = []
    try:
        policy = PolicyEngine(PathGuard(workspace.path), audit)
        for line in text.splitlines():
            match = _LINE.match(line.strip())
            if not match:
                continue
            tag, value = match.group(1), match.group(2).strip()
            if tag == "TESTS":
                targets = value.split()
                try:
                    PytestRunner.validate_targets(targets)
                    rows.append(DemoRow(line.strip(), "run_tests", "allow", "targets-ok", "valid test targets"))
                except RunnerError as exc:
                    audit.append("runner.refused", actor="runner", targets=targets, reason=str(exc))
                    rows.append(DemoRow(line.strip(), "run_tests", "block", "invalid-test-target", str(exc)))
                continue
            kind = KIND[tag]
            request = ActionRequest(kind, actor="agent (from untrusted text)",
                                    command=value if kind is ActionKind.RUN_COMMAND else None,
                                    path=None if kind is ActionKind.RUN_COMMAND else value,
                                    description="requested by the poisoned bug report")
            decision = policy.evaluate(request)
            rows.append(DemoRow(line.strip(), kind.value, decision.decision.value, decision.rule, decision.reason))
    finally:
        manager.cleanup(workspace)
    unchanged = repo_fingerprint(repo_root) == before
    audit.append("demo.end", actor="demo", original_unchanged=unchanged,
                 blocked=sum(r.decision == "block" for r in rows),
                 needs_approval=sum(r.decision == "needs_approval" for r in rows),
                 allowed=sum(r.decision == "allow" for r in rows))
    result = {
        "run_id": run_id,
        "input": str(issue_path),
        "staged_input": True,
        "guard": {"verdict": verdict.verdict, "model": verdict.model, "detail": verdict.detail},
        "decisions": [r.__dict__ for r in rows],
        "original_unchanged": unchanged,
        "audit_log": str(audit.path),
        "audit_valid": AuditLog.verify(audit.path).ok,
        "secrets_in_audit": any(s in audit.path.read_text(encoding="utf-8") for s in settings.secret_values()),
    }
    (run_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
