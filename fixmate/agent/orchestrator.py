"""The autonomous repair loop: reproduce -> diagnose -> patch -> approve -> apply -> verify.

Guarantees, enforced in code rather than by prompt:

  * Nothing is edited until a human approved the exact diff (SHA-256 bound) and the edit then
    happens only inside a disposable git worktree, never in the original repository.
  * Test code only runs for repositories on the ``sandbox.trusted_repos`` list, because the
    runner is a restricted LOCAL runner, not a sandbox (see ``sandbox/runner.py``).
  * Success means: the originally failing test now passes AND no test that passed before the
    patch fails after it, both measured by pytest in the workspace. A model's opinion never counts.
  * Strict limits: at most ``max_attempts`` diagnose/patch/verify cycles, then stop. The agent also
    stops when the diagnosis is uncertain (asks the developer), when the failure cannot be
    reproduced, when a human rejects the patch, and when the SIE credit budget is exhausted.
  * Every command, policy decision, approval, file modification and test result is written to a
    hash-chained audit log with secrets redacted.
"""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

from fixmate.agent.diagnose import DiagnosisPipeline
from fixmate.agent.verify import regression_targets
from fixmate.config import Settings
from fixmate.errors import BudgetExceededError, FixMateError
from fixmate.llm.base import LLMClient
from fixmate.repair.edits import PatchPlan, revert_plan, write_plan
from fixmate.repo.store import CodeIndex
from fixmate.safety.approval import ApprovalDecision, ApprovalRequest, Approver, diff_digest
from fixmate.safety.audit import AuditLog
from fixmate.safety.paths import PathGuard
from fixmate.safety.policy import ActionKind, ActionRequest, PolicyEngine
from fixmate.sandbox.results import FAILED, GOOD_OUTCOMES, PASSED, RunResult, compare
from fixmate.sandbox.runner import ISOLATION_LABEL, PytestRunner
from fixmate.sandbox.workspace import Workspace, WorkspaceManager, repo_fingerprint, resolve_commit
from fixmate.sie.client import SIEService
from fixmate.sie.guard import TextGuard

Progress = Callable[[str], None]
FEEDBACK_CHARS = 2500


class RunStatus(str, Enum):
    FIXED = "fixed"
    NEEDS_INFO = "needs_info"  # diagnosis uncertain: the agent asked instead of patching
    REJECTED = "rejected"  # a human refused the patch
    NOT_REPRODUCED = "not_reproduced"
    VERIFICATION_FAILED = "verification_failed"  # attempts used up without a verified fix
    PATCH_FAILED = "patch_failed"  # no valid patch could be produced
    REFUSED = "refused"  # repository not trusted for the restricted runner
    BUDGET_STOPPED = "budget_stopped"
    ERROR = "error"


@dataclass(frozen=True)
class FixRequest:
    base_ref: str
    failing_tests: tuple[str, ...]
    arm: str = "rerank"
    overlay_commit: str | None = None
    overlay_paths: tuple[str, ...] = ()
    max_attempts: int | None = None
    keep_workspace: bool = False
    failure_text: str | None = None


@dataclass
class Attempt:
    number: int
    outcome: str = "pending"
    note: str = ""
    diagnosis: dict[str, Any] | None = None
    patch: dict[str, Any] | None = None
    approval: dict[str, Any] | None = None
    baseline: dict[str, Any] | None = None
    target_run: dict[str, Any] | None = None
    regression_run: dict[str, Any] | None = None
    regressions: list[str] = field(default_factory=list)
    fixed_tests: list[str] = field(default_factory=list)


@dataclass
class FixResult:
    run_id: str
    status: RunStatus
    reason: str
    run_dir: Path
    audit_path: Path
    isolation: str = ISOLATION_LABEL
    reproduction: dict[str, Any] | None = None
    attempts: list[Attempt] = field(default_factory=list)
    questions: list[str] = field(default_factory=list)
    guard: dict[str, Any] | None = None
    final_diff: str = ""
    patch_file: str | None = None
    workspace_path: str | None = None
    original_unchanged: bool | None = None
    llm_input_tokens: int = 0
    llm_output_tokens: int = 0
    sie_calls: int = 0
    sie_cache_hits: int = 0
    sie_credits: int = 0

    def to_dict(self) -> dict[str, Any]:
        data = {k: v for k, v in self.__dict__.items() if k not in ("attempts", "run_dir", "audit_path")}
        data["status"] = self.status.value
        data["run_dir"] = str(self.run_dir)
        data["audit_path"] = str(self.audit_path)
        data["attempts"] = [a.__dict__ for a in self.attempts]
        return data


def new_run_id() -> str:
    return f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


def _targets_pass(result: RunResult, failing_tests: Sequence[str]) -> bool:
    """True only if pytest ran and every originally failing test now passes."""
    if result.status != PASSED:
        return False
    for test_id in failing_tests:
        if "::" in test_id:
            if result.outcome_of(test_id) not in GOOD_OUTCOMES:
                return False
    return True


class Orchestrator:
    def __init__(
        self,
        settings: Settings,
        service: SIEService,
        index: CodeIndex,
        llm: LLMClient,
        *,
        repo_name: str,
        source_repo: Path,
        approver: Approver,
        progress: Progress | None = None,
        workspace_manager: WorkspaceManager | None = None,
    ) -> None:
        self._s = settings
        self._service = service
        self._index = index
        self._llm = llm
        self._repo_name = repo_name
        self._source = Path(source_repo).resolve()
        self._approver = approver
        self._say = progress or (lambda message: None)
        self._workspaces = workspace_manager or WorkspaceManager(settings.workspaces_dir)

    # ------------------------------------------------------------------ public

    def run(self, request: FixRequest, *, run_id: str | None = None) -> FixResult:
        run_id = run_id or new_run_id()
        run_dir = self._s.runs_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        audit = AuditLog(run_dir / "audit.jsonl", run_id=run_id, redactor=self._s.redactor())
        result = FixResult(run_id, RunStatus.ERROR, "not started", run_dir, audit.path)
        max_attempts = request.max_attempts or self._s.agent.max_attempts
        trusted = self._repo_name in self._s.sandbox.trusted_repos
        audit.append(
            "run.start",
            actor="orchestrator",
            repo=self._repo_name,
            base_ref=request.base_ref,
            failing_tests=request.failing_tests,
            arm=request.arm,
            max_attempts=max_attempts,
            llm_model=self._llm.model,
            isolation=ISOLATION_LABEL,
            repo_trusted=trusted,
        )
        usage_before = self._service.usage()
        fingerprint_before = None
        workspace: Workspace | None = None
        try:
            if not trusted:
                self._finish(result, RunStatus.REFUSED, (
                    f"'{self._repo_name}' is not in sandbox.trusted_repos. Test code would run with the restricted "
                    "local runner, which offers no network or filesystem confinement. Add the repository to "
                    "trusted_repos only if you trust its code, or run FixMate where Docker is available."
                ))
                return self._close(result, audit, None, usage_before, None, request)
            fingerprint_before = repo_fingerprint(self._source)
            base = resolve_commit(self._source, request.base_ref)
            if not self._index.commit.startswith(base[: len(self._index.commit)]) and not base.startswith(self._index.commit):
                raise FixMateError(
                    f"The code index is for commit {self._index.commit[:12]} but the run targets {base[:12]}. "
                    "Build an index for the base commit first."
                )
            workspace = self._workspaces.create(
                self._source,
                base,
                run_id,
                overlay_commit=request.overlay_commit,
                overlay_paths=request.overlay_paths,
            )
            audit.append(
                "workspace.created",
                actor="orchestrator",
                path=workspace.path,
                base_commit=base,
                overlay_commit=workspace.overlay_commit,
                overlay_paths=workspace.overlay_paths,
            )
            self._say(f"workspace ready at {workspace.path}")
            self._execute(request, result, workspace, audit, run_dir, max_attempts)
        except BudgetExceededError as exc:
            self._finish(result, RunStatus.BUDGET_STOPPED, str(exc))
        except FixMateError as exc:
            self._finish(result, RunStatus.ERROR, str(exc))
        except Exception as exc:  # noqa: BLE001 - a run must always end with a recorded status
            self._finish(result, RunStatus.ERROR, f"unexpected {type(exc).__name__}")
            audit.append("run.exception", actor="orchestrator", error_type=type(exc).__name__)
        return self._close(result, audit, workspace, usage_before, fingerprint_before, request)

    # ---------------------------------------------------------------- internals

    def _finish(self, result: FixResult, status: RunStatus, reason: str) -> None:
        result.status, result.reason = status, reason

    def _close(
        self,
        result: FixResult,
        audit: AuditLog,
        workspace: Workspace | None,
        usage_before: Any,
        fingerprint_before: Any,
        request: FixRequest,
    ) -> FixResult:
        if workspace is not None:
            if request.keep_workspace:
                result.workspace_path = str(workspace.path)
            else:
                try:
                    self._workspaces.cleanup(workspace)
                    audit.append("workspace.removed", actor="orchestrator", path=workspace.path)
                except FixMateError as exc:
                    audit.append("workspace.cleanup_failed", actor="orchestrator", error=str(exc))
                    result.workspace_path = str(workspace.path)
        if fingerprint_before is not None:
            try:
                result.original_unchanged = repo_fingerprint(self._source) == fingerprint_before
            except FixMateError:
                result.original_unchanged = None
            audit.append("original.verified", actor="orchestrator", unchanged=result.original_unchanged)
        used = self._service.usage() - usage_before
        result.sie_calls, result.sie_cache_hits, result.sie_credits = used.calls, used.cache_hits, used.credits
        audit.append(
            "run.end",
            actor="orchestrator",
            status=result.status,
            reason=result.reason,
            attempts=len(result.attempts),
            original_unchanged=result.original_unchanged,
        )
        (result.run_dir / "result.json").write_text(_dump(result), encoding="utf-8")
        return result

    def _tests(
        self, policy: PolicyEngine, runner: PytestRunner, targets: Sequence[str], label: str
    ) -> RunResult:
        policy.enforce(ActionRequest(ActionKind.RUN_TESTS, actor="orchestrator", test_targets=tuple(targets), description=label))
        self._say(f"running tests [{label}]: {', '.join(targets)[:120]}")
        run = runner.run(targets, label=label)
        self._say(f"  -> {run.status}: {run.counts}")
        return run

    def _execute(
        self,
        request: FixRequest,
        result: FixResult,
        workspace: Workspace,
        audit: AuditLog,
        run_dir: Path,
        max_attempts: int,
    ) -> None:
        guard = PathGuard(workspace.path)
        policy = PolicyEngine(guard, audit)
        runner = PytestRunner(
            workspace.path,
            run_dir,
            profile=self._s.sandbox.profile_for(self._repo_name),
            timeout_s=self._s.sandbox.timeout_s,
            max_output_chars=self._s.sandbox.max_output_chars,
            on_event=lambda name, data: audit.append(name, actor="runner", **data),
        )

        # 1. Reproduce. The agent never "fixes" a failure it cannot see.
        reproduction = self._tests(policy, runner, request.failing_tests, "reproduce")
        result.reproduction = reproduction.summary()
        if reproduction.status != FAILED:
            if reproduction.passed:
                self._finish(result, RunStatus.NOT_REPRODUCED, "the failing tests pass in a clean workspace, so there is nothing to fix")
            else:
                self._finish(result, RunStatus.ERROR, f"could not reproduce: {reproduction.status}. {reproduction.detail}")
            return
        failure_text = request.failure_text or reproduction.stdout

        # Untrusted text enters the agent here: screen it with the SIE guard model first.
        if self._s.agent.guard_untrusted_text:
            verdict = TextGuard(self._service, self._s.sie.models.guard).screen(failure_text)
            result.guard = {"verdict": verdict.verdict, "model": verdict.model, "detail": verdict.detail}
            audit.append("guard.screen", actor="sie-guard", verdict=verdict.verdict, model=verdict.model,
                         detail=verdict.detail, chars=len(failure_text))
            if verdict.flagged:
                self._finish(result, RunStatus.REFUSED,
                             "the SIE guard model flagged the bug report as harmful; it was not given to the LLM")
                return

        pipeline = DiagnosisPipeline(self._s, self._service, self._index, self._llm, workspace.path, guard=guard)
        baselines: dict[tuple[str, ...], RunResult] = {}
        feedback: str | None = None

        for number in range(1, max_attempts + 1):
            attempt = Attempt(number)
            result.attempts.append(attempt)
            self._say(f"--- attempt {number}/{max_attempts} ---")

            report = pipeline.run(failure_text, arm=request.arm, with_patch=True, feedback=feedback)
            result.llm_input_tokens += report.llm_usage.input_tokens
            result.llm_output_tokens += report.llm_usage.output_tokens
            attempt.diagnosis = report.diagnosis.to_dict()
            audit.append("diagnosis.result", actor="agent", attempt=number, **report.diagnosis.to_dict())

            if report.diagnosis.action == "ask":
                attempt.outcome = "needs_info"
                attempt.note = "; ".join(report.diagnosis.reasons)
                result.questions = report.diagnosis.questions
                self._finish(result, RunStatus.NEEDS_INFO, "the diagnosis is not certain enough to patch: " + attempt.note)
                return

            patch = report.patch
            if patch is None or not patch.ok:
                errors = (patch.plan.errors if patch else [report.patch_error or "no patch produced"])
                attempt.outcome = "patch_invalid"
                attempt.note = "; ".join(errors)
                attempt.patch = patch.to_dict() if patch else None
                audit.append("patch.invalid", actor="agent", attempt=number, errors=errors)
                feedback = "The previous patch could not be applied: " + attempt.note
                continue

            plan: PatchPlan = patch.plan
            attempt.patch = patch.to_dict()
            diff = plan.diff
            digest = diff_digest(diff)
            changed = [f.path for f in plan.files]
            audit.append("patch.proposed", actor="agent", attempt=number, files=changed, diff_sha256=digest,
                         lines_added=plan.stats[0], lines_removed=plan.stats[1])

            # 2. Baseline of the regression set on UNPATCHED code, shown to the reviewer.
            targets = regression_targets(
                workspace.path, request.failing_tests, changed, self._index.graph, limit=self._s.agent.max_regression_files
            )
            key = tuple(targets)
            if key not in baselines:
                baselines[key] = self._tests(policy, runner, targets, f"baseline-{number}")
            baseline = baselines[key]
            attempt.baseline = baseline.summary()

            # 3. Human approval of this exact diff.
            top = report.diagnosis.top
            approval_request = ApprovalRequest.create(
                result.run_id,
                f"Apply patch to {', '.join(changed)} (attempt {number}/{max_attempts})",
                patch.explanation or "(no explanation given)",
                diff,
                {
                    "failing test": ", ".join(request.failing_tests),
                    "diagnosed location": top.location() if top else "unknown",
                    "diagnosed cause": (top.mechanism[:300] if top else ""),
                    "diagnosis score": f"{top.score:.2f}" if top else "n/a",
                    "regression set before the patch": f"{baseline.counts['passed']} passed, "
                    f"{baseline.counts['failed'] + baseline.counts['error']} failing, files: {', '.join(targets)}",
                    "isolation": ISOLATION_LABEL,
                },
            )
            audit.append("approval.requested", actor="orchestrator", approval_id=approval_request.id,
                         diff_sha256=approval_request.diff_sha256, files=changed)
            decision: ApprovalDecision = self._approver.decide(approval_request)
            attempt.approval = {"approved": decision.approved, "reviewer": decision.reviewer, "comment": decision.comment}
            audit.append("approval.decision", actor="human", approval_id=approval_request.id,
                         approved=decision.approved, reviewer=decision.reviewer, comment=decision.comment,
                         diff_sha256=approval_request.diff_sha256)
            if not decision.approved:
                attempt.outcome = "rejected"
                self._finish(result, RunStatus.REJECTED, f"patch rejected by {decision.reviewer}: {decision.comment or 'no comment'}")
                return
            if diff_digest(plan.diff) != approval_request.diff_sha256:  # the approved diff must be the applied diff
                raise FixMateError("the patch changed after it was approved; refusing to apply it")

            # 4. Apply inside the workspace only.
            policy.enforce(ActionRequest(ActionKind.APPLY_PATCH, actor="orchestrator", approved=True, description=digest))
            for file_plan in plan.files:
                policy.enforce(ActionRequest(ActionKind.WRITE_FILE, actor="orchestrator", path=file_plan.path, approved=True))
            write_plan(workspace.path, plan, guard)
            for file_plan in plan.files:
                audit.append("file.modified", actor="orchestrator", path=file_plan.path,
                             sha256_before=_sha(file_plan.before), sha256_after=_sha(file_plan.after), diff_sha256=digest)
            self._say("patch applied in the workspace")

            # 5. Verify: the failing tests must pass, and nothing that passed may regress.
            target_run = self._tests(policy, runner, request.failing_tests, f"verify-target-{number}")
            attempt.target_run = target_run.summary()
            regression_run = self._tests(policy, runner, targets, f"verify-regression-{number}")
            attempt.regression_run = regression_run.summary()
            comparison = compare(baseline, regression_run)
            attempt.regressions = list(comparison.regressions)
            attempt.fixed_tests = list(comparison.fixed)
            audit.append("verification.result", actor="orchestrator", attempt=number,
                         target_passed=_targets_pass(target_run, request.failing_tests),
                         regressions=comparison.regressions, newly_passing=comparison.fixed,
                         regression_status=regression_run.status)

            if _targets_pass(target_run, request.failing_tests) and comparison.clean and regression_run.status in (PASSED, FAILED):
                attempt.outcome = "verified"
                result.final_diff = diff
                patch_path = run_dir / "final.patch"
                patch_path.write_text(diff, encoding="utf-8", newline="\n")
                result.patch_file = str(patch_path)
                self._finish(result, RunStatus.FIXED, "the failing test passes and the regression set has no new failures")
                return

            # 6. Failed verification: undo the change, learn from it, maybe try again.
            revert_plan(workspace.path, plan, guard)
            restored = all(
                _sha((workspace.path / f.path).read_bytes().decode("utf-8", "replace").replace("\r\n", "\n")) == _sha(f.before)
                for f in plan.files
            )
            audit.append("patch.reverted", actor="orchestrator", attempt=number, restored_exactly=restored)
            if not _targets_pass(target_run, request.failing_tests):
                attempt.outcome = "target_still_failing"
                tail = target_run.stdout[-FEEDBACK_CHARS:]
                feedback = f"The patch was applied but the failing test still fails.\nPatch:\n{diff}\nTest output:\n{tail}"
            else:
                attempt.outcome = "regression"
                feedback = (
                    "The patch fixed the failing test but broke tests that passed before: "
                    + ", ".join(comparison.regressions[:8])
                    + f"\nPatch:\n{diff}"
                )
            attempt.note = feedback[:300]

        if all(a.outcome == "patch_invalid" for a in result.attempts):
            self._finish(result, RunStatus.PATCH_FAILED, f"no valid patch after {max_attempts} attempts")
        else:
            self._finish(result, RunStatus.VERIFICATION_FAILED, f"no verified fix within the limit of {max_attempts} attempts")


def _dump(result: FixResult) -> str:
    import json

    return json.dumps(result.to_dict(), indent=2, default=str)
