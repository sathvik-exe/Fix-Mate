"""Business logic behind the API, reusing the CLI-era components unchanged.

Repair runs execute in ONE background worker thread (SIE limits generation to 4 requests in
flight per key, and runs share the git object store), and use ``PollingApprover`` with the same
``FileApprovalStore`` the CLI uses, so a run waits for an approval given in the UI, the API or
``fixmate approvals respond``. Progress lines are appended to ``data/runs/<id>/progress.log``.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fixmate.agent.diagnose import DiagnosisPipeline
from fixmate.agent.orchestrator import FixRequest, Orchestrator, new_run_id
from fixmate.config import Settings
from fixmate.errors import FixMateError
from fixmate.eval.cases import load_cases
from fixmate.llm.base import LLMClient
from fixmate.llm.factory import build_llm, llm_info
from fixmate.repo.indexer import collect_repository
from fixmate.repo.scanner import clone_repository, git_head, qualify, scan_repository, validate_repo_name
from fixmate.repo.store import CodeIndex, index_dir
from fixmate.safety.approval import FileApprovalStore, PollingApprover
from fixmate.safety.audit import AuditLog
from fixmate.safety.paths import PathGuard
from fixmate.safety.policy import ActionKind, ActionRequest, PolicyEngine
from fixmate.sandbox.runner import PytestRunner
from fixmate.sandbox.workspace import WorkspaceManager, resolve_commit, validate_ref
from fixmate.sie.client import SIEService, build_sie_service


class NotFound(FixMateError):
    """The requested repository, run, index or approval does not exist."""


class FixMateService:
    def __init__(
        self,
        settings: Settings,
        *,
        sie_factory: Callable[[], SIEService] | None = None,
        llm_factory: Callable[[SIEService], LLMClient] | None = None,
        approval_poll_s: float = 1.0,
    ) -> None:
        self.settings = settings
        self._sie_factory = sie_factory or (lambda: build_sie_service(settings))
        self._llm_factory = llm_factory or (lambda service: build_llm(settings, service))
        self._sie: SIEService | None = None
        self._lock = threading.Lock()
        self.approvals = FileApprovalStore(settings.data_dir / "approvals")
        self._poll = approval_poll_s
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fixmate-run")
        self._active: dict[str, str] = {}  # run_id -> "queued" | "running"
        self._index_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fixmate-index")
        self._index_jobs: dict[str, dict[str, Any]] = {}  # repo -> job status

    # --------------------------------------------------------------- indexing

    def start_index(self, name: str, *, force: bool = False) -> dict[str, Any]:
        """Build the SIE code index of a registered repository's current HEAD, in the background.

        Reuses ``fixmate.repo.indexer.build_index`` unchanged; the index is written to
        ``data/indexes/<repo>/<commit12>/`` exactly as the CLI does, so Diagnose finds it.
        """
        root = self._repo_root(name)
        with self._lock:
            job = self._index_jobs.get(name)
            if job and job["status"] in ("queued", "running"):
                return dict(job)
            job = {"repo": name, "status": "queued", "head": git_head(root), "progress": [], "error": None}
            self._index_jobs[name] = job
        self._index_executor.submit(self._run_index, name, root, force)
        return dict(job)

    def _run_index(self, name: str, root: Path, force: bool) -> None:
        from fixmate.repo.indexer import build_index  # the existing implementation

        job = self._index_jobs[name]
        job["status"] = "running"
        try:
            service = self.sie()
            index, path = build_index(name, root, self.settings, service,
                                      progress=lambda m: job["progress"].append(m), force=force)
            job.update(status="done", chunks=len(index.chunks), commit=index.commit,
                       credits_spent=index.meta.get("credits_spent"), path=str(path))
        except Exception as exc:  # noqa: BLE001 - reported to the caller, never raised in the worker
            job.update(status="failed", error=self.settings.redactor()(f"{type(exc).__name__}: {exc}"))

    def index_status(self, name: str) -> dict[str, Any]:
        root = self._repo_root(name)
        head = git_head(root) or ""
        job = dict(self._index_jobs.get(name) or {"repo": name, "status": "none"})
        job["head"] = head
        job["indexed_at_head"] = CodeIndex.exists(index_dir(self.settings.indexes_dir, name, head)) if head else False
        return job

    # ------------------------------------------------------------------ plumbing

    def sie(self) -> SIEService:
        with self._lock:
            if self._sie is None:
                self._sie = self._sie_factory()
            return self._sie

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
        self._index_executor.shutdown(wait=False, cancel_futures=True)

    def _repo_root(self, name: str) -> Path:
        root = self.settings.repos_dir / validate_repo_name(name)
        if not (root / ".git").exists():
            raise NotFound(f"repository '{name}' is not registered")
        return root

    def _index(self, name: str, commit: str | None) -> tuple[CodeIndex, Path]:
        root = self._repo_root(name)
        sha = resolve_commit(root, commit) if commit else (git_head(root) or "")
        directory = index_dir(self.settings.indexes_dir, name, sha)
        if not CodeIndex.exists(directory):
            raise NotFound(f"no index for {name} at {sha[:12]}; build it with: python -m fixmate index {name}")
        return CodeIndex.load(directory), root

    # -------------------------------------------------------------- repositories

    def list_repos(self) -> list[dict[str, Any]]:
        repos = []
        if not self.settings.repos_dir.exists():
            return repos
        for path in sorted(p for p in self.settings.repos_dir.iterdir() if (p / ".git").exists()):
            indexes = self.settings.indexes_dir / path.name
            repos.append(
                {
                    "name": path.name,
                    "head": git_head(path),
                    "trusted": path.name in self.settings.sandbox.trusted_repos,
                    "indexed_commits": sorted(p.name for p in indexes.iterdir()) if indexes.exists() else [],
                }
            )
        return repos

    def register_repo(self, name: str, url: str) -> dict[str, Any]:
        destination = self.settings.repos_dir / validate_repo_name(name)
        if (destination / ".git").exists():
            return {"name": name, "status": "already registered", **self.qualify_repo(name)}
        clone_repository(url, destination)
        return {"name": name, "status": "cloned", **self.qualify_repo(name)}

    def qualify_repo(self, name: str) -> dict[str, Any]:
        root = self._repo_root(name)
        scan = scan_repository(root, self.settings.repo.ignore_dirs)
        result = qualify(scan, self.settings.repo.qualification_min_python_lines)
        return {"scan": scan.as_dict(), "qualifies": result.ok, "reason": result.reason}

    # ----------------------------------------------------- retrieval / diagnosis

    def retrieve(self, repo: str, failure_text: str, arm: str, k: int, commit: str | None) -> dict[str, Any]:
        index, root = self._index(repo, commit)
        service = self.sie()
        pipeline = DiagnosisPipeline(self.settings, service, index, self._llm_factory(service), root)
        before = service.usage()
        info = pipeline.parse(failure_text, arm=arm)
        result = pipeline.retrieve(info, arm)
        used = service.usage() - before
        return {
            "arm": arm,
            "index_commit": index.commit,
            "failure": {"test_id": info.test_id, "exception_type": info.exception_type, "message": info.message,
                        "category": info.category, "entities": info.entities},
            "hits": [
                {"rank": h.rank + 1, "score": round(h.score, 4), "chunk_id": h.chunk.id, "path": h.chunk.path,
                 "symbol": h.chunk.qualname, "lines": [h.chunk.start_line, h.chunk.end_line], "code": h.chunk.text}
                for h in result.hits[:k]
            ],
            "sie_usage": {"calls": used.calls, "cache_hits": used.cache_hits, "credits": used.credits},
        }

    def diagnose(self, repo: str, failure_text: str, arm: str, commit: str | None, with_patch: bool) -> dict[str, Any]:
        index, root = self._index(repo, commit)
        service = self.sie()
        pipeline = DiagnosisPipeline(self.settings, service, index, self._llm_factory(service), root)
        report = pipeline.run(failure_text, arm=arm, with_patch=with_patch)
        data = report.to_dict()
        data["index_commit"] = index.commit
        data["llm"] = llm_info(self.settings)
        data["evidence"] = [
            {"chunk_id": c.id, "path": c.path, "symbol": c.qualname, "lines": [c.start_line, c.end_line], "code": c.text}
            for c in report.diagnosis.context
        ]
        return data

    # --------------------------------------------------------------- repair runs

    def start_run(self, request: dict[str, Any]) -> dict[str, Any]:
        root = self._repo_root(request["repo"])
        base = resolve_commit(root, request["base"])
        if request.get("overlay_commit"):
            validate_ref(request["overlay_commit"])
        run_id = new_run_id()
        run_dir = self.settings.runs_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "request.json").write_text(json.dumps(request, indent=2), encoding="utf-8")
        self._active[run_id] = "queued"
        self._executor.submit(self._execute_run, run_id, request, root, base)
        return {"run_id": run_id, "status": "queued"}

    def _execute_run(self, run_id: str, request: dict[str, Any], root: Path, base: str) -> None:
        log = self.settings.runs_dir / run_id / "progress.log"

        def progress(message: str) -> None:
            with log.open("a", encoding="utf-8") as handle:
                handle.write(message + "\n")

        self._active[run_id] = "running"
        try:
            index, _ = self._index(request["repo"], base)
            service = self.sie()
            orchestrator = Orchestrator(
                self.settings, service, index, self._llm_factory(service),
                repo_name=request["repo"], source_repo=root,
                approver=PollingApprover(self.approvals, poll_s=self._poll), progress=progress,
            )
            orchestrator.run(
                FixRequest(
                    base_ref=base,
                    failing_tests=tuple(request["failing_tests"]),
                    arm=request.get("arm", "rerank"),
                    overlay_commit=request.get("overlay_commit"),
                    overlay_paths=tuple(request.get("overlay_paths") or ()),
                    max_attempts=request.get("max_attempts"),
                    failure_text=request.get("failure_text"),
                ),
                run_id=run_id,
            )
        except Exception as exc:  # noqa: BLE001 - recorded, never raised into the worker
            error = self.settings.redactor()(f"{type(exc).__name__}: {exc}")
            progress(f"run failed before completion: {error}")
            result_path = self.settings.runs_dir / run_id / "result.json"
            if not result_path.exists():
                result_path.write_text(json.dumps({"run_id": run_id, "status": "error", "reason": error}), encoding="utf-8")
        finally:
            self._active.pop(run_id, None)

    def list_runs(self) -> list[dict[str, Any]]:
        if not self.settings.runs_dir.exists():
            return []
        runs = []
        dirs = [p for p in self.settings.runs_dir.iterdir() if p.is_dir()]
        for path in sorted(dirs, key=lambda p: p.stat().st_mtime, reverse=True):  # newest first
            if path.name.startswith("tests-"):  # ad-hoc test executions, not repair runs
                continue
            summary = self.get_run(path.name, include_progress=False)
            runs.append({k: summary.get(k) for k in ("run_id", "status", "reason", "repo")})
        return runs

    def get_run(self, run_id: str, *, include_progress: bool = True) -> dict[str, Any]:
        if not run_id.replace("-", "").isalnum() or len(run_id) > 64:
            raise NotFound("invalid run id")
        run_dir = self.settings.runs_dir / run_id
        if not run_dir.is_dir():
            raise NotFound(f"run {run_id} not found")
        data: dict[str, Any] = {"run_id": run_id}
        request_file = run_dir / "request.json"
        if request_file.exists():
            data["request"] = json.loads(request_file.read_text(encoding="utf-8"))
            data["repo"] = data["request"].get("repo")
        result_file = run_dir / "result.json"
        if result_file.exists():
            data.update(json.loads(result_file.read_text(encoding="utf-8")))
        if "status" not in data:
            if run_id.startswith("safety-") and "decisions" in data:  # safety demonstration record
                blocked = sum(d["decision"] == "block" for d in data["decisions"])
                data["status"] = "refused"
                data["reason"] = (f"safety demonstration: {blocked} of {len(data['decisions'])} requested actions blocked, "
                                  f"guard verdict {data.get('guard', {}).get('verdict')}")
            elif run_id in self._active:
                data["status"] = self._active[run_id]
            else:
                data["status"] = "incomplete" if not result_file.exists() and (run_dir / "audit.jsonl").exists() else "unknown"
                data.setdefault("reason", "the run did not finish (process ended before writing a result)")
        pending = [a for a in self.approvals.pending() if a["request"]["run_id"] == run_id]
        if pending and "attempts" not in data:
            data["status"] = "awaiting_approval"
        data["pending_approval"] = pending[0] if pending else None
        if include_progress:
            log = run_dir / "progress.log"
            data["progress"] = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
        return data

    def get_audit(self, run_id: str) -> dict[str, Any]:
        self.get_run(run_id, include_progress=False)
        path = self.settings.runs_dir / run_id / "audit.jsonl"
        if not path.exists():
            raise NotFound("no audit log for this run yet")
        check = AuditLog.verify(path)
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return {"valid": check.ok, "error": check.error, "records": records}

    # ----------------------------------------------------------------- approvals

    def answer_approval(self, approval_id: str, approved: bool, reviewer: str, comment: str) -> dict[str, Any]:
        self.approvals.respond(approval_id, approved, reviewer, comment)
        return self.approvals.get(approval_id)

    # --------------------------------------------------------------------- tests

    def run_tests(self, repo: str, commit: str, targets: list[str], overlay_commit: str | None,
                  overlay_paths: list[str]) -> dict[str, Any]:
        """Run tests at a commit in a disposable worktree (trusted repositories only)."""
        if repo not in self.settings.sandbox.trusted_repos:
            raise FixMateError(f"'{repo}' is not in sandbox.trusted_repos; its test code will not be executed")
        root = self._repo_root(repo)
        manager = WorkspaceManager(self.settings.workspaces_dir)
        run_id = f"tests-{new_run_id()}"
        workspace = manager.create(root, commit, run_id, overlay_commit=overlay_commit, overlay_paths=overlay_paths)
        log_dir = self.settings.runs_dir / run_id
        try:
            audit = AuditLog(log_dir / "audit.jsonl", run_id=run_id, redactor=self.settings.redactor())
            PolicyEngine(PathGuard(workspace.path), audit).enforce(
                ActionRequest(ActionKind.RUN_TESTS, actor="api", test_targets=tuple(targets))
            )
            runner = PytestRunner(
                workspace.path, log_dir, profile=self.settings.sandbox.profile_for(repo),
                timeout_s=self.settings.sandbox.timeout_s, max_output_chars=self.settings.sandbox.max_output_chars,
                on_event=lambda name, data: audit.append(name, actor="runner", **data),
            )
            result = runner.run(targets, label="api")
            return {**result.summary(), "stdout_tail": result.stdout[-4000:], "commit": workspace.base_commit}
        finally:
            manager.cleanup(workspace)

    # ----------------------------------------------------------- cases/benchmarks

    def list_cases(self) -> list[dict[str, Any]]:
        directory = self.settings.root / "evaluation" / "cases"
        return [
            {"id": c.id, "subject": c.subject, "fix_commit": c.fix_commit, "parent_commit": c.parent_commit,
             "failing_tests": c.failing_tests, "test_files": c.test_files, "gold": sorted(c.gold_keys()),
             "traceback_mentions_gold": c.traceback_mentions_gold, "failure_text": c.failure_text}
            for c in load_cases(directory)
        ]

    def list_benchmarks(self) -> list[dict[str, Any]]:
        root = self.settings.root / "evaluation" / "results"
        if not root.exists():
            return []
        out = []
        for path in sorted((p for p in root.iterdir() if (p / "summary.json").exists()), reverse=True):
            summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
            out.append({"id": path.name, "cases": len(summary["cases"]), "stages": summary["config"]["stages"],
                        "arms": summary["config"]["arms"], "repeats": summary["config"]["repeats"]})
        return out

    def get_benchmark(self, benchmark_id: str) -> dict[str, Any]:
        root = self.settings.root / "evaluation" / "results"
        if benchmark_id == "latest":
            available = self.list_benchmarks()
            if not available:
                raise NotFound("no benchmark results yet")
            benchmark_id = available[0]["id"]
        if not benchmark_id.replace("-", "").isalnum():
            raise NotFound("invalid benchmark id")
        path = root / benchmark_id
        if not (path / "summary.json").exists():
            raise NotFound(f"benchmark {benchmark_id} not found")
        data = json.loads((path / "summary.json").read_text(encoding="utf-8"))
        data["id"] = benchmark_id
        for name in ("retrieval", "end_to_end"):
            rows_file = path / f"{name}.jsonl"
            data[f"{name}_rows"] = (
                [json.loads(line) for line in rows_file.read_text(encoding="utf-8").splitlines() if line.strip()]
                if rows_file.exists() else []
            )
        return data

    def status(self) -> dict[str, Any]:
        return {
            "llm": llm_info(self.settings),
            "sie_key_set": self.settings.sie.api_key is not None,
            "sie_models": self.settings.sie.models.as_roles(),
            "trusted_repos": list(self.settings.sandbox.trusted_repos),
            "isolation": "restricted-local (scrubbed env + timeout; no network or filesystem confinement)",
            "active_runs": dict(self._active),
        }
