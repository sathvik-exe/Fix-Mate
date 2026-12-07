"""FixMate HTTP API (FastAPI).

Run with:  uvicorn fixmate.api.main:app --host 127.0.0.1 --port 8000

The API has no authentication: it is a local developer tool and must be bound to 127.0.0.1
(the default above). It never returns API keys; errors are redacted.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import hmac
import os

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse

from fixmate import __version__
from fixmate.api.schemas import (
    ApprovalAnswer,
    DiagnoseRequest,
    RepoRegister,
    RetrieveRequest,
    RunRequest,
    RunTestsRequest,
)
from fixmate.api.service import FixMateService, NotFound
from fixmate.config import load_settings
from fixmate.errors import ConfigError, FixMateError
from fixmate.safety.approval import ApprovalError


def create_app(service: FixMateService | None = None) -> FastAPI:
    state: dict[str, FixMateService] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        state["svc"] = service or FixMateService(load_settings())
        yield
        state["svc"].shutdown()

    app = FastAPI(title="FixMate AI", version=__version__, lifespan=lifespan)

    def svc() -> FixMateService:
        return state["svc"]

    @app.exception_handler(FixMateError)
    async def _fixmate_error(request: Request, exc: FixMateError) -> JSONResponse:
        if isinstance(exc, NotFound):
            code = 404
        elif isinstance(exc, ApprovalError):
            code = 409
        elif isinstance(exc, ConfigError):
            code = 503
        else:
            code = 400
        message = svc().settings.redactor()(str(exc))
        return JSONResponse(status_code=code, content={"error": type(exc).__name__, "detail": message})

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "version": __version__}

    @app.get("/api/status")
    def status() -> dict[str, Any]:
        return svc().status()

    # repositories
    @app.get("/api/repos")
    def repos() -> list[dict[str, Any]]:
        return svc().list_repos()

    @app.post("/api/repos", status_code=201)
    def register(body: RepoRegister) -> dict[str, Any]:
        return svc().register_repo(body.name, body.url)

    @app.get("/api/repos/{name}/qualify")
    def qualify(name: str) -> dict[str, Any]:
        return svc().qualify_repo(name)

    # Indexing spends SIE credits, so it is an ADMIN action: it needs the token configured in the
    # server's FIXMATE_ADMIN_TOKEN environment variable, sent as the X-Admin-Token header. If no
    # token is configured the endpoint is disabled. It only ever indexes a registered repository.
    def _require_admin(token: str | None) -> None:
        expected = os.environ.get("FIXMATE_ADMIN_TOKEN", "")
        if not expected:
            raise HTTPException(status_code=503, detail="indexing via the API is disabled: set FIXMATE_ADMIN_TOKEN on the server")
        if not token or not hmac.compare_digest(token.encode(), expected.encode()):
            raise HTTPException(status_code=401, detail="missing or invalid X-Admin-Token")

    @app.post("/api/repos/{name}/index", status_code=202)
    def index_repo(name: str, force: bool = False, x_admin_token: str | None = Header(default=None)) -> dict[str, Any]:
        _require_admin(x_admin_token)
        if svc().settings.sie.api_key is None:
            raise HTTPException(status_code=503, detail="SIE_API_KEY is not configured on the server; indexing needs SIE")
        return svc().start_index(name, force=force)

    @app.get("/api/repos/{name}/index")
    def index_status(name: str) -> dict[str, Any]:
        return svc().index_status(name)

    # retrieval, diagnosis and patch proposal (read-only; nothing is written)
    @app.post("/api/retrieve")
    def retrieve(body: RetrieveRequest) -> dict[str, Any]:
        return svc().retrieve(body.repo, body.failure_text, body.arm, body.k, body.commit)

    @app.post("/api/diagnose")
    def diagnose(body: DiagnoseRequest) -> dict[str, Any]:
        return svc().diagnose(body.repo, body.failure_text, body.arm, body.commit, body.with_patch)

    # bug submission -> autonomous repair run
    @app.post("/api/runs", status_code=202)
    def start_run(body: RunRequest) -> dict[str, Any]:
        return svc().start_run(body.model_dump())

    @app.get("/api/runs")
    def runs() -> list[dict[str, Any]]:
        return svc().list_runs()

    @app.get("/api/runs/{run_id}")
    def run(run_id: str) -> dict[str, Any]:
        return svc().get_run(run_id)

    @app.get("/api/runs/{run_id}/audit")
    def audit(run_id: str) -> dict[str, Any]:
        return svc().get_audit(run_id)

    # approvals
    @app.get("/api/approvals")
    def approvals() -> list[dict[str, Any]]:
        return svc().approvals.pending()

    @app.get("/api/approvals/{approval_id}")
    def approval(approval_id: str) -> dict[str, Any]:
        return svc().approvals.get(approval_id)

    @app.post("/api/approvals/{approval_id}")
    def answer(approval_id: str, body: ApprovalAnswer) -> dict[str, Any]:
        return svc().answer_approval(approval_id, body.approved, body.reviewer, body.comment)

    # tests
    @app.post("/api/tests")
    def tests(body: RunTestsRequest) -> dict[str, Any]:
        return svc().run_tests(body.repo, body.commit, body.targets, body.overlay_commit, body.overlay_paths)

    # evaluation
    @app.get("/api/cases")
    def cases() -> list[dict[str, Any]]:
        return svc().list_cases()

    @app.get("/api/benchmarks")
    def benchmarks() -> list[dict[str, Any]]:
        return svc().list_benchmarks()

    @app.get("/api/benchmarks/{benchmark_id}")
    def benchmark(benchmark_id: str) -> dict[str, Any]:
        return svc().get_benchmark(benchmark_id)

    @app.exception_handler(HTTPException)
    async def _http_error(request: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"error": "HTTPException", "detail": exc.detail})

    return app


app = create_app()
