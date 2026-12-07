"""HTTP client the Streamlit UI uses to talk to the FixMate API. The UI never imports the
agent directly, so the frontend/backend boundary is a real network boundary."""

from __future__ import annotations

import os
from typing import Any

import httpx

DEFAULT_URL = "http://127.0.0.1:8000"


class ApiError(Exception):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(f"HTTP {status}: {detail}")
        self.status = status
        self.detail = detail


class FixMateApi:
    def __init__(self, base_url: str | None = None, *, http: httpx.Client | None = None, timeout_s: float = 600) -> None:
        self.base_url = (base_url or os.environ.get("FIXMATE_API_URL") or DEFAULT_URL).rstrip("/")
        self._http = http or httpx.Client(base_url=self.base_url, timeout=timeout_s)

    def _call(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            response = self._http.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise ApiError(0, f"cannot reach the FixMate API at {self.base_url} ({type(exc).__name__})") from exc
        if response.status_code >= 400:
            try:
                body = response.json()
                detail = body.get("detail") if isinstance(body, dict) else str(body)
            except ValueError:
                detail = response.text[:300]
            raise ApiError(response.status_code, str(detail))
        return response.json()

    def health(self) -> dict[str, Any]:
        return self._call("GET", "/health")

    def status(self) -> dict[str, Any]:
        return self._call("GET", "/api/status")

    def repos(self) -> list[dict[str, Any]]:
        return self._call("GET", "/api/repos")

    def register(self, name: str, url: str) -> dict[str, Any]:
        return self._call("POST", "/api/repos", json={"name": name, "url": url})

    def qualify(self, name: str) -> dict[str, Any]:
        return self._call("GET", f"/api/repos/{name}/qualify")

    def retrieve(self, repo: str, failure_text: str, arm: str, k: int = 10, commit: str | None = None) -> dict[str, Any]:
        return self._call("POST", "/api/retrieve", json={"repo": repo, "failure_text": failure_text, "arm": arm, "k": k, "commit": commit})

    def diagnose(self, repo: str, failure_text: str, arm: str, commit: str | None = None, with_patch: bool = True) -> dict[str, Any]:
        return self._call("POST", "/api/diagnose", json={"repo": repo, "failure_text": failure_text, "arm": arm,
                                                         "commit": commit, "with_patch": with_patch})

    def start_run(self, **request: Any) -> dict[str, Any]:
        return self._call("POST", "/api/runs", json=request)

    def runs(self) -> list[dict[str, Any]]:
        return self._call("GET", "/api/runs")

    def run(self, run_id: str) -> dict[str, Any]:
        return self._call("GET", f"/api/runs/{run_id}")

    def audit(self, run_id: str) -> dict[str, Any]:
        return self._call("GET", f"/api/runs/{run_id}/audit")

    def approvals(self) -> list[dict[str, Any]]:
        return self._call("GET", "/api/approvals")

    def answer(self, approval_id: str, approved: bool, reviewer: str, comment: str = "") -> dict[str, Any]:
        return self._call("POST", f"/api/approvals/{approval_id}", json={"approved": approved, "reviewer": reviewer, "comment": comment})

    def run_tests(self, repo: str, commit: str, targets: list[str], overlay_commit: str | None = None,
                  overlay_paths: list[str] | None = None) -> dict[str, Any]:
        return self._call("POST", "/api/tests", json={"repo": repo, "commit": commit, "targets": targets,
                                                      "overlay_commit": overlay_commit, "overlay_paths": overlay_paths or []})

    def cases(self) -> list[dict[str, Any]]:
        return self._call("GET", "/api/cases")

    def benchmarks(self) -> list[dict[str, Any]]:
        return self._call("GET", "/api/benchmarks")

    def benchmark(self, benchmark_id: str = "latest") -> dict[str, Any]:
        return self._call("GET", f"/api/benchmarks/{benchmark_id}")
