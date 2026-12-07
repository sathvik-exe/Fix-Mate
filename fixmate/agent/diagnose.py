"""End-to-end diagnosis: failure text -> retrieval -> hypotheses -> (optional) patch proposal.

This is the Sprint 1 pipeline. It never writes to the repository: the patch is a validated
dry run (``PatchPlan``) with a diff for the developer. Applying it, running tests and the
approval flow belong to the Sprint 2 orchestrator, which reuses this class.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fixmate.config import Settings
from fixmate.debug.failure_parser import FailureInfo, parse_failure_text
from fixmate.debug.hypotheses import Diagnosis, diagnose
from fixmate.errors import FixMateError
from fixmate.llm.base import LLMClient, TokenUsage
from fixmate.repair.edits import PatchLimits
from fixmate.repair.patcher import PatchProposal, generate_patch
from fixmate.repo.store import CodeIndex
from fixmate.retrieval.arms import RetrievalResult, build_arm, build_context, frame_chunks
from fixmate.safety.paths import PathGuard
from fixmate.sie.client import SIEService, UsageSnapshot
from fixmate.sie.embed import CodeEmbedder
from fixmate.sie.extract import ErrorExtractor
from fixmate.sie.rerank import ChunkReranker


@dataclass
class DiagnosisReport:
    arm: str
    failure: FailureInfo
    retrieval: RetrievalResult
    diagnosis: Diagnosis
    patch: PatchProposal | None
    patch_error: str | None
    sie_usage: UsageSnapshot
    llm_usage: TokenUsage

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "failure": {
                "test_id": self.failure.test_id,
                "exception_type": self.failure.exception_type,
                "message": self.failure.message,
                "category": self.failure.category,
                "entities": self.failure.entities,
                "frames": [
                    {"path": f.path, "line": f.lineno, "function": f.function, "in_repo": f.in_repo}
                    for f in self.failure.frames
                ],
            },
            "retrieval": [
                {"rank": h.rank, "score": round(h.score, 4), "chunk": h.chunk.id} for h in self.retrieval.hits
            ],
            "diagnosis": self.diagnosis.to_dict(),
            "patch": self.patch.to_dict() if self.patch else None,
            "patch_error": self.patch_error,
            "usage": {
                "sie_calls": self.sie_usage.calls,
                "sie_cache_hits": self.sie_usage.cache_hits,
                "sie_credits": self.sie_usage.credits,
                "llm_input_tokens": self.llm_usage.input_tokens,
                "llm_output_tokens": self.llm_usage.output_tokens,
            },
        }


class DiagnosisPipeline:
    def __init__(
        self,
        settings: Settings,
        service: SIEService,
        index: CodeIndex,
        llm: LLMClient,
        repo_root: Path,
        *,
        guard: PathGuard | None = None,
        limits: PatchLimits = PatchLimits(),
    ) -> None:
        self._settings = settings
        self._service = service
        self._index = index
        self._llm = llm
        self._root = Path(repo_root)
        self._guard = guard or PathGuard(self._root)
        self._limits = limits
        models = settings.sie.models
        use_instruction = settings.retrieval.use_instruction
        self._embedder = CodeEmbedder(service, models.embed, use_instruction=use_instruction)
        self._reranker = ChunkReranker(service, models.rerank, use_instruction=use_instruction)
        self._extractor = ErrorExtractor(service, models.extract, models.classify)
        self._known_files = set(index.meta.get("files") or ()) or {c.path for c in index.chunks}

    def parse(self, failure_text: str, *, arm: str) -> FailureInfo:
        info = parse_failure_text(failure_text, repo_root=self._root, known_files=self._known_files)
        if arm != "keyword":  # the baseline must not benefit from SIE-extracted entities
            self._extractor.enrich(info)
        return info

    def retrieve(self, info: FailureInfo, arm: str) -> RetrievalResult:
        retrieval = self._settings.retrieval
        built = build_arm(arm, self._index, retrieval, embedder=self._embedder, reranker=self._reranker)
        return built.retrieve(info, retrieval.top_k)

    def run(
        self, failure_text: str, *, arm: str = "rerank", with_patch: bool = True, feedback: str | None = None
    ) -> DiagnosisReport:
        sie_before = self._service.usage()
        info = self.parse(failure_text, arm=arm)
        result = self.retrieve(info, arm)
        retrieval = self._settings.retrieval
        context = build_context(
            info, result.hits, self._index, top_k=retrieval.top_k, char_budget=retrieval.context_chars
        )
        frame_ids = {c.id for c in frame_chunks(info, self._index)}
        diagnosis = diagnose(
            self._llm,
            info,
            context,
            result.hits,
            frame_ids,
            diagnosis_settings=self._settings.diagnosis,
            tuning=self._settings.llm_tuning,
            feedback=feedback,
        )
        llm_usage = diagnosis.usage
        patch: PatchProposal | None = None
        patch_error: str | None = None
        top = diagnosis.top
        if with_patch and diagnosis.action == "proceed" and top is not None:
            try:
                patch = generate_patch(
                    self._llm,
                    info,
                    top,
                    self._root,
                    self._index.chunks,
                    tuning=self._settings.llm_tuning,
                    guard=self._guard,
                    limits=self._limits,
                    feedback=feedback,
                )
                llm_usage = llm_usage + patch.usage
            except FixMateError as exc:
                patch_error = str(exc)
        return DiagnosisReport(
            arm=arm,
            failure=info,
            retrieval=result,
            diagnosis=diagnosis,
            patch=patch,
            patch_error=patch_error,
            sie_usage=self._service.usage() - sie_before,
            llm_usage=llm_usage,
        )
