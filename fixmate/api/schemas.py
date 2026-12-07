"""Request and response models for the FixMate API (validated at the trust boundary)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

Arm = Literal["keyword", "dense", "rerank"]
_REPO = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"
_REF = r"^[0-9A-Za-z][0-9A-Za-z._/\-]{0,99}$"
MAX_FAILURE_CHARS = 200_000


class RepoRegister(BaseModel):
    name: str = Field(pattern=_REPO)
    url: str = Field(min_length=8, max_length=300)


class FailureInput(BaseModel):
    repo: str = Field(pattern=_REPO)
    failure_text: str = Field(min_length=1, max_length=MAX_FAILURE_CHARS)
    commit: str | None = Field(default=None, pattern=_REF, description="index commit; default: repository HEAD")
    arm: Arm = "rerank"


class RetrieveRequest(FailureInput):
    k: int = Field(default=10, ge=1, le=50)


class DiagnoseRequest(FailureInput):
    with_patch: bool = True


def _reject_options(values: list[str]) -> list[str]:
    for value in values:
        if not value or value.startswith("-") or len(value) > 400:
            raise ValueError("entries must be non-empty paths or test ids, not options")
    return values


class RunRequest(BaseModel):
    """Bug submission: start an autonomous repair run."""

    repo: str = Field(pattern=_REPO)
    base: str = Field(pattern=_REF, description="the buggy commit")
    failing_tests: list[str] = Field(min_length=1, max_length=50)
    arm: Arm = "rerank"
    overlay_commit: str | None = Field(default=None, pattern=_REF)
    overlay_paths: list[str] = Field(default_factory=list, max_length=10)
    max_attempts: int | None = Field(default=None, ge=1, le=5)
    failure_text: str | None = Field(default=None, max_length=MAX_FAILURE_CHARS)

    @field_validator("failing_tests", "overlay_paths")
    @classmethod
    def _no_options(cls, values: list[str]) -> list[str]:
        return _reject_options(values)


class RunTestsRequest(BaseModel):
    repo: str = Field(pattern=_REPO)
    commit: str = Field(pattern=_REF)
    targets: list[str] = Field(min_length=1, max_length=50)
    overlay_commit: str | None = Field(default=None, pattern=_REF)
    overlay_paths: list[str] = Field(default_factory=list, max_length=10)

    @field_validator("targets", "overlay_paths")
    @classmethod
    def _no_options(cls, values: list[str]) -> list[str]:
        return _reject_options(values)


class ApprovalAnswer(BaseModel):
    approved: bool
    reviewer: str = Field(min_length=1, max_length=80)
    comment: str = Field(default="", max_length=1000)

