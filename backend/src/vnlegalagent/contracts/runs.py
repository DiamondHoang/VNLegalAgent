"""Mô hình lượt chạy (theo specs/001-legal-qa-multiagent/contracts/api.openapi.yaml)."""

from datetime import date, datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field

from vnlegalagent.contracts.agents import GroundedLegalAnswer

RunStatus = Literal[
    "queued",
    "running",
    "succeeded",
    "failed",
    "budget_exhausted",
]
DateSource = Literal["user", "default_today"]
Confidence = Literal["high", "medium", "low"]


class RunSummary(BaseModel):
    run_id: UUID
    query: str
    as_of_date: date
    date_source: DateSource
    status: RunStatus
    created_at: datetime
    finished_at: datetime | None = None
    duration_ms: int | None = Field(default=None, ge=0)


class Diagnostic(BaseModel):
    code: str
    stage: str
    source_ids: list[str] = Field(default_factory=list)
    detail: str
    blocking: bool


class RunDetail(RunSummary):
    """Kết quả đầy đủ của một lượt (các bước dựng lại từ chuỗi sự kiện trace)."""

    limits: dict[str, Any] = Field(default_factory=dict)
    corpus_snapshot: str | None = None
    answer: GroundedLegalAnswer | None = None
    confidence: Confidence | None = None
    diagnostics: list[Diagnostic] = Field(default_factory=list)
    retrieved_chunk_ids: list[str] = Field(default_factory=list)  # chunk thật sự truy hồi được
