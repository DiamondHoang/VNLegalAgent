"""Sự kiện trace của một lượt chạy (luồng SSE và nội dung được lưu).

Nguồn chuẩn: `specs/001-legal-qa-multiagent/contracts/trace-events.schema.json`.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

AgentId = Literal[
    "query_planning",
    "legal_document_retrieval",
    "hybrid_retrieval",
    "legal_relationship_retrieval",
    "legal_evidence_analysis",  # gồm bước hợp nhất (không LLM) và trích xuất thay đổi (LLM)
    "temporal_validity_engine",
    "grounded_answer",
]


class _Event(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seq: int = Field(ge=1, description="Tăng dần theo run_id, dùng làm Last-Event-ID")
    run_id: UUID
    ts: datetime


class RunStarted(_Event):
    type: Literal["run_started"] = "run_started"
    query: str
    as_of_date: date
    date_source: Literal["user", "default_today"]
    limits: dict[str, Any]


class StepStarted(_Event):
    type: Literal["step_started"] = "step_started"
    step_id: str
    agent: AgentId
    kind: Literal["llm", "deterministic"]
    input_summary: dict[str, Any] | None = None


class ToolStarted(_Event):
    type: Literal["tool_started"] = "tool_started"
    step_id: str
    call_id: str
    order: int = Field(ge=1)
    tool: str
    args_summary: dict[str, Any] | None = None


class ToolError(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    message: str
    retryable: bool


class ToolFinished(_Event):
    type: Literal["tool_finished"] = "tool_finished"
    step_id: str
    call_id: str
    status: Literal["succeeded", "failed", "rejected"]
    result_summary: dict[str, Any] | None = None
    source_ids: list[str] | None = None
    error: ToolError | None = None
    duration_ms: int = Field(ge=0)
    has_full_payload: bool | None = None


class StepFinished(_Event):
    type: Literal["step_finished"] = "step_finished"
    step_id: str
    status: Literal["succeeded", "failed", "skipped", "budget_exhausted"]
    output_summary: dict[str, Any] | None = None
    duration_ms: int = Field(ge=0)
    warnings: list[str] | None = None


class Warning_(_Event):
    type: Literal["warning"] = "warning"
    step_id: str | None = None
    code: str
    detail: str
    blocking: bool


class SlowWarning(_Event):
    type: Literal["slow_warning"] = "slow_warning"
    elapsed_ms: int = Field(ge=90000)
    running_step_id: str | None = None


class RunFinished(_Event):
    type: Literal["run_finished"] = "run_finished"
    status: Literal["succeeded", "failed", "budget_exhausted"]
    duration_ms: int = Field(ge=0)


TraceEvent = Annotated[
    RunStarted
    | StepStarted
    | ToolStarted
    | ToolFinished
    | StepFinished
    | Warning_
    | SlowWarning
    | RunFinished,
    Field(discriminator="type"),
]
