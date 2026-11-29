"""Bản ghi test và quyết định chọn phương án.

Nguồn chuẩn: `specs/001-legal-qa-multiagent/contracts/test-record.schema.json` và
`selection-decision.schema.json`.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, ClassVar, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_SHA256 = r"^[a-f0-9]{64}$"


class Ref(BaseModel):
    """Giá trị nhúng gọn hoặc tham chiếu tệp kèm băm."""

    inline: Any = None
    path: str | None = None
    sha256: str | None = Field(default=None, pattern=_SHA256)


class Failure(BaseModel):
    kind: Literal["schema", "reference", "runtime", "assertion", "budget", "infrastructure"]
    message: str
    evidence_ref: Ref | None = None


class Metric(BaseModel):
    """Chỉ số không áp dụng là value=None kèm na_reason, không bao giờ là 0."""

    value: float | None
    na_reason: str | None = None


class Tokens(BaseModel):
    """None khi nhà cung cấp không trả số liệu (không phải 0)."""

    input: int | None = None
    output: int | None = None
    thinking: int | None = None


class Review(BaseModel):
    reviewer: Literal["claude"]
    rubric_hash: str
    guide_hash: str | None = None  # băm hướng dẫn chấm đã dùng (FR-044)
    verdict: Literal[
        "correct",
        "partially_correct",
        "incorrect",
        "abstained_correctly",
        "abstained_wrongly",
        "clarified_correctly",
        "clarified_wrongly",
        "not_reviewable",
    ]
    notes: str | None = None
    reviewed_at: datetime | None = None


class Flags(BaseModel):
    synthetic: bool
    model_reviewed: bool
    disputed: bool


class TestRecord(BaseModel):
    """Một dòng của records.jsonl. Bản ghi đã ghi không bị sửa tại chỗ."""

    __test__: ClassVar[bool] = False  # tránh pytest coi đây là lớp test
    model_config = ConfigDict(extra="forbid")

    record_id: str
    run_id: str
    case_id: str
    group: Literal["unit", "contract", "agent", "integration", "e2e"]
    target: str
    purpose: str = Field(min_length=1)
    sample_id: str | None = None
    domain: str | None = None
    difficulty: Literal["easy", "medium", "hard"] | None = None
    input_ref: Ref | None = None
    expected: Ref | None = None
    actual: Ref | None = None
    status: Literal["passed", "failed", "error", "skipped"]
    skip_reason: str | None = None
    failure: Failure | None = None
    metrics: dict[str, Metric] = Field(default_factory=dict)
    latency_ms: int | None = Field(default=None, ge=0)
    tokens: Tokens | None = None
    attempts: int = Field(ge=1)
    review: Review | None = None
    flags: Flags
    created_at: datetime

    @model_validator(mode="after")
    def _check_status_fields(self) -> Self:
        if self.status == "skipped" and not self.skip_reason:
            raise ValueError("ca bị bỏ qua phải có skip_reason")
        if self.status in ("failed", "error") and self.failure is None:
            raise ValueError("ca không đạt hoặc lỗi phải có failure")
        return self


class Candidate(BaseModel):
    option_id: str
    config_ref: str
    run_id: str
    metrics: dict[str, float | None]
    tokens_per_case: float | None = None
    latency_p95_ms: float | None = None
    excluded: bool
    excluded_reason: str | None = None


class SelectionRule(BaseModel):
    primary_metric: str
    tie_cases: Literal[3] = 3
    tie_continuous: float = 0.03
    tiebreakers: list[Literal["tokens", "latency"]] | None = None

    @field_validator("tie_continuous")
    @classmethod
    def _fixed_tie_threshold(cls, value: float) -> float:
        if value != 0.03:
            raise ValueError("ngưỡng hòa chỉ số liên tục cố định là 0,03 (FR-038)")
        return value


class SelectionDecision(BaseModel):
    """Quyết định chọn phương án cho một agent hoặc cho cả hệ thống; chỉ dùng số liệu dev."""

    model_config = ConfigDict(extra="forbid")

    decision_id: str
    subject: str
    benchmark_round: int = Field(ge=1)
    candidates: list[Candidate] = Field(min_length=2)
    rule: SelectionRule
    outcome: Literal["clear_winner", "tie_broken_by_cost", "no_clear_winner"] | None = None
    chosen_option_id: str
    reason: str = Field(min_length=1)
    frozen_config_hash: str = Field(pattern=_SHA256)
    created_at: datetime
