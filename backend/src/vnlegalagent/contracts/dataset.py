"""Mẫu dataset đánh giá (docs/architecture_design.tex, data-model.md mục DatasetSample).

Nhãn chỉ dùng ở evaluator; request gửi cho hệ thống không bao giờ chứa trường nhãn (FR-023).
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Domain = Literal["lao_dong", "thue", "dat_dai", "doanh_nghiep", "moi_truong", "xu_phat_hanh_chinh"]
Difficulty = Literal["easy", "medium", "hard"]
Route = Literal["LEGAL_DOCUMENT_RETRIEVAL", "HYBRID_RETRIEVAL"]

DOMAINS: tuple[Domain, ...] = (
    "lao_dong",
    "thue",
    "dat_dai",
    "doanh_nghiep",
    "moi_truong",
    "xu_phat_hanh_chinh",
)


class AnnotationMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    method: str  # ví dụ "claude_drafted"
    snapshot: str | None = None
    rationale: str  # vì sao đáp án như vậy, dẫn điều/khoản
    provenance: str | None = None


class DatasetSample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    record_type: Literal["e2e"] = "e2e"  # cùng tệp với ca từng agent (record_type="component")
    sample_id: str
    question: str = Field(min_length=5)
    as_of_date: date
    source_group_id: (
        str  # văn bản gốc + chuỗi sửa đổi; giới hạn số câu mỗi nhóm, không phải đặc trưng
    )
    category: str
    domain: Domain
    difficulty: Difficulty
    expected_route: Route
    root_doc_ids: list[str] = Field(default_factory=list)
    reference_doc_ids: list[str] = Field(default_factory=list)
    reference_context_ids: list[str] = Field(default_factory=list)  # chunk_id theo thứ tự chuẩn
    required_evidence_groups: list[list[str]] = Field(default_factory=list)
    related_doc_count: int = Field(default=0, ge=0)  # số văn bản khác có quan hệ với văn bản gốc
    expected_validity: dict[str, str] | None = None  # doc_id -> ValidityStatus tại as_of_date
    context: list[str] = Field(default_factory=list)  # văn bản chunk, builder điền
    groundtruth: str | None = None
    annotation_metadata: AnnotationMetadata

    @model_validator(mode="after")
    def _consistent(self) -> DatasetSample:
        if not self.groundtruth:
            raise ValueError("mẫu phải có groundtruth")
        if not self.reference_context_ids:
            raise ValueError("mẫu phải có reference_context_ids")
        return self


class DatasetManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str
    created_at: datetime
    counts: dict[str, Any]
    document_ids: list[str]
    files: dict[str, str]  # tên tệp -> sha256
    dataset_hash: str
    notes: list[str] = Field(default_factory=list)
