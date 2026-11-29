"""Hợp đồng đầu vào/đầu ra của các agent.

Nguồn chuẩn: `docs/architecture_examples/contracts.schema.json`. Test hợp đồng
(`tests/contract/test_schemas.py`) bắt buộc JSON Schema sinh từ các model này khớp nguồn đó.
"""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class _Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------- Kiểu liệt kê chung


class DocumentRetrievalAction(StrEnum):
    FIND_DOCUMENTS = "FIND_DOCUMENTS"
    GET_DOCUMENTS_BY_IDS = "GET_DOCUMENTS_BY_IDS"
    GET_CHUNKS_BY_DOCUMENT = "GET_CHUNKS_BY_DOCUMENT"
    GET_CHUNKS_BY_IDS = "GET_CHUNKS_BY_IDS"
    SEARCH_CHUNKS_BY_DOCUMENT_KEYWORD = "SEARCH_CHUNKS_BY_DOCUMENT_KEYWORD"


class RelationshipType(StrEnum):
    BAI_BO = "BAI_BO"
    BAN_DICH = "BAN_DICH"
    CAN_CU = "CAN_CU"
    DAN_CHIEU = "DAN_CHIEU"
    DINH_CHI_THI_HANH = "DINH_CHI_THI_HANH"
    DINH_CHINH = "DINH_CHINH"
    HOP_NHAT = "HOP_NHAT"
    HUONG_DAN_AP_DUNG = "HUONG_DAN_AP_DUNG"
    QUY_DINH_CHI_TIET_HUONG_DAN_THI_HANH = "QUY_DINH_CHI_TIET_HUONG_DAN_THI_HANH"
    SUA_DOI_BO_SUNG = "SUA_DOI_BO_SUNG"
    TAM_NGUNG_HIEU_LUC = "TAM_NGUNG_HIEU_LUC"
    THAY_THE = "THAY_THE"
    BO_SUNG = "BO_SUNG"
    GIAI_THICH = "GIAI_THICH"
    CONG_BO = "CONG_BO"


class RelationshipCategory(StrEnum):
    LEGAL_EFFECT = "LEGAL_EFFECT"
    INFORMATIONAL = "INFORMATIONAL"


class ChangeAction(StrEnum):
    BAI_BO = "BAI_BO"
    DINH_CHI_THI_HANH = "DINH_CHI_THI_HANH"
    DINH_CHINH = "DINH_CHINH"
    SUA_DOI_BO_SUNG = "SUA_DOI_BO_SUNG"
    TAM_NGUNG_HIEU_LUC = "TAM_NGUNG_HIEU_LUC"
    THAY_THE = "THAY_THE"
    BO_SUNG = "BO_SUNG"


class ValidityStatus(StrEnum):
    CHUA_CO_HIEU_LUC = "CHUA_CO_HIEU_LUC"
    CON_HIEU_LUC = "CON_HIEU_LUC"
    HET_HIEU_LUC_MOT_PHAN = "HET_HIEU_LUC_MOT_PHAN"
    HET_HIEU_LUC_TOAN_BO = "HET_HIEU_LUC_TOAN_BO"
    TAM_NGUNG_HIEU_LUC = "TAM_NGUNG_HIEU_LUC"
    KHONG_XAC_DINH = "KHONG_XAC_DINH"


# ---------------------------------------------------------------- Query Planning


class QueryPlanningRequest(_Contract):
    query: str


class RetrievalPlan(_Contract):
    query: str
    selected_agent: Literal["LEGAL_DOCUMENT_RETRIEVAL", "HYBRID_RETRIEVAL"]


# ---------------------------------------------------------------- Legal Document Retrieval


class DocumentRetrievalRequest(_Contract):
    action: DocumentRetrievalAction
    document_ids: list[str] = Field(default_factory=list)
    so_ky_hieu: str | None = None
    title: str | None = None
    metadata_filters: dict[str, Any] = Field(default_factory=dict)
    chunk_ids: list[str] = Field(default_factory=list)
    hierarchy_path: dict[str, Any] | None = None
    affected_document_id: str | None = None
    keyword: str | None = None


class DocumentMetadata(_Contract):
    id: str
    title: str | None
    so_ky_hieu: str | None
    ngay_ban_hanh: date | None
    loai_van_ban: str | None
    ngay_co_hieu_luc: date | None
    ngay_het_hieu_luc: date | None
    nganh: str | None
    linh_vuc: str | None
    co_quan_ban_hanh: str | None
    chuc_danh: str | None
    nguoi_ky: str | None
    pham_vi: str | None
    tinh_trang_hieu_luc: str | None
    has_relationship: bool


class DocumentChunk(_Contract):
    id: int
    qdrant_id: str
    chunk_id: str
    doc_id: str
    chunk_type: str | None
    hierarchy_path: dict[str, Any]
    content_text: str


class DocumentEvidence(_Contract):
    documents: list[DocumentMetadata]
    document_chunks: list[DocumentChunk]


# ---------------------------------------------------------------- Hybrid Retrieval


class SemanticRetrievalRequest(_Contract):
    query: str
    doc_ids: list[str] | None = None
    top_k: int = Field(default=20, ge=1)
    min_score: float | None = Field(default=None, ge=-1.0, le=1.0)


class SemanticCandidate(_Contract):
    rank: int = Field(ge=1)
    qdrant_id: str
    chunk_id: str
    doc_id: str
    score: float


class SemanticCandidates(_Contract):
    matches: list[SemanticCandidate]


# ---------------------------------------------------------------- Legal Relationship Retrieval


class RelationshipRetrievalRequest(_Contract):
    document_ids: list[str] = Field(min_length=1)
    relationship_types: list[RelationshipType] = Field(default_factory=list)
    max_depth: int = Field(default=5, ge=1)
    include_outgoing: bool = False  # thêm văn bản mà gốc tác động/dẫn chiếu (cạnh đi ra, độ sâu 1)


class RelationshipDocumentMetadata(_Contract):
    title: str | None = None
    so_ky_hieu: str | None = None
    ngay_ban_hanh: str | None = None
    loai_van_ban: str | None = None
    ngay_co_hieu_luc: str | None = None
    ngay_het_hieu_luc: str | None = None
    nganh: str | None = None
    linh_vuc: str | None = None
    co_quan_ban_hanh: str | None = None
    chuc_danh: str | None = None
    nguoi_ky: str | None = None
    pham_vi: str | None = None
    tinh_trang_hieu_luc: str | None = None
    has_relationship: bool | None = None


class RelationshipNode(_Contract):
    document_id: str
    metadata: RelationshipDocumentMetadata | None = None
    relationship: RelationshipType
    name: str
    category: RelationshipCategory
    changes_document: bool
    direction: Literal["incoming", "outgoing"] = (
        "incoming"  # outgoing: gốc là bên tác động/dẫn chiếu
    )
    affected_by: list[RelationshipNode]


class RelationshipTree(_Contract):
    document_id: str
    metadata: RelationshipDocumentMetadata | None = None
    affected_by: list[RelationshipNode]


class LegalRelationships(_Contract):
    documents: list[RelationshipTree]


# ---------------------------------------------------------------- Evidence Fusion


class EvidenceFusionRequest(_Contract):
    document_evidence: list[DocumentEvidence] = Field(default_factory=list)
    semantic_candidates: list[SemanticCandidates] = Field(default_factory=list)
    legal_relationships: list[LegalRelationships] = Field(default_factory=list)


class ScoredDocumentChunk(_Contract):
    id: int
    qdrant_id: str
    chunk_id: str
    doc_id: str
    chunk_type: str | None
    hierarchy_path: dict[str, Any]
    content_text: str
    semantic_score: float | None


class RetrievalContext(_Contract):
    documents: list[DocumentMetadata]
    document_chunks: list[ScoredDocumentChunk]
    relationship_trees: list[RelationshipTree]


# ---------------------------------------------------------------- Change Extraction


class LegalEvidenceRequest(_Contract):
    retrieval_context: RetrievalContext


class Change(_Contract):
    action: ChangeAction
    target_hierarchy_path: dict[str, Any] | None
    old_text: str | None
    new_text: str | None
    source_chunk_ids: list[str]


class ChangeNode(_Contract):
    document_id: str
    relationship: RelationshipType
    name: str
    category: RelationshipCategory
    changes_document: bool
    changes: list[Change]
    affected_by: list[ChangeNode]
    direction: Literal["incoming", "outgoing"] = (
        "incoming"  # như RelationshipNode: outgoing = văn bản cha tác động lên nút
    )


class DocumentChangeTree(_Contract):
    document_id: str
    affected_by: list[ChangeNode]


class DocumentChangeResult(_Contract):
    document_change_trees: list[DocumentChangeTree]


# ---------------------------------------------------------------- Temporal Validity


class TemporalValidityRequest(_Contract):
    as_of_date: date
    retrieval_context: RetrievalContext
    document_changes: DocumentChangeResult


class DocumentValidityResult(_Contract):
    doc_id: str
    status: ValidityStatus


class HierarchyValidityResult(_Contract):
    doc_id: str
    hierarchy_path: dict[str, Any]
    status: ValidityStatus
    effective_text: str | None
    valid_from: date | None
    valid_to: date | None
    applied_source_chunk_ids: list[str]


class ValidityConflict(_Contract):
    """An unresolved conflict between legal changes for a document location."""

    doc_id: str
    hierarchy_path: dict[str, Any] | None
    source_chunk_ids: list[str]
    reason: str


class MissingEffectiveDate(_Contract):
    """A legal change that cannot be ordered because date fields are missing."""

    doc_id: str
    source_chunk_ids: list[str]
    missing_fields: list[str]
    reason: str


class ValidityDecision(_Contract):
    as_of_date: date
    document_results: list[DocumentValidityResult]
    hierarchy_results: list[HierarchyValidityResult]
    conflicts: list[ValidityConflict]
    missing_effective_dates: list[MissingEffectiveDate]


# ---------------------------------------------------------------- Grounded Answer


class GroundedAnswerRequest(_Contract):
    query: str
    as_of_date: date | None
    retrieval_context: RetrievalContext
    document_changes: DocumentChangeResult
    validity_decision: ValidityDecision


class SupportedClaim(_Contract):
    claim_id: str
    claim: str
    doc_ids: list[str]
    source_chunk_ids: list[str]


class Citation(_Contract):
    citation_id: str
    doc_id: str
    chunk_id: str
    quote: str


class RejectedClaim(_Contract):
    """A candidate claim excluded from the final grounded answer."""

    claim_id: str
    claim: str
    reason: str
    doc_ids: list[str]
    source_chunk_ids: list[str]


class GroundedLegalAnswer(_Contract):
    answer: str | None
    as_of_date: date | None
    supported_claims: list[SupportedClaim]
    citations: list[Citation]
    rejected_claims: list[RejectedClaim]
