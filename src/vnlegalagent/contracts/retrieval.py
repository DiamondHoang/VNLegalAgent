"""Contracts produced by planning, document, semantic, and fusion agents."""

from datetime import date
from typing import Literal

from pydantic import Field

from .common import ContractModel, HierarchyPath
from .enums import AgentName
from .relationships import RelationshipTree


class RetrievalPlan(ContractModel):
    query: str
    selected_agent: Literal[
        AgentName.LEGAL_DOCUMENT_RETRIEVAL,
        AgentName.SEMANTIC_RETRIEVAL,
    ]


class DocumentMetadata(ContractModel):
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


class DocumentChunk(ContractModel):
    id: int
    qdrant_id: str
    chunk_id: str
    doc_id: str
    chunk_type: str | None
    hierarchy_path: HierarchyPath
    content_text: str


class DocumentEvidence(ContractModel):
    documents: list[DocumentMetadata]
    document_chunks: list[DocumentChunk]


class SemanticCandidate(ContractModel):
    rank: int = Field(ge=1)
    qdrant_id: str
    chunk_id: str
    doc_id: str
    score: float


class SemanticCandidates(ContractModel):
    matches: list[SemanticCandidate]


class ScoredDocumentChunk(DocumentChunk):
    semantic_score: float | None


class RetrievalContext(ContractModel):
    documents: list[DocumentMetadata]
    document_chunks: list[ScoredDocumentChunk]
    relationship_trees: list[RelationshipTree]
