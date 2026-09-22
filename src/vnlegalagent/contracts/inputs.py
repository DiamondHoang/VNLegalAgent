"""Input contracts for every agent in the VNLegalAgent pipeline."""

from datetime import date
from typing import Any

from pydantic import Field

from .changes import DocumentChangeResult
from .common import ContractModel, HierarchyPath
from .enums import AgentName, DocumentRetrievalAction, RelationshipType
from .relationships import LegalRelationships
from .retrieval import (
    DocumentEvidence,
    RetrievalContext,
    RetrievalPlan,
    SemanticCandidates,
)
from .validity import ValidityDecision


class RetrievalCapability(ContractModel):
    agent: AgentName
    description: str
    actions: list[str]
    required_inputs: list[str]
    optional_inputs: list[str]
    output_contract: str
    execution_conditions: list[str]
    estimated_cost: str | None


class QueryPlanningRequest(ContractModel):
    query: str
    capability_catalog: list[RetrievalCapability]


class DocumentRetrievalRequest(ContractModel):
    action: DocumentRetrievalAction
    document_ids: list[str] = Field(default_factory=list)
    so_ky_hieu: str | None = None
    title: str | None = None
    metadata_filters: dict[str, Any] = Field(default_factory=dict)
    chunk_ids: list[str] = Field(default_factory=list)
    hierarchy_path: HierarchyPath | None = None


class SemanticRetrievalRequest(ContractModel):
    query: str
    doc_ids: list[str] | None = None
    top_k: int = Field(default=10, ge=1)
    min_score: float | None = Field(default=None, ge=-1.0, le=1.0)


class RelationshipRetrievalRequest(ContractModel):
    document_ids: list[str] = Field(min_length=1)
    relationship_types: list[RelationshipType] = Field(
        default_factory=lambda: list(RelationshipType)
    )
    max_depth: int = Field(default=5, ge=1)


class EvidenceFusionRequest(ContractModel):
    document_evidence: list[DocumentEvidence] = Field(default_factory=list)
    semantic_candidates: list[SemanticCandidates] = Field(default_factory=list)
    legal_relationships: list[LegalRelationships] = Field(default_factory=list)


class ChangeExtractionRequest(ContractModel):
    retrieval_context: RetrievalContext


class TemporalValidityRequest(ContractModel):
    as_of_date: date
    retrieval_context: RetrievalContext
    document_changes: DocumentChangeResult


class GroundedAnswerRequest(ContractModel):
    query: str
    as_of_date: date | None
    retrieval_context: RetrievalContext
    document_changes: DocumentChangeResult
    validity_decision: ValidityDecision
