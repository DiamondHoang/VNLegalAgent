"""Shared output contracts for the VNLegalAgent pipeline."""

from .answers import Citation, GroundedLegalAnswer, RejectedClaim, SupportedClaim
from .changes import Change, ChangeNode, DocumentChangeResult, DocumentChangeTree
from .enums import (
    AgentName,
    ChangeAction,
    DocumentRetrievalAction,
    RelationshipCategory,
    RelationshipType,
    ValidityStatus,
)
from .inputs import (
    ChangeExtractionRequest,
    DocumentRetrievalRequest,
    EvidenceFusionRequest,
    GroundedAnswerRequest,
    QueryPlanningRequest,
    RelationshipRetrievalRequest,
    RetrievalCapability,
    SemanticRetrievalRequest,
    TemporalValidityRequest,
)
from .relationships import (
    LegalRelationships,
    RelationshipDocumentMetadata,
    RelationshipNode,
    RelationshipTree,
)
from .retrieval import (
    DocumentChunk,
    DocumentEvidence,
    DocumentMetadata,
    RetrievalContext,
    RetrievalPlan,
    SemanticCandidate,
    SemanticCandidates,
    ScoredDocumentChunk,
)
from .validity import (
    DocumentValidityResult,
    HierarchyValidityResult,
    MissingEffectiveDate,
    ValidityConflict,
    ValidityDecision,
)

__all__ = [
    "Change",
    "ChangeAction",
    "ChangeExtractionRequest",
    "ChangeNode",
    "Citation",
    "DocumentChangeResult",
    "DocumentChangeTree",
    "DocumentChunk",
    "DocumentEvidence",
    "DocumentMetadata",
    "DocumentRetrievalAction",
    "DocumentRetrievalRequest",
    "DocumentValidityResult",
    "GroundedLegalAnswer",
    "GroundedAnswerRequest",
    "HierarchyValidityResult",
    "LegalRelationships",
    "MissingEffectiveDate",
    "AgentName",
    "EvidenceFusionRequest",
    "QueryPlanningRequest",
    "RejectedClaim",
    "RelationshipNode",
    "RelationshipDocumentMetadata",
    "RelationshipCategory",
    "RelationshipRetrievalRequest",
    "RelationshipTree",
    "RelationshipType",
    "RetrievalCapability",
    "RetrievalContext",
    "RetrievalPlan",
    "ScoredDocumentChunk",
    "SemanticCandidate",
    "SemanticCandidates",
    "SemanticRetrievalRequest",
    "SupportedClaim",
    "ValidityConflict",
    "ValidityDecision",
    "ValidityStatus",
    "TemporalValidityRequest",
]
