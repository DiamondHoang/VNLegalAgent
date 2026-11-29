"""Legal Relationship Retrieval: duyệt quan hệ có giới hạn độ sâu và số văn bản."""

from vnlegalagent.agents.legal_relationship_retrieval.service import (
    RelationshipResult,
    retrieve_relationships,
)

__all__ = ["RelationshipResult", "retrieve_relationships"]
