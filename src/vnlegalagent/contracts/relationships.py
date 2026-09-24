"""Recursive legal relationship tree contracts."""

from .common import ContractModel
from .enums import RelationshipCategory, RelationshipType


class RelationshipNode(ContractModel):
    document_id: str
    relationship: RelationshipType
    name: str
    category: RelationshipCategory
    changes_document: bool
    affected_by: list["RelationshipNode"]


class RelationshipTree(ContractModel):
    document_id: str
    affected_by: list[RelationshipNode]


class LegalRelationships(ContractModel):
    documents: list[RelationshipTree]
