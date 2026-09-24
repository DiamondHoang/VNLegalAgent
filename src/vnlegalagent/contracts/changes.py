"""Contracts for legal changes extracted from relationship trees."""

from datetime import date

from .common import ContractModel, HierarchyPath
from .enums import ChangeAction, RelationshipCategory, RelationshipType


class Change(ContractModel):
    action: ChangeAction
    target_hierarchy_path: HierarchyPath | None
    old_text: str | None
    new_text: str | None
    effective_from: date | None
    effective_to: date | None
    source_chunk_ids: list[str]
    confidence: float


class ChangeNode(ContractModel):
    document_id: str
    relationship: RelationshipType
    name: str
    category: RelationshipCategory
    changes_document: bool
    changes: list[Change]
    affected_by: list["ChangeNode"]


class DocumentChangeTree(ContractModel):
    document_id: str
    affected_by: list[ChangeNode]


class DocumentChangeResult(ContractModel):
    document_change_trees: list[DocumentChangeTree]
