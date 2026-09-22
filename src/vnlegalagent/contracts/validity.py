"""Contracts produced by the deterministic temporal validity engine."""

from datetime import date

from .common import ContractModel, HierarchyPath
from .enums import ValidityStatus


class DocumentValidityResult(ContractModel):
    doc_id: str
    status: ValidityStatus


class HierarchyValidityResult(ContractModel):
    doc_id: str
    hierarchy_path: HierarchyPath
    status: ValidityStatus
    effective_text: str | None
    valid_from: date | None
    valid_to: date | None
    applied_source_chunk_ids: list[str]


class ValidityConflict(ContractModel):
    """An unresolved conflict between legal changes for a document location."""

    doc_id: str
    hierarchy_path: HierarchyPath | None
    source_chunk_ids: list[str]
    reason: str


class MissingEffectiveDate(ContractModel):
    """A legal change that cannot be ordered because date fields are missing."""

    doc_id: str
    source_chunk_ids: list[str]
    missing_fields: list[str]
    reason: str


class ValidityDecision(ContractModel):
    as_of_date: date
    document_results: list[DocumentValidityResult]
    hierarchy_results: list[HierarchyValidityResult]
    conflicts: list[ValidityConflict]
    missing_effective_dates: list[MissingEffectiveDate]
