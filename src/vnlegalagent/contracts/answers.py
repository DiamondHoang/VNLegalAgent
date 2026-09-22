"""Contracts for the final evidence-grounded legal answer."""

from datetime import date

from .common import ContractModel


class SupportedClaim(ContractModel):
    claim_id: str
    claim: str
    doc_ids: list[str]
    source_chunk_ids: list[str]


class Citation(ContractModel):
    citation_id: str
    doc_id: str
    chunk_id: str
    quote: str


class RejectedClaim(ContractModel):
    """A candidate claim excluded from the final grounded answer."""

    claim_id: str
    claim: str
    reason: str
    doc_ids: list[str]
    source_chunk_ids: list[str]


class GroundedLegalAnswer(ContractModel):
    answer: str | None
    as_of_date: date | None
    supported_claims: list[SupportedClaim]
    citations: list[Citation]
    rejected_claims: list[RejectedClaim]
