"""Legal Document Retrieval: hàm thuần trên `DocumentStore` (bọc tool LangChain ở orchestration)."""

from vnlegalagent.agents.legal_document_retrieval.service import (
    FILTERABLE_FIELDS,
    DocumentRetrievalResult,
    retrieve_documents,
    sanitize_metadata_filters,
)

__all__ = [
    "FILTERABLE_FIELDS",
    "DocumentRetrievalResult",
    "retrieve_documents",
    "sanitize_metadata_filters",
]
