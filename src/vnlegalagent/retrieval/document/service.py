"""Document retrieval use cases and action dispatch (member A).

This layer is deterministic: given a request and a store, the result is fully
reproducible without an LLM in the loop. That is what makes the unit tests
meaningful and what keeps evidence stable across runs.

It also performs the metadata back-fill. Chunk-returning actions add the
metadata of every ``doc_id`` present in their results, at the cost of one
extra ``get_documents_by_ids`` round trip. Without it a chunk-only result
carries no ``has_relationship``, and the orchestration layer has nothing to
branch on.
"""

from __future__ import annotations

from vnlegalagent.contracts import (
    DocumentEvidence,
    DocumentRetrievalAction,
    DocumentRetrievalRequest,
)
from vnlegalagent.infrastructure.postgres.errors import InvalidRetrievalRequest
from vnlegalagent.ports import DocumentStore

CHUNK_ACTIONS = frozenset(
    {
        DocumentRetrievalAction.GET_CHUNKS_BY_DOCUMENT,
        DocumentRetrievalAction.GET_CHUNKS_BY_IDS,
        DocumentRetrievalAction.SEARCH_CHUNKS_BY_DOCUMENT_KEYWORD,
    }
)


async def retrieve_documents(
    request: DocumentRetrievalRequest,
    store: DocumentStore,
    *,
    back_fill_metadata: bool = True,
) -> DocumentEvidence:
    """Dispatch one :class:`DocumentRetrievalAction` against the store."""
    action = request.action

    if action is DocumentRetrievalAction.FIND_DOCUMENTS:
        documents = await store.find_documents(
            so_ky_hieu=request.so_ky_hieu,
            title=request.title,
            metadata_filters=request.metadata_filters or None,
        )
        return DocumentEvidence(documents=documents, document_chunks=[])

    if action is DocumentRetrievalAction.GET_DOCUMENTS_BY_IDS:
        documents = await store.get_documents_by_ids(list(request.document_ids))
        return DocumentEvidence(documents=documents, document_chunks=[])

    if action is DocumentRetrievalAction.GET_CHUNKS_BY_DOCUMENT:
        if not request.document_ids:
            raise InvalidRetrievalRequest(
                "GET_CHUNKS_BY_DOCUMENT requires at least one document_id"
            )
        chunks = await store.get_chunks_by_document(
            list(request.document_ids),
            hierarchy_path=request.hierarchy_path,
        )
    elif action is DocumentRetrievalAction.GET_CHUNKS_BY_IDS:
        if not request.chunk_ids:
            raise InvalidRetrievalRequest(
                "GET_CHUNKS_BY_IDS requires at least one chunk_id"
            )
        chunks = await store.get_chunks_by_ids(list(request.chunk_ids))
    elif action is DocumentRetrievalAction.SEARCH_CHUNKS_BY_DOCUMENT_KEYWORD:
        # The contract's model_validator already guarantees these are present;
        # this keeps the service honest when called outside that path.
        if not request.document_ids or not request.keyword:
            raise InvalidRetrievalRequest(
                "SEARCH_CHUNKS_BY_DOCUMENT_KEYWORD requires document_ids and keyword"
            )
        chunks = await store.search_chunks_by_document_keyword(
            list(request.document_ids),
            keyword=request.keyword,
        )
    else:  # pragma: no cover - the enum is closed
        raise InvalidRetrievalRequest(f"Unsupported action: {action}")

    documents = []
    if back_fill_metadata and chunks:
        documents = await _back_fill(store, chunks)
    return DocumentEvidence(documents=documents, document_chunks=chunks)


async def _back_fill(store: DocumentStore, chunks) -> list:
    """Fetch metadata for the documents the chunks belong to.

    Order follows first appearance among the chunks, so the ranking implied by
    the chunk order carries over to the document list.
    """
    seen: list[str] = []
    for chunk in chunks:
        if chunk.doc_id not in seen:
            seen.append(chunk.doc_id)
    if not seen:
        return []
    return await store.get_documents_by_ids(seen)


def missing_document_ids(requested: list[str], found: list) -> list[str]:
    """IDs that were asked for but not present in the result.

    Reported through logs and tool text only. ``DocumentEvidence`` sets
    ``extra="forbid"``, so this must never become a field on the contract.
    """
    present = {document.id for document in found}
    return [identifier for identifier in requested if identifier not in present]


__all__ = ["CHUNK_ACTIONS", "missing_document_ids", "retrieve_documents"]
