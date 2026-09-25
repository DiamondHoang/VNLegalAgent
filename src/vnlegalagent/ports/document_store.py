"""Port for authoritative legal documents and chunks."""

from typing import Any, Protocol, runtime_checkable

from vnlegalagent.contracts import DocumentChunk, DocumentMetadata
from vnlegalagent.contracts.common import HierarchyPath


@runtime_checkable
class DocumentStore(Protocol):
    """Read official document metadata and text from persistent storage."""

    async def find_documents(
        self,
        *,
        so_ky_hieu: str | None = None,
        title: str | None = None,
        metadata_filters: dict[str, Any] | None = None,
    ) -> list[DocumentMetadata]: ...

    async def get_documents_by_ids(
        self,
        document_ids: list[str],
    ) -> list[DocumentMetadata]: ...

    async def get_chunks_by_document(
        self,
        document_ids: list[str],
        *,
        hierarchy_path: HierarchyPath | None = None,
    ) -> list[DocumentChunk]: ...

    async def get_chunks_by_ids(
        self,
        chunk_ids: list[str],
    ) -> list[DocumentChunk]: ...

    async def search_chunks_by_document_keyword(
        self,
        document_ids: list[str],
        *,
        keyword: str,
    ) -> list[DocumentChunk]: ...
