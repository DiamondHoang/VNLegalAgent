"""Kho văn bản chính thức (PostgreSQL): nguồn duy nhất của bằng chứng."""

from typing import Any, Protocol, runtime_checkable

from vnlegalagent.contracts.agents import DocumentChunk, DocumentMetadata


@runtime_checkable
class DocumentStore(Protocol):
    async def find_documents(
        self,
        *,
        so_ky_hieu: str | None = None,
        title: str | None = None,
        metadata_filters: dict[str, Any] | None = None,
        limit: int | None = None,
    ) -> list[DocumentMetadata]: ...

    async def get_documents_by_ids(self, document_ids: list[str]) -> list[DocumentMetadata]: ...

    async def get_chunks_by_document(
        self, document_id: str, hierarchy_path: dict[str, Any] | None = None
    ) -> list[DocumentChunk]: ...

    async def get_chunks_by_ids(self, chunk_ids: list[str]) -> list[DocumentChunk]: ...

    async def search_chunks_by_keyword(
        self, document_id: str, keyword: str
    ) -> list[DocumentChunk]: ...

    async def get_chunks_page(
        self, document_ids: list[str], *, hierarchy: Any, limit: int = 50, offset: int = 0
    ) -> list[DocumentChunk]: ...

    async def search_chunks_in_documents(
        self, document_ids: list[str], *, keyword: str, limit: int = 20
    ) -> list[DocumentChunk]: ...
