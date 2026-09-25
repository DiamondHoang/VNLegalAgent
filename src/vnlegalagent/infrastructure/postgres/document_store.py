"""PostgreSQL implementation of the DocumentStore port (member A)."""

from typing import Any

from vnlegalagent.contracts import DocumentChunk, DocumentMetadata
from vnlegalagent.contracts.common import HierarchyPath


class PostgresDocumentStore:
    def __init__(self, pool: object) -> None:
        self._pool = pool

    async def find_documents(self, *, so_ky_hieu=None, title=None, metadata_filters=None) -> list[DocumentMetadata]:
        raise NotImplementedError

    async def get_documents_by_ids(self, document_ids: list[str]) -> list[DocumentMetadata]:
        raise NotImplementedError

    async def get_chunks_by_document(
        self, document_ids: list[str], *, hierarchy_path: HierarchyPath | None = None
    ) -> list[DocumentChunk]:
        raise NotImplementedError

    async def get_chunks_by_ids(self, chunk_ids: list[str]) -> list[DocumentChunk]:
        raise NotImplementedError

    async def search_chunks_by_document_keyword(
        self, document_ids: list[str], *, keyword: str
    ) -> list[DocumentChunk]:
        raise NotImplementedError
