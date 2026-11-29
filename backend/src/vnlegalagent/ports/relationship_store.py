"""Kho quan hệ văn bản (Neo4j)."""

from datetime import date
from typing import Protocol, runtime_checkable

from vnlegalagent.contracts.agents import RelationshipTree, RelationshipType


@runtime_checkable
class RelationshipStore(Protocol):
    async def get_relationship_trees(
        self,
        document_ids: list[str],
        relationship_types: list[RelationshipType],
        max_depth: int,
        *,
        include_outgoing: bool = False,
        full_traversal: bool = False,
    ) -> list[RelationshipTree]: ...


@runtime_checkable
class CitationResolver(Protocol):
    """Tìm văn bản được dẫn bằng số hiệu trong nội dung văn bản gốc (đồ thị thường thiếu các cạnh này)."""

    async def resolve_citations(
        self, document_ids: list[str], as_of: date | None = None
    ) -> dict[str, list[str]]: ...
