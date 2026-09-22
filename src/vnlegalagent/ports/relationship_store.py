"""Port for incoming legal-effect relationship traversal."""

from typing import Protocol, runtime_checkable

from vnlegalagent.contracts import LegalRelationships, RelationshipType


@runtime_checkable
class RelationshipStore(Protocol):
    """Read recursive incoming relationship trees for root documents."""

    async def get_incoming_trees(
        self,
        document_ids: list[str],
        *,
        relationship_types: list[RelationshipType],
        max_depth: int,
    ) -> LegalRelationships: ...
