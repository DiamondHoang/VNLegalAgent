#service.py

"""Relationship traversal and recursive tree construction use cases (member B)."""

from vnlegalagent.contracts import LegalRelationships, RelationshipRetrievalRequest
from vnlegalagent.ports import RelationshipStore


async def retrieve_relationships(
    request: RelationshipRetrievalRequest,
    store: RelationshipStore,
) -> LegalRelationships:
    return await store.get_incoming_trees(
        request.document_ids,
        relationship_types=request.relationship_types,
        max_depth=request.max_depth,
    )