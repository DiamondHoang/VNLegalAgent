"""Legal Relationship Agent entry point (member B)."""

from vnlegalagent.contracts import LegalRelationships, RelationshipRetrievalRequest
from vnlegalagent.ports import RelationshipStore


class LegalRelationshipAgent:
    def __init__(self, store: RelationshipStore) -> None:
        self._store = store

    async def run(self, request: RelationshipRetrievalRequest) -> LegalRelationships:
        raise NotImplementedError("Member B: retrieve incoming relationship trees")
