"""Neo4j implementation of the RelationshipStore port (member B)."""

from vnlegalagent.contracts import LegalRelationships, RelationshipType


class Neo4jRelationshipStore:
    def __init__(self, driver: object, database: str = "neo4j") -> None:
        self._driver = driver
        self._database = database

    async def get_incoming_trees(
        self,
        document_ids: list[str],
        *,
        relationship_types: list[RelationshipType],
        max_depth: int,
    ) -> LegalRelationships:
        raise NotImplementedError
