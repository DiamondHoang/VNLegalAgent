"""Neo4j implementation of the RelationshipStore port (member B)."""

from vnlegalagent.contracts import (
    LegalRelationships, 
    RelationshipDocumentMetadata,
    RelationshipType,
    RelationshipNode,
    RelationshipTree,
)

from .queries import INCOMING_RELATIONSHIP_QUERY

def map_metadata(properties: dict) -> RelationshipDocumentMetadata:
    return RelationshipDocumentMetadata.model_validate({
        key: properties[key]
        for key in RelationshipDocumentMetadata.model_fields
        if key in properties
    })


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
        if max_depth < 1:
            raise ValueError("max_depth must be at least 1")

        roots = [
            RelationshipTree(
                document_id=document_id,
                metadata=None,
                affected_by=[],
            )
            for document_id in document_ids
        ]

        #Each entry contains a node to expand and IDs on its own path
        #BFS is a layered approach to building a relational tree that points to specific points, limits depth, and avoids loops.
        frontier = [(root, {root.document_id}) for root in roots]

        for depth in range(max_depth):
            if not frontier:
                break

            #Query each document one per level, even if several paths use it
            target_ids = list(dict.fromkeys(node.document_id for node, visited in frontier))

            records, _, _ = await self._driver.execute_query(
                INCOMING_RELATIONSHIP_QUERY,
                parameters_={
                    "document_ids": target_ids,
                    "relationship_types": [
                        relationship.value for relationship in relationship_types
                    ],
                },
                database_=self._database,
                routing_="r",
            )

            records_by_target = {}
            for record in records:
                target_id = str(record["target"]["id"])
                records_by_target.setdefault(target_id,[]).append(record)

            missing = set(target_ids) - set(records_by_target)
            if missing:
                raise ValueError(f"Requested documents not found: {sorted(missing)}")

            next_frontier = []

            for node, visited in frontier:
                incoming = records_by_target[node.document_id]
                node.metadata = map_metadata(incoming[0]["target"])

                for record in incoming:
                    source = record["source"]
                    if source is None:
                        continue

                    source_id = str(source["id"])
                    child = RelationshipNode(
                        document_id = source_id,
                        metadata=map_metadata(source),
                        relationship=record["relationship_type"],
                        name=record["name"],
                        category=record["category"],
                        changes_document=record["changes_document"],
                        affected_by=[],
                    )

                    node.affected_by.append(child)

                    #Keep a repeated node, but stop expanding that path

                    if depth + 1 < max_depth and source_id not in visited:
                        next_frontier.append((child, visited | {source_id}))

            frontier = next_frontier

        return LegalRelationships(documents=roots)