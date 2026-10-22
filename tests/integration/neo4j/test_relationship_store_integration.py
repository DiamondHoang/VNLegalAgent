import json
import os
from pathlib import Path
import unittest

from database.neo4j.import_graph import LEGAL_EFFECT_TYPES, RELATIONSHIP_TYPES
from vnlegalagent.contracts import (
    RelationshipCategory,
    RelationshipDocumentMetadata,
    RelationshipType,
)
from vnlegalagent.infrastructure.neo4j.client import (
    Neo4jSettings,
    create_neo4j_driver,
)
from vnlegalagent.infrastructure.neo4j.relationship_store import (
    Neo4jRelationshipStore,
)


@unittest.skipUnless(
    os.getenv("RUN_MEMBER_B_NEO4J_INTEGRATION") == "1",
    "Requires the isolated Member B Neo4j test container",
)
class Neo4jRelationshipIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        fixtures = Path(__file__).resolve().parents[2] / "fixtures"
        metadata = json.loads(
            (fixtures / "member_b_metadata.json").read_text(encoding="utf-8")
        )
        edges = json.loads(
            (fixtures / "member_b_relationships.json").read_text(
                encoding="utf-8"
            )
        )
        self.by_id = {row["id"]: row for row in metadata}

        settings = Neo4jSettings(
            uri="bolt://127.0.0.1:7687",
            username="neo4j",
            password="member-b-test-only",
        )
        self.driver = create_neo4j_driver(settings)
        self.addAsyncCleanup(self.driver.close)
        await self.driver.verify_connectivity()

        await self.driver.execute_query(
            """
            UNWIND $rows AS row
            MERGE (document:Document {id: row.id})
            SET document += row
            """,
            parameters_={"rows": metadata},
            database_=settings.database,
        )

        for edge in edges:
            # Only validated enum values are inserted into the query syntax.
            rel_type = RelationshipType(
                RELATIONSHIP_TYPES[edge["relationship"]]
            ).value
            modifying = rel_type in LEGAL_EFFECT_TYPES

            await self.driver.execute_query(
                f"""
                MATCH (source:Document {{id: $source_id}})
                MATCH (target:Document {{id: $target_id}})
                MERGE (source)-[rel:`{rel_type}`]->(target)
                SET rel.name = $name,
                    rel.category = $category,
                    rel.changes_document = $changes_document
                """,
                parameters_={
                    "source_id": edge["doc_id"],
                    "target_id": edge["other_doc_id"],
                    "name": edge["relationship"],
                    "category": (
                        "LEGAL_EFFECT" if modifying else "INFORMATIONAL"
                    ),
                    "changes_document": modifying,
                },
                database_=settings.database,
            )

        self.store = Neo4jRelationshipStore(
            self.driver, database=settings.database
        )

    async def test_incoming_traversal_filter_and_metadata(self):
        result = await self.store.get_incoming_trees(
            ["179420"],
            relationship_types=[RelationshipType.CAN_CU],
            max_depth=2,
        )

        self.assertEqual(len(result.documents), 1)
        root = result.documents[0]
        self.assertEqual(root.document_id, "179420")
        self.assertEqual(len(root.affected_by), 1)

        child = root.affected_by[0]
        self.assertEqual(child.document_id, "179962")
        self.assertEqual(len(child.affected_by), 1)

        grandchild = child.affected_by[0]
        self.assertEqual(grandchild.document_id, "180152")
        self.assertEqual(grandchild.affected_by, [])

        for node in (root, child, grandchild):
            expected = RelationshipDocumentMetadata.model_validate({
                key: value
                for key, value in self.by_id[node.document_id].items()
                if key != "id"
            })
            self.assertEqual(node.metadata, expected)

        for node in (child, grandchild):
            self.assertEqual(node.relationship, RelationshipType.CAN_CU)
            self.assertEqual(
                node.category, RelationshipCategory.INFORMATIONAL
            )
            self.assertFalse(node.changes_document)

    async def test_outgoing_edge_does_not_become_an_incoming_child(self):
        result = await self.store.get_incoming_trees(
            ["180152"],
            relationship_types=list(RelationshipType),
            max_depth=2,
        )

        self.assertEqual(len(result.documents), 1)
        self.assertEqual(result.documents[0].document_id, "180152")
        self.assertEqual(result.documents[0].affected_by, [])