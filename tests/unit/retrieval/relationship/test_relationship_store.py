#test_relationship_store.py

import json
from pathlib import Path
import unittest
from unittest.mock import AsyncMock

from vnlegalagent.contracts import (
    RelationshipCategory,
    RelationshipDocumentMetadata,
    RelationshipType,
)
from vnlegalagent.infrastructure.neo4j.relationship_store import (
    Neo4jRelationshipStore,
)
from database.neo4j.import_graph import (
    LEGAL_EFFECT_TYPES,
    RELATIONSHIP_TYPES,
)


class RelationshipStoreTests(unittest.IsolatedAsyncioTestCase):
    async def test_maps_one_incoming_edge_with_metadata(self):
        fixtures = Path(__file__).resolve().parents[3] / "fixtures"

        metadata = json.loads(
            (fixtures / "member_b_metadata.json").read_text(encoding="utf-8")
        )
        relationships = json.loads(
            (fixtures / "member_b_relationships.json").read_text(encoding="utf-8")
        )
        by_id = {row["id"]: row for row in metadata}
        edge = next(
            row for row in relationships
            if row["doc_id"] == "179962"
            and row["other_doc_id"] == "179420"
        )

        # Proposed query result fields. Edge properties follow import_graph.py.
        record = {
            "target": by_id[edge["other_doc_id"]],
            "source": by_id[edge["doc_id"]],
            "relationship_type": "CAN_CU",
            "name": edge["relationship"],
            "category": "INFORMATIONAL",
            "changes_document": False,
        }

        driver = AsyncMock()
        # execute_query returns records, summary, and column names.
        driver.execute_query.return_value = ([record], None, None)
        store = Neo4jRelationshipStore(driver)

        result = await store.get_incoming_trees(
            ["179420"],
            relationship_types=[RelationshipType.CAN_CU],
            max_depth=1,
        )

        self.assertEqual(len(result.documents), 1)
        root = result.documents[0]
        self.assertEqual(root.document_id, "179420")
        self.assertEqual(len(root.affected_by), 1)

        child = root.affected_by[0]
        self.assertEqual(child.document_id, "179962")
        self.assertEqual(child.relationship, RelationshipType.CAN_CU)
        self.assertEqual(child.name, edge["relationship"])
        self.assertEqual(child.category, RelationshipCategory.INFORMATIONAL)
        self.assertFalse(child.changes_document)
        self.assertEqual(child.affected_by, [])

        for node in (root, child):
            expected_metadata = RelationshipDocumentMetadata.model_validate({
                key: value
                for key, value in by_id[node.document_id].items()
                if key != "id"
            })
            self.assertEqual(node.metadata, expected_metadata)

        driver.execute_query.assert_awaited_once()

    async def test_expands_two_levels_and_stops_at_depth_limit(self):
        fixtures = Path(__file__).resolve().parents[3] / "fixtures"
        metadata = json.loads(
            (fixtures / "member_b_metadata.json").read_text(encoding="utf-8")
        )
        relationships = json.loads(
            (fixtures / "member_b_relationships.json").read_text(encoding="utf-8")
        )
        by_id = {row["id"]: row for row in metadata}

        def incoming_record(source_id, target_id):
            edge = next(
                row for row in relationships
                if row["doc_id"] == source_id
                and row["other_doc_id"] == target_id
            )
            self.assertEqual(edge["relationship"], "Căn cứ")
            return {
                "target": by_id[target_id],
                "source": by_id[source_id],
                "relationship_type": "CAN_CU",
                "name": edge["relationship"],
                "category": "INFORMATIONAL",
                "changes_document": False,
            }

        driver = AsyncMock()
        driver.execute_query.side_effect = [
            ([incoming_record("179962", "179420")], None, None),
            ([incoming_record("180152", "179962")], None, None),
        ]
        store = Neo4jRelationshipStore(driver)

        result = await store.get_incoming_trees(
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

        calls = driver.execute_query.await_args_list
        self.assertEqual(len(calls), 2)
        self.assertEqual(
            calls[0].kwargs["parameters_"]["document_ids"], ["179420"]
        )
        self.assertEqual(
            calls[1].kwargs["parameters_"]["document_ids"], ["179962"]
        )

    async def test_preserves_independent_roots_and_branches(self):
        fixtures = Path(__file__).resolve().parents[3] / "fixtures"
        metadata = json.loads(
            (fixtures / "member_b_metadata.json").read_text(encoding="utf-8")
        )
        relationships = json.loads(
            (fixtures / "member_b_relationships.json").read_text(encoding="utf-8")
        )
        by_id = {row["id"]: row for row in metadata}

        # These properties follow the mapping in import_graph.py.
        edge_properties = {
            "Căn cứ": ("CAN_CU", "INFORMATIONAL", False),
            "Sửa đổi, bổ sung": ("SUA_DOI_BO_SUNG", "LEGAL_EFFECT", True),
        }
        records = []
        for edge in relationships:
            rel_type, category, changes = edge_properties[edge["relationship"]]
            records.append({
                "target": by_id[edge["other_doc_id"]],
                "source": by_id[edge["doc_id"]],
                "relationship_type": rel_type,
                "name": edge["relationship"],
                "category": category,
                "changes_document": changes,
            })

        driver = AsyncMock()
        driver.execute_query.return_value = (records, None, None)
        store = Neo4jRelationshipStore(driver)

        result = await store.get_incoming_trees(
            ["179962", "179420"],
            relationship_types=[
                RelationshipType.CAN_CU,
                RelationshipType.SUA_DOI_BO_SUNG,
            ],
            max_depth=1,
        )

        self.assertEqual(
            [root.document_id for root in result.documents],
            ["179962", "179420"],
        )
        first_root, second_root = result.documents
        self.assertEqual(
            [child.document_id for child in first_root.affected_by],
            ["180152"],
        )

        branches = {
            child.document_id: child
            for child in second_root.affected_by
        }
        self.assertEqual(set(branches), {"179962", "187584"})

        # The nested occurrence stops at depth 1; the separate root expands.
        self.assertEqual(branches["179962"].affected_by, [])
        self.assertIsNot(branches["179962"], first_root)

        modifying_node = branches["187584"]
        self.assertEqual(
            modifying_node.relationship,
            RelationshipType.SUA_DOI_BO_SUNG,
        )
        self.assertEqual(
            modifying_node.category, RelationshipCategory.LEGAL_EFFECT
        )
        self.assertTrue(modifying_node.changes_document)

        driver.execute_query.assert_awaited_once()

    async def test_keeps_root_when_no_relationship_matches(self):
        fixtures = Path(__file__).resolve().parents[3] / "fixtures"
        metadata = json.loads(
            (fixtures / "member_b_metadata.json").read_text(encoding="utf-8")
        )
        root_metadata = next(
            row for row in metadata if row["id"] == "179420"
        )

        # The selected fixture contains no BAN_DICH edge.
        record = {
            "target": root_metadata,
            "source": None,
            "relationship_type": None,
            "name": None,
            "category": None,
            "changes_document": None,
        }
        driver = AsyncMock()
        driver.execute_query.return_value = ([record], None, None)
        store = Neo4jRelationshipStore(driver)

        result = await store.get_incoming_trees(
            ["179420"],
            relationship_types=[RelationshipType.BAN_DICH],
            max_depth=3,
        )

        self.assertEqual(len(result.documents), 1)
        root = result.documents[0]
        self.assertEqual(root.document_id, "179420")
        self.assertEqual(root.affected_by, [])
        self.assertEqual(
            root.metadata.so_ky_hieu, root_metadata["so_ky_hieu"]
        )

        # No matching children means traversal stops after the first query.
        driver.execute_query.assert_awaited_once()
        query_parameters = driver.execute_query.await_args.kwargs
        self.assertEqual(
            query_parameters["parameters_"],
            {
                "document_ids": ["179420"],
                "relationship_types": ["BAN_DICH"],
            },
        )
        self.assertEqual(query_parameters["database_"], "neo4j")
        self.assertEqual(query_parameters["routing_"], "r")

    async def test_keeps_repeated_node_and_stops_expanding_cycle(self):
        fixtures = Path(__file__).resolve().parents[3] / "fixtures"
        fixture = json.loads(
            (fixtures / "member_b_cycle.json").read_text(encoding="utf-8")
        )
        by_id = {row["id"]: row for row in fixture["metadata"]}
        edges = fixture["relationships"]

        root_id = edges[0]["other_doc_id"]
        child_id = edges[0]["doc_id"]
        relationship_types = {
            "Bãi bỏ": RelationshipType.BAI_BO,
            "Thay thế": RelationshipType.THAY_THE,
        }

        def incoming_record(target_id):
            edge = next(
                row for row in edges if row["other_doc_id"] == target_id
            )
            return {
                "target": by_id[target_id],
                "source": by_id[edge["doc_id"]],
                "relationship_type": relationship_types[
                    edge["relationship"]
                ].value,
                "name": edge["relationship"],
                "category": "LEGAL_EFFECT",
                "changes_document": True,
            }

        driver = AsyncMock()
        driver.execute_query.side_effect = [
            ([incoming_record(root_id)], None, None),
            ([incoming_record(child_id)], None, None),
        ]
        store = Neo4jRelationshipStore(driver)

        result = await store.get_incoming_trees(
            [root_id],
            relationship_types=list(relationship_types.values()),
            max_depth=10,
        )

        self.assertEqual(len(result.documents), 1)
        root = result.documents[0]
        self.assertEqual(root.document_id, root_id)
        self.assertEqual(len(root.affected_by), 1)

        child = root.affected_by[0]
        self.assertEqual(child.document_id, child_id)
        self.assertEqual(len(child.affected_by), 1)

        repeated_root = child.affected_by[0]
        self.assertEqual(repeated_root.document_id, root_id)
        self.assertEqual(repeated_root.metadata, root.metadata)
        self.assertEqual(repeated_root.affected_by, [])
        self.assertIsNot(repeated_root, root)

        self.assertEqual(driver.execute_query.await_count, 2)

    async def test_preserves_different_types_between_same_documents(self):
        fixtures = Path(__file__).resolve().parents[3] / "fixtures"
        fixture = json.loads(
            (fixtures / "member_b_parallel_edges.json").read_text(
                encoding="utf-8"
            )
        )
        by_id = {row["id"]: row for row in fixture["metadata"]}
        type_by_name = {
            "Thay th\u1ebf": RelationshipType.THAY_THE,
            "B\u00e3i b\u1ecf": RelationshipType.BAI_BO,
        }

        records = [
            {
                "target": by_id[edge["other_doc_id"]],
                "source": by_id[edge["doc_id"]],
                "relationship_type": type_by_name[
                    edge["relationship"]
                ].value,
                "name": edge["relationship"],
                "category": "LEGAL_EFFECT",
                "changes_document": True,
            }
            for edge in fixture["relationships"]
        ]

        driver = AsyncMock()
        driver.execute_query.return_value = (records, None, None)
        store = Neo4jRelationshipStore(driver)

        result = await store.get_incoming_trees(
            ["180406"],
            relationship_types=[
                RelationshipType.THAY_THE,
                RelationshipType.BAI_BO,
            ],
            max_depth=1,
        )

        self.assertEqual(len(result.documents), 1)
        root = result.documents[0]
        self.assertEqual(root.document_id, "180406")
        self.assertEqual(len(root.affected_by), 2)

        self.assertEqual(
            {node.document_id for node in root.affected_by},
            {"184703"},
        )
        self.assertEqual(
            {node.relationship for node in root.affected_by},
            {RelationshipType.THAY_THE, RelationshipType.BAI_BO},
        )
        self.assertEqual(
            {node.name for node in root.affected_by},
            {edge["relationship"] for edge in fixture["relationships"]},
        )

        for node in root.affected_by:
            self.assertEqual(node.category, RelationshipCategory.LEGAL_EFFECT)
            self.assertTrue(node.changes_document)
            self.assertEqual(node.affected_by, [])

        driver.execute_query.assert_awaited_once()

    async def test_accepts_all_enum_types_and_preserves_available_examples(self):
        fixtures = Path(__file__).resolve().parents[3] / "fixtures"
        fixture = json.loads(
            (fixtures / "member_b_relationship_types.json").read_text(
                encoding="utf-8"
            )
        )
        by_id = {row["id"]: row for row in fixture["metadata"]}
        all_types = list(RelationshipType)
        observed_types = set()

        self.assertEqual(len(all_types), 15)

        for edge in fixture["relationships"]:
            rel_type = RelationshipType(
                RELATIONSHIP_TYPES[edge["relationship"]]
            )
            observed_types.add(rel_type)

            with self.subTest(relationship_type=rel_type.value):
                modifying = rel_type.value in LEGAL_EFFECT_TYPES
                category = (
                    RelationshipCategory.LEGAL_EFFECT
                    if modifying
                    else RelationshipCategory.INFORMATIONAL
                )
                record = {
                    "target": by_id[edge["other_doc_id"]],
                    "source": by_id[edge["doc_id"]],
                    "relationship_type": rel_type.value,
                    "name": edge["relationship"],
                    "category": category.value,
                    "changes_document": modifying,
                }
                driver = AsyncMock()
                driver.execute_query.return_value = ([record], None, None)
                store = Neo4jRelationshipStore(driver)

                result = await store.get_incoming_trees(
                    [edge["other_doc_id"]],
                    relationship_types=all_types,
                    max_depth=1,
                )

                self.assertEqual(len(result.documents), 1)
                root = result.documents[0]
                self.assertEqual(root.document_id, edge["other_doc_id"])
                self.assertEqual(len(root.affected_by), 1)

                child = root.affected_by[0]
                self.assertEqual(child.document_id, edge["doc_id"])
                self.assertEqual(child.relationship, rel_type)
                self.assertEqual(child.name, edge["relationship"])
                self.assertEqual(child.category, category)
                self.assertEqual(child.changes_document, modifying)

                for node in (root, child):
                    expected_metadata = (
                        RelationshipDocumentMetadata.model_validate({
                            key: value
                            for key, value in by_id[node.document_id].items()
                            if key != "id"
                        })
                    )
                    self.assertEqual(node.metadata, expected_metadata)

                driver.execute_query.assert_awaited_once()
                parameters = driver.execute_query.await_args.kwargs[
                    "parameters_"
                ]
                self.assertEqual(
                    parameters["relationship_types"],
                    [item.value for item in all_types],
                )

        self.assertEqual(len(observed_types), 13)
        self.assertEqual(
            set(all_types) - observed_types,
            {
                RelationshipType(value)
                for value in fixture["unrepresented_types"]
            },
        )

    async def test_expands_shared_document_independently_in_each_branch(self):
        fixtures = Path(__file__).resolve().parents[3] / "fixtures"
        fixture = json.loads(
            (fixtures / "member_b_shared_branch.json").read_text(
                encoding="utf-8"
            )
        )
        by_id = {row["id"]: row for row in fixture["metadata"]}

        def record_for(edge):
            rel_type = RELATIONSHIP_TYPES[edge["relationship"]]
            modifying = rel_type in LEGAL_EFFECT_TYPES
            return {
                "target": by_id[edge["other_doc_id"]],
                "source": by_id[edge["doc_id"]],
                "relationship_type": rel_type,
                "name": edge["relationship"],
                "category": "LEGAL_EFFECT" if modifying else "INFORMATIONAL",
                "changes_document": modifying,
            }

        root_records = [
            record_for(edge)
            for edge in fixture["relationships"]
            if edge["other_doc_id"] == "178717"
        ]
        shared_records = [
            record_for(edge)
            for edge in fixture["relationships"]
            if edge["other_doc_id"] == "186273"
        ]

        driver = AsyncMock()
        driver.execute_query.side_effect = [
            (root_records, None, None),
            (shared_records, None, None),
        ]
        store = Neo4jRelationshipStore(driver)

        result = await store.get_incoming_trees(
            ["178717"],
            relationship_types=[
                RelationshipType.CAN_CU,
                RelationshipType.QUY_DINH_CHI_TIET_HUONG_DAN_THI_HANH,
            ],
            max_depth=2,
        )

        self.assertEqual(len(result.documents), 1)
        root = result.documents[0]
        self.assertEqual(root.document_id, "178717")
        self.assertEqual(len(root.affected_by), 2)

        self.assertEqual(
            {node.relationship for node in root.affected_by},
            {
                RelationshipType.CAN_CU,
                RelationshipType.QUY_DINH_CHI_TIET_HUONG_DAN_THI_HANH,
            },
        )

        for branch in root.affected_by:
            self.assertEqual(branch.document_id, "186273")
            self.assertEqual(len(branch.affected_by), 1)
            predecessor = branch.affected_by[0]
            self.assertEqual(
                predecessor.document_id,
                "ed71f530-9402-11f1-ab58-37c15825988e",
            )
            self.assertEqual(predecessor.affected_by, [])

        first, second = root.affected_by
        self.assertIsNot(first, second)
        self.assertIsNot(first.affected_by[0], second.affected_by[0])

        calls = driver.execute_query.await_args_list
        self.assertEqual(len(calls), 2)
        self.assertEqual(
            calls[1].kwargs["parameters_"]["document_ids"],
            ["186273"],
        )
