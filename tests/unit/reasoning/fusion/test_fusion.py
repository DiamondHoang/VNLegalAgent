#test_fusion

import json
from pathlib import Path
import unittest

from vnlegalagent.contracts import (
    DocumentEvidence, 
    EvidenceFusionRequest,
    SemanticCandidates,
    LegalRelationships,
    RelationshipDocumentMetadata,
    RelationshipTree,
    RelationshipNode,
)
from vnlegalagent.reasoning.fusion.service import (
    fuse_evidence,
    merge_relationship_metadata,
)


class EvidenceFusionTests(unittest.TestCase):
    def test_deduplicates_overlapping_batches_without_semantic_scores(self):
        fixtures = Path(__file__).resolve().parents[3] / "fixtures"
        evidence = DocumentEvidence.model_validate_json(
            (fixtures / "member_b_document_evidence.json").read_text(
                encoding="utf-8"
            )
        )

        # Two retrieval batches overlap on real documents and chunks.
        first_batch = DocumentEvidence(
            documents=evidence.documents[:3],
            document_chunks=evidence.document_chunks[:3],
        )
        second_batch = DocumentEvidence(
            documents=evidence.documents[1:],
            document_chunks=evidence.document_chunks[1:],
        )
        request = EvidenceFusionRequest(
            document_evidence=[first_batch, second_batch]
        )
        original_request = request.model_dump()

        result = fuse_evidence(request)

        # Keep one copy of each document, in first-seen order.
        self.assertEqual(result.documents, evidence.documents)

        # Preserve all original chunk fields and their order.
        self.assertEqual(
            [
                chunk.model_dump(exclude={"semantic_score"})
                for chunk in result.document_chunks
            ],
            [chunk.model_dump() for chunk in evidence.document_chunks],
        )
        self.assertTrue(
            all(chunk.semantic_score is None for chunk in result.document_chunks)
        )
        self.assertEqual(result.relationship_trees, [])

        # Fusion must not modify its input.
        self.assertEqual(request.model_dump(), original_request)

    def test_keeps_highest_semantic_score_per_chunk(self):
        fixtures = Path(__file__).resolve().parents[3] / "fixtures"
        evidence = DocumentEvidence.model_validate_json(
            (fixtures / "member_b_document_evidence.json").read_text(
                encoding="utf-8"
            )
        )
        chunk = evidence.document_chunks[0]

        def candidates(score):
            # Derived expected scores tied to a real stored chunk.
            return SemanticCandidates.model_validate({
                "matches": [{
                    "rank": 1,
                    "qdrant_id": chunk.qdrant_id,
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "score": score,
                }]
            })

        request = EvidenceFusionRequest(
            document_evidence=[evidence],
            semantic_candidates=[
                candidates(0.70),
                candidates(0.92),
                candidates(0.81),
            ],
        )
        original_request = request.model_dump()

        result = fuse_evidence(request)

        self.assertEqual(result.documents, evidence.documents)
        self.assertEqual(
            [item.chunk_id for item in result.document_chunks],
            [item.chunk_id for item in evidence.document_chunks],
        )

        by_id = {
            item.chunk_id: item for item in result.document_chunks
        }
        self.assertAlmostEqual(
            by_id[chunk.chunk_id].semantic_score, 0.92
        )
        for other in evidence.document_chunks[1:]:
            self.assertIsNone(by_id[other.chunk_id].semantic_score)

        self.assertEqual(request.model_dump(), original_request)

    def test_semantic_candidate_without_official_chunk_adds_no_content(self):
        fixtures = Path(__file__).resolve().parents[3] / "fixtures"
        evidence = DocumentEvidence.model_validate_json(
            (fixtures / "member_b_document_evidence.json").read_text(
                encoding="utf-8"
            )
        )

        # Exclude one real document and chunk from official retrieval.
        candidate_only_chunk = evidence.document_chunks[-1]
        official_evidence = DocumentEvidence(
            documents=[
                document for document in evidence.documents
                if document.id != candidate_only_chunk.doc_id
            ],
            document_chunks=evidence.document_chunks[:-1],
        )

        # Derived test score referencing that real, excluded chunk.
        candidates = SemanticCandidates.model_validate({
            "matches": [{
                "rank": 1,
                "qdrant_id": candidate_only_chunk.qdrant_id,
                "chunk_id": candidate_only_chunk.chunk_id,
                "doc_id": candidate_only_chunk.doc_id,
                "score": 0.99,
            }]
        })

        result = fuse_evidence(EvidenceFusionRequest(
            document_evidence=[official_evidence],
            semantic_candidates=[candidates],
        ))

        self.assertEqual(result.documents, official_evidence.documents)
        self.assertEqual(
            [chunk.chunk_id for chunk in result.document_chunks],
            [chunk.chunk_id for chunk in official_evidence.document_chunks],
        )
        self.assertTrue(
            all(chunk.semantic_score is None for chunk in result.document_chunks)
        )

    def test_merges_relationship_branches_recursively(self):
        fixtures = Path(__file__).resolve().parents[3] / "fixtures"
        metadata = json.loads(
            (fixtures / "member_b_metadata.json").read_text(encoding="utf-8")
        )
        edges = json.loads(
            (fixtures / "member_b_relationships.json").read_text(
                encoding="utf-8"
            )
        )
        by_id = {row["id"]: row for row in metadata}

        def node_metadata(document_id):
            return RelationshipDocumentMetadata.model_validate({
                key: value
                for key, value in by_id[document_id].items()
                if key != "id"
            })

        def incoming_node(source_id, target_id, children=None):
            edge = next(
                row for row in edges
                if row["doc_id"] == source_id
                and row["other_doc_id"] == target_id
            )
            # Properties follow the database importer's mapping.
            modifying = edge["relationship"] == "Sửa đổi, bổ sung"
            return RelationshipNode(
                document_id=source_id,
                metadata=node_metadata(source_id),
                relationship="SUA_DOI_BO_SUNG" if modifying else "CAN_CU",
                name=edge["relationship"],
                category="LEGAL_EFFECT" if modifying else "INFORMATIONAL",
                changes_document=modifying,
                affected_by=[] if children is None else children,
            )

        def root(children):
            return RelationshipTree(
                document_id="179420",
                metadata=node_metadata("179420"),
                affected_by=children,
            )

        first = LegalRelationships(documents=[root([
            incoming_node("179962", "179420"),
            incoming_node("187584", "179420"),
        ])])
        second = LegalRelationships(documents=[root([
            incoming_node("179962", "179420", [
                incoming_node("180152", "179962"),
            ]),
        ])])

        request = EvidenceFusionRequest(
            legal_relationships=[first, second]
        )
        original_request = request.model_dump()

        result = fuse_evidence(request)

        self.assertEqual(len(result.relationship_trees), 1)
        merged = result.relationship_trees[0]
        self.assertEqual(merged.document_id, "179420")
        self.assertEqual(merged.metadata, first.documents[0].metadata)

        self.assertEqual(
            [child.document_id for child in merged.affected_by],
            ["179962", "187584"],
        )
        self.assertEqual(
            [
                child.document_id
                for child in merged.affected_by[0].affected_by
            ],
            ["180152"],
        )
        self.assertEqual(
            merged.affected_by[1], first.documents[0].affected_by[1]
        )
        self.assertEqual(request.model_dump(), original_request)

    def test_rejects_conflicting_relationship_properties(self):
        fixtures = Path(__file__).resolve().parents[3] / "fixtures"
        edges = json.loads(
            (fixtures / "member_b_relationships.json").read_text(
                encoding="utf-8"
            )
        )
        edge = next(
            row for row in edges
            if row["relationship"] == "Sửa đổi, bổ sung"
        )

        original = LegalRelationships(documents=[
            RelationshipTree(
                document_id=edge["other_doc_id"],
                affected_by=[
                    RelationshipNode(
                        document_id=edge["doc_id"],
                        relationship="SUA_DOI_BO_SUNG",
                        name=edge["relationship"],
                        category="LEGAL_EFFECT",
                        changes_document=True,
                        affected_by=[],
                    )
                ],
            )
        ])

        # Derived invalid inputs: deliberately corrupt a copy of a real edge.
        # These altered values are not assertions about the source data.
        corruptions = {
            "name": "Căn cứ",
            "category": "INFORMATIONAL",
            "changes_document": False,
        }

        for field, invalid_value in corruptions.items():
            with self.subTest(field=field):
                conflicting = original.model_copy(deep=True)
                node = conflicting.documents[0].affected_by[0]
                setattr(node, field, invalid_value)

                request = EvidenceFusionRequest(
                    legal_relationships=[original, conflicting]
                )

                with self.assertRaisesRegex(
                    ValueError, "Conflicting relationship"
                ):
                    fuse_evidence(request)

    def test_rejects_conflicting_document_and_chunk_records(self):
        fixtures = Path(__file__).resolve().parents[3] / "fixtures"
        evidence = DocumentEvidence.model_validate_json(
            (fixtures / "member_b_document_evidence.json").read_text(
                encoding="utf-8"
            )
        )

        for record_type in ("document", "chunk"):
            with self.subTest(record_type=record_type):
                conflicting = evidence.model_copy(deep=True)

                # Derived invalid inputs: deliberately place another real
                # record's content under the original ID.
                if record_type == "document":
                    self.assertNotEqual(
                        evidence.documents[0].title,
                        evidence.documents[1].title,
                    )
                    conflicting.documents[0].title = evidence.documents[1].title
                else:
                    self.assertNotEqual(
                        evidence.document_chunks[0].content_text,
                        evidence.document_chunks[1].content_text,
                    )
                    conflicting.document_chunks[0].content_text = (
                        evidence.document_chunks[1].content_text
                    )

                request = EvidenceFusionRequest(
                    document_evidence=[evidence, conflicting]
                )

                with self.assertRaisesRegex(
                    ValueError, f"Conflicting {record_type}"
                ):
                    fuse_evidence(request)

    def test_rejects_conflicting_relationship_metadata(self):
        fixtures = Path(__file__).resolve().parents[3] / "fixtures"
        metadata = json.loads(
            (fixtures / "member_b_metadata.json").read_text(encoding="utf-8")
        )
        by_id = {row["id"]: row for row in metadata}

        def node_metadata(document_id):
            return RelationshipDocumentMetadata.model_validate({
                key: value
                for key, value in by_id[document_id].items()
                if key != "id"
            })

        original = LegalRelationships(documents=[
            RelationshipTree(
                document_id="179420",
                metadata=node_metadata("179420"),
                affected_by=[
                    RelationshipNode(
                        document_id="179962",
                        metadata=node_metadata("179962"),
                        relationship="CAN_CU",
                        name="Căn cứ",
                        category="INFORMATIONAL",
                        changes_document=False,
                        affected_by=[],
                    )
                ],
            )
        ])

        for scope in ("root", "child"):
            with self.subTest(scope=scope):
                conflicting = original.model_copy(deep=True)
                root = conflicting.documents[0]

                # Derived invalid input: assign another real document's title
                # to this node, while preserving its original ID.
                if scope == "root":
                    node = root
                    wrong_title = by_id["179962"]["title"]
                else:
                    node = root.affected_by[0]
                    wrong_title = by_id["179420"]["title"]

                self.assertNotEqual(node.metadata.title, wrong_title)
                node.metadata.title = wrong_title

                with self.assertRaisesRegex(
                    ValueError, "Conflicting relationship metadata"
                ):
                    fuse_evidence(EvidenceFusionRequest(
                        legal_relationships=[original, conflicting]
                    ))

    def test_fills_missing_relationship_metadata_in_either_order(self):
        fixtures = Path(__file__).resolve().parents[3] / "fixtures"
        metadata = json.loads(
            (fixtures / "member_b_metadata.json").read_text(encoding="utf-8")
        )
        source = next(row for row in metadata if row["id"] == "179420")
        complete = RelationshipDocumentMetadata.model_validate({
            key: value for key, value in source.items() if key != "id"
        })

        # Simulate a retrieval result that omitted a real metadata field.
        partial = complete.model_copy(deep=True)
        partial.title = None

        cases = [
            ("missing_first", None, complete),
            ("missing_second", complete, None),
            ("partial_first", partial, complete),
            ("partial_second", complete, partial),
        ]

        for name, existing, incoming in cases:
            with self.subTest(case=name):
                existing_before = (
                    existing.model_dump() if existing is not None else None
                )
                incoming_before = (
                    incoming.model_dump() if incoming is not None else None
                )

                result = merge_relationship_metadata(
                    existing, incoming, "179420"
                )

                self.assertEqual(result, complete)
                self.assertEqual(
                    existing.model_dump() if existing is not None else None,
                    existing_before,
                )
                self.assertEqual(
                    incoming.model_dump() if incoming is not None else None,
                    incoming_before,
                )

        self.assertIsNone(
            merge_relationship_metadata(None, None, "179420")
        )

    def test_preserves_parallel_edge_types_and_deduplicates_exact_edges(self):
        fixtures = Path(__file__).resolve().parents[3] / "fixtures"
        fixture = json.loads(
            (fixtures / "member_b_parallel_edges.json").read_text(
                encoding="utf-8"
            )
        )
        by_id = {row["id"]: row for row in fixture["metadata"]}
        type_by_name = {
            "Thay th\u1ebf": "THAY_THE",
            "B\u00e3i b\u1ecf": "BAI_BO",
        }

        def node_metadata(document_id):
            return RelationshipDocumentMetadata.model_validate({
                key: value
                for key, value in by_id[document_id].items()
                if key != "id"
            })

        batches = []
        for edge in fixture["relationships"]:
            batches.append(LegalRelationships(documents=[
                RelationshipTree(
                    document_id=edge["other_doc_id"],
                    metadata=node_metadata(edge["other_doc_id"]),
                    affected_by=[
                        RelationshipNode(
                            document_id=edge["doc_id"],
                            metadata=node_metadata(edge["doc_id"]),
                            relationship=type_by_name[edge["relationship"]],
                            name=edge["relationship"],
                            category="LEGAL_EFFECT",
                            changes_document=True,
                            affected_by=[],
                        )
                    ],
                )
            ]))

        # Repeat the first batch to check exact-edge deduplication too.
        request = EvidenceFusionRequest(
            legal_relationships=[*batches, batches[0]]
        )
        original_request = request.model_dump()

        result = fuse_evidence(request)

        self.assertEqual(len(result.relationship_trees), 1)
        root = result.relationship_trees[0]
        self.assertEqual(root.document_id, "180406")
        self.assertEqual(root.metadata, batches[0].documents[0].metadata)
        self.assertEqual(len(root.affected_by), 2)

        expected_nodes = [
            batch.documents[0].affected_by[0] for batch in batches
        ]
        self.assertEqual(root.affected_by, expected_nodes)
        self.assertEqual(request.model_dump(), original_request)