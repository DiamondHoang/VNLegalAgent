"""Contract smoke tests for all documented pipeline outputs."""

from datetime import date
import json
from pathlib import Path
import unittest

from pydantic import ValidationError

from vnlegalagent.contracts import (
    ChangeNode,
    DocumentChangeResult,
    DocumentEvidence,
    GroundedLegalAnswer,
    LegalRelationships,
    RetrievalContext,
    RetrievalPlan,
    SemanticCandidates,
    ValidityDecision,
)


class OutputModelTests(unittest.TestCase):
    FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"

    @classmethod
    def setUpClass(cls) -> None:
        cls.real_evidence_payload = json.loads(
            (cls.FIXTURES_DIR / "real_document_evidence.json").read_text(
                encoding="utf-8"
            )
        )
        cls.real_relationship_payload = json.loads(
            (cls.FIXTURES_DIR / "real_legal_relationships.json").read_text(
                encoding="utf-8"
            )
        )

    def test_document_evidence_accepts_real_dataset_sample(self) -> None:
        evidence = DocumentEvidence.model_validate(self.real_evidence_payload)

        document = evidence.documents[0]
        chunk = evidence.document_chunks[0]
        self.assertEqual(document.so_ky_hieu, "104/2026/QĐ-UBND")
        self.assertEqual(document.ngay_co_hieu_luc, date(2026, 6, 8))
        self.assertEqual(chunk.doc_id, document.id)
        self.assertEqual(chunk.chunk_type, "khoản")
        self.assertEqual(
            chunk.hierarchy_path["chương"]["điều"]["khoản"]["nhãn"],
            "Khoản 1",
        )

    def test_semantic_candidates_accept_real_chunk_identifiers(self) -> None:
        chunk = self.real_evidence_payload["document_chunks"][0]

        candidates = SemanticCandidates.model_validate(
            {
                "matches": [
                    {
                        "rank": 1,
                        "qdrant_id": chunk["qdrant_id"],
                        "chunk_id": chunk["chunk_id"],
                        "doc_id": chunk["doc_id"],
                        "score": 1.0,
                    }
                ]
            }
        )

        match = candidates.matches[0]
        self.assertEqual(match.chunk_id, chunk["chunk_id"])
        self.assertEqual(match.doc_id, chunk["doc_id"])

    def test_all_top_level_contracts_accept_empty_collections(self) -> None:
        models = (
            RetrievalPlan(
                query="Quy định 104/2026/QĐ-UBND điều chỉnh nội dung gì?",
                selected_agent="LEGAL_DOCUMENT_RETRIEVAL",
            ),
            DocumentEvidence(documents=[], document_chunks=[]),
            SemanticCandidates(matches=[]),
            LegalRelationships(documents=[]),
            RetrievalContext(documents=[], document_chunks=[], relationship_trees=[]),
            DocumentChangeResult(document_change_trees=[]),
            ValidityDecision(
                as_of_date=date(2026, 6, 8),
                document_results=[],
                hierarchy_results=[],
                conflicts=[],
                missing_effective_dates=[],
            ),
            GroundedLegalAnswer(
                answer=None,
                as_of_date=None,
                supported_claims=[],
                citations=[],
                rejected_claims=[],
            ),
        )

        self.assertEqual(len(models), 8)

    def test_retrieval_plan_rejects_non_entry_agent(self) -> None:
        with self.assertRaises(ValidationError):
            RetrievalPlan(
                query="Quy định này còn hiệu lực không?",
                selected_agent="LEGAL_RELATIONSHIP",
            )

    def test_relationship_tree_is_recursive(self) -> None:
        result = LegalRelationships.model_validate(self.real_relationship_payload)

        root = result.documents[0]
        self.assertEqual(root.document_id, "171984")
        self.assertEqual(root.affected_by[0].document_id, "179576")
        self.assertTrue(root.affected_by[0].changes_document)
        self.assertEqual(root.affected_by[0].category, "LEGAL_EFFECT")
        self.assertEqual(root.affected_by[0].affected_by[0].document_id, "183754")

    def test_relationship_nodes_preserve_graph_metadata(self) -> None:
        result = LegalRelationships.model_validate({
            "documents": [{
                "document_id": "doc-a",
                "metadata": {"title": "Văn bản A", "so_ky_hieu": "10/2020/NĐ-CP"},
                "affected_by": [{
                    "document_id": "doc-b",
                    "metadata": {"title": "Văn bản B", "so_ky_hieu": "20/2022/NĐ-CP"},
                    "relationship": "SUA_DOI_BO_SUNG",
                    "name": "Sửa đổi, bổ sung",
                    "category": "LEGAL_EFFECT",
                    "changes_document": True,
                    "affected_by": [],
                }],
            }],
        })
        self.assertEqual(result.documents[0].metadata.so_ky_hieu, "10/2020/NĐ-CP")
        self.assertEqual(result.documents[0].affected_by[0].metadata.title, "Văn bản B")

    def test_informational_relationship_is_preserved_without_changes(self) -> None:
        node = ChangeNode.model_validate(
            {
                "document_id": "translation-document",
                "relationship": "BAN_DICH",
                "name": "Bản dịch",
                "category": "INFORMATIONAL",
                "changes_document": False,
                "changes": [],
                "affected_by": [],
            }
        )

        self.assertEqual(node.relationship, "BAN_DICH")
        self.assertEqual(node.changes, [])

    def test_undocumented_fields_are_rejected(self) -> None:
        chunk = self.real_evidence_payload["document_chunks"][0]
        with self.assertRaises(ValidationError):
            SemanticCandidates.model_validate(
                {
                    "matches": [
                        {
                            "rank": 1,
                            "qdrant_id": chunk["qdrant_id"],
                            "chunk_id": chunk["chunk_id"],
                            "doc_id": chunk["doc_id"],
                            "score": 1.0,
                        }
                    ],
                    "unexpected": True,
                }
            )

    def test_dates_are_serialized_as_iso_strings(self) -> None:
        result = ValidityDecision(
            as_of_date=date(2026, 6, 8),
            document_results=[],
            hierarchy_results=[],
            conflicts=[],
            missing_effective_dates=[],
        )

        self.assertEqual(result.model_dump(mode="json")["as_of_date"], "2026-06-08")

    def test_validity_diagnostics_have_auditable_sources(self) -> None:
        document = self.real_evidence_payload["documents"][0]
        chunk = self.real_evidence_payload["document_chunks"][0]
        result = ValidityDecision.model_validate(
            {
                "as_of_date": document["ngay_co_hieu_luc"],
                "document_results": [],
                "hierarchy_results": [],
                "conflicts": [
                    {
                        "doc_id": document["id"],
                        "hierarchy_path": chunk["hierarchy_path"],
                        "source_chunk_ids": [chunk["chunk_id"]],
                        "reason": "Hai thay đổi có cùng ngày hiệu lực",
                    }
                ],
                "missing_effective_dates": [
                    {
                        "doc_id": document["id"],
                        "source_chunk_ids": [chunk["chunk_id"]],
                        "missing_fields": ["effective_from"],
                        "reason": "Không xác định được ngày bắt đầu hiệu lực",
                    }
                ],
            }
        )

        self.assertEqual(result.conflicts[0].doc_id, document["id"])
        self.assertEqual(result.conflicts[0].source_chunk_ids, [chunk["chunk_id"]])
        self.assertEqual(
            result.missing_effective_dates[0].missing_fields,
            ["effective_from"],
        )

    def test_rejected_claim_preserves_rejection_reason(self) -> None:
        document = self.real_evidence_payload["documents"][0]
        chunk = self.real_evidence_payload["document_chunks"][0]
        result = GroundedLegalAnswer.model_validate(
            {
                "answer": None,
                "as_of_date": None,
                "supported_claims": [],
                "citations": [],
                "rejected_claims": [
                    {
                        "claim_id": "claim-1",
                        "claim": "Quy định 104/2026/QĐ-UBND áp dụng trên toàn quốc.",
                        "reason": "Metadata xác định phạm vi áp dụng là địa phương",
                        "doc_ids": [document["id"]],
                        "source_chunk_ids": [chunk["chunk_id"]],
                    }
                ],
            }
        )

        self.assertEqual(
            result.rejected_claims[0].reason,
            "Metadata xác định phạm vi áp dụng là địa phương",
        )


if __name__ == "__main__":
    unittest.main()
