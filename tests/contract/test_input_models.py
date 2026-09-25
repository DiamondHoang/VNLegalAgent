"""Contract tests for agent requests and shared enums."""

from datetime import date
import json
from pathlib import Path
import unittest

from pydantic import ValidationError

from vnlegalagent.contracts import (
    AgentName,
    ChangeExtractionRequest,
    DocumentChangeResult,
    DocumentEvidence,
    DocumentRetrievalAction,
    DocumentRetrievalRequest,
    EvidenceFusionRequest,
    GroundedAnswerRequest,
    QueryPlanningRequest,
    RelationshipRetrievalRequest,
    RelationshipType,
    RetrievalCapability,
    RetrievalContext,
    SemanticRetrievalRequest,
    TemporalValidityRequest,
    ValidityDecision,
)


class InputModelTests(unittest.TestCase):
    FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"

    @classmethod
    def setUpClass(cls) -> None:
        evidence_payload = json.loads(
            (cls.FIXTURES_DIR / "real_document_evidence.json").read_text(
                encoding="utf-8"
            )
        )
        cls.evidence = DocumentEvidence.model_validate(evidence_payload)
        cls.context = RetrievalContext(
            documents=cls.evidence.documents,
            document_chunks=[
                {**chunk.model_dump(), "semantic_score": None}
                for chunk in cls.evidence.document_chunks
            ],
            relationship_trees=[],
        )
        cls.changes = DocumentChangeResult(document_change_trees=[])
        cls.validity = ValidityDecision(
            as_of_date=date(2026, 6, 8),
            document_results=[],
            hierarchy_results=[],
            conflicts=[],
            missing_effective_dates=[],
        )

    def test_query_planning_request_uses_capability_catalog(self) -> None:
        request = QueryPlanningRequest(
            query="Quy định 104/2026/QĐ-UBND điều chỉnh nội dung gì?",
            capability_catalog=[
                RetrievalCapability(
                    agent=AgentName.LEGAL_DOCUMENT_RETRIEVAL,
                    description="Tìm văn bản theo số ký hiệu",
                    actions=[DocumentRetrievalAction.FIND_DOCUMENTS],
                    required_inputs=["action"],
                    optional_inputs=["so_ky_hieu"],
                    output_contract="DocumentEvidence",
                    execution_conditions=["Câu hỏi chứa số ký hiệu"],
                    estimated_cost="low",
                )
            ],
        )

        self.assertEqual(
            request.capability_catalog[0].agent,
            AgentName.LEGAL_DOCUMENT_RETRIEVAL,
        )

    def test_retrieval_requests_accept_real_document_identifiers(self) -> None:
        document = self.evidence.documents[0]
        chunk = self.evidence.document_chunks[0]
        document_request = DocumentRetrievalRequest(
            action=DocumentRetrievalAction.GET_CHUNKS_BY_IDS,
            document_ids=[document.id],
            chunk_ids=[chunk.chunk_id],
        )
        semantic_request = SemanticRetrievalRequest(
            query="Thực hiện nếp sống văn minh trong việc cưới",
            doc_ids=[document.id],
            top_k=5,
            min_score=0.5,
        )

        self.assertEqual(document_request.chunk_ids, [chunk.chunk_id])
        self.assertEqual(semantic_request.doc_ids, [document.id])

    def test_relationship_request_defaults_to_all_known_types(self) -> None:
        request = RelationshipRetrievalRequest(document_ids=["171984"])

        self.assertEqual(set(request.relationship_types), set(RelationshipType))
        self.assertEqual(len(request.relationship_types), 15)

    def test_keyword_search_requires_affected_document_and_keyword(self) -> None:
        request = DocumentRetrievalRequest(
            action=DocumentRetrievalAction.SEARCH_CHUNKS_BY_DOCUMENT_KEYWORD,
            document_ids=["doc-b", "doc-c"],
            affected_document_id="doc-a",
            keyword="10/2020/NĐ-CP",
        )
        self.assertEqual(request.document_ids, ["doc-b", "doc-c"])
        with self.assertRaises(ValidationError):
            DocumentRetrievalRequest(
                action=DocumentRetrievalAction.SEARCH_CHUNKS_BY_DOCUMENT_KEYWORD,
                document_ids=["doc-b"],
            )

    def test_reasoning_requests_connect_output_contracts(self) -> None:
        fusion = EvidenceFusionRequest(document_evidence=[self.evidence])
        extraction = ChangeExtractionRequest(retrieval_context=self.context)
        temporal = TemporalValidityRequest(
            as_of_date=date(2026, 6, 8),
            retrieval_context=self.context,
            document_changes=self.changes,
        )
        answer = GroundedAnswerRequest(
            query="Quy định 104/2026/QĐ-UBND điều chỉnh nội dung gì?",
            as_of_date=date(2026, 6, 8),
            retrieval_context=self.context,
            document_changes=self.changes,
            validity_decision=self.validity,
        )

        self.assertEqual(fusion.document_evidence[0], self.evidence)
        self.assertEqual(extraction.retrieval_context, self.context)
        self.assertEqual(temporal.document_changes, self.changes)
        self.assertEqual(answer.validity_decision, self.validity)

    def test_unknown_enum_value_is_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            RelationshipRetrievalRequest(
                document_ids=["171984"],
                relationship_types=["KHONG_TON_TAI"],
            )


if __name__ == "__main__":
    unittest.main()
