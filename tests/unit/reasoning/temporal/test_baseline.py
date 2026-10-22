#test_baseline.py

from datetime import date
from pathlib import Path
import unittest

from vnlegalagent.contracts import (
    DocumentChangeResult,
    DocumentEvidence,
    RetrievalContext,
    TemporalValidityRequest,
    ValidityStatus,
    ChangeNode,
    DocumentChangeTree,
)
from vnlegalagent.reasoning.temporal.rules import evaluate_validity_rules


class TemporalBaselineTests(unittest.TestCase):
    def test_evaluates_every_document_before_its_effective_date(self):
        fixtures = Path(__file__).resolve().parents[3] / "fixtures"
        evidence = DocumentEvidence.model_validate_json(
            (fixtures / "member_b_document_evidence.json").read_text(
                encoding="utf-8"
            )
        )

        as_of_date = date(2025, 6, 30)
        for document in evidence.documents:
            self.assertIsNotNone(document.ngay_co_hieu_luc)
            self.assertLess(as_of_date, document.ngay_co_hieu_luc)

        request = TemporalValidityRequest(
            as_of_date=as_of_date,
            retrieval_context=RetrievalContext(
                documents=evidence.documents,
                document_chunks=[],
                relationship_trees=[],
            ),
            document_changes=DocumentChangeResult(
                document_change_trees=[]
            ),
        )
        original_request = request.model_dump()

        result = evaluate_validity_rules(request)

        # Derived expected output based on real recorded effective dates.
        self.assertEqual(result.as_of_date, as_of_date)
        self.assertEqual(
            len(result.document_results), len(evidence.documents)
        )
        self.assertEqual(
            {
                item.doc_id: item.status
                for item in result.document_results
            },
            {
                document.id: ValidityStatus.CHUA_CO_HIEU_LUC
                for document in evidence.documents
            },
        )
        self.assertEqual(result.hierarchy_results, [])
        self.assertEqual(result.conflicts, [])
        self.assertEqual(result.missing_effective_dates, [])
        self.assertEqual(request.model_dump(), original_request)

    def test_evaluates_baseline_with_informational_change_tree(self):
        fixtures = Path(__file__).resolve().parents[3] / "fixtures"
        evidence = DocumentEvidence.model_validate_json(
            (fixtures / "member_b_document_evidence.json").read_text(
                encoding="utf-8"
            )
        )

        # Derived extraction output for the real informational edge:
        # 179962 --CAN_CU--> 179420. It supplies no change events.
        changes = DocumentChangeResult(document_change_trees=[
            DocumentChangeTree(
                document_id="179420",
                affected_by=[
                    ChangeNode(
                        document_id="179962",
                        relationship="CAN_CU",
                        name="Căn cứ",
                        category="INFORMATIONAL",
                        changes_document=False,
                        changes=[],
                        affected_by=[],
                    )
                ],
            )
        ])

        request = TemporalValidityRequest(
            as_of_date=date(2025, 6, 30),
            retrieval_context=RetrievalContext(
                documents=evidence.documents,
                document_chunks=[],
                relationship_trees=[],
            ),
            document_changes=changes,
        )

        result = evaluate_validity_rules(request)

        self.assertEqual(
            len(result.document_results), len(evidence.documents)
        )
        self.assertEqual(
            {item.doc_id: item.status for item in result.document_results},
            {
                document.id: ValidityStatus.CHUA_CO_HIEU_LUC
                for document in evidence.documents
            },
        )
        self.assertEqual(result.conflicts, [])
        self.assertEqual(result.missing_effective_dates, [])

    def test_returns_unknown_when_effective_date_is_missing(self):
        fixtures = Path(__file__).resolve().parents[3] / "fixtures"
        evidence = DocumentEvidence.model_validate_json(
            (fixtures / "member_b_document_evidence.json").read_text(
                encoding="utf-8"
            )
        )
        original = next(
            document for document in evidence.documents
            if document.id == "179962"
        )

        # Derived incomplete input: omit a date from a copy of a real record.
        incomplete = original.model_copy(deep=True)
        incomplete.ngay_co_hieu_luc = None

        request = TemporalValidityRequest(
            as_of_date=date(2025, 6, 30),
            retrieval_context=RetrievalContext(
                documents=[incomplete],
                document_chunks=[],
                relationship_trees=[],
            ),
            document_changes=DocumentChangeResult(
                document_change_trees=[]
            ),
        )

        result = evaluate_validity_rules(request)

        self.assertEqual(len(result.document_results), 1)
        self.assertEqual(result.document_results[0].doc_id, original.id)
        self.assertEqual(
            result.document_results[0].status,
            ValidityStatus.KHONG_XAC_DINH,
        )
        self.assertIsNone(incomplete.ngay_co_hieu_luc)
        self.assertIsNotNone(original.ngay_co_hieu_luc)