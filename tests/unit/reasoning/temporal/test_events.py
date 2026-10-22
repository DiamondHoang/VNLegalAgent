import json
from datetime import date
from pathlib import Path
import unittest

from vnlegalagent.contracts import (
    DocumentChangeResult,
    DocumentMetadata,
    RetrievalContext,
    TemporalValidityRequest,
    ValidityStatus,
)
from vnlegalagent.reasoning.temporal.rules import evaluate_validity_rules


class TemporalEventTests(unittest.TestCase):
    def test_applies_replacement_only_after_its_start(self):
        fixtures = Path(__file__).resolve().parents[3] / "fixtures"
        fixture = json.loads(
            (fixtures / "member_b_temporal_replacement.json").read_text(
                encoding="utf-8"
            )
        )
        edge = next(
            row for row in fixture["relationships"]
            if row["relationship"] == "Thay thế"
        )
        source_id = edge["doc_id"]
        target_id = edge["other_doc_id"]
        source_ids = [
            row["chunk_id"] for row in fixture["source_chunks"]
        ]
        documents = [
            DocumentMetadata.model_validate({
                **row,
                # Derived from the real edges in this fixture.
                "has_relationship": any(
                    row["id"] in (item["doc_id"], item["other_doc_id"])
                    for item in fixture["relationships"]
                ),
            })
            for row in fixture["metadata"]
        ]

        # Derived expected extraction from the replacement and date clauses.
        # None means the replacement targets the whole document.
        changes = DocumentChangeResult.model_validate({
            "document_change_trees": [{
                "document_id": target_id,
                "affected_by": [{
                    "document_id": source_id,
                    "relationship": "THAY_THE",
                    "name": edge["relationship"],
                    "category": "LEGAL_EFFECT",
                    "changes_document": True,
                    "changes": [{
                        "action": "THAY_THE",
                        "target_hierarchy_path": None,
                        "old_text": None,
                        "new_text": None,
                        "effective_from": "2026-01-01",
                        "effective_to": None,
                        "source_chunk_ids": source_ids,
                        "confidence": 1.0,
                    }],
                    "affected_by": [],
                }],
            }]
        })

        cases = [
            (date(2025, 12, 31), False, False,
             ValidityStatus.CON_HIEU_LUC),
            (date(2026, 1, 2), False, False,
             ValidityStatus.HET_HIEU_LUC_TOAN_BO),
            (date(2026, 1, 2), True, False,
             ValidityStatus.KHONG_XAC_DINH),
            (date(2026, 1, 2), False, True,
             ValidityStatus.KHONG_XAC_DINH),
        ]


        for as_of_date, missing_date, conflict, expected_status in cases:
            with self.subTest(
                as_of_date=as_of_date,
                missing_date=missing_date,
                conflict=conflict,
            ):
                case_documents = [
                    document.model_copy(deep=True)
                    for document in documents
                ]
                if as_of_date == date(2026, 1, 2):
                    # Derived incomplete metadata: the event must establish
                    # the result without relying on the recorded end date.
                    for document in case_documents:
                        if document.id == target_id:
                            document.ngay_het_hieu_luc = None

                case_changes = changes.model_copy(deep=True)
                if missing_date:
                    # Derived incomplete extraction: omit the known date.
                    event = (
                        case_changes.document_change_trees[0]
                        .affected_by[0].changes[0]
                    )
                    event.effective_from = None

                if conflict:
                    #Deliberately corrupted extraction, not a source fact:
                    #replacement and suspension for the same scope/date

                    node = (
                        case_changes.document_change_trees[0]
                        .affected_by[0]
                    )

                    contradictory = node.changes[0].model_copy(deep=True)
                    contradictory.action = type(contradictory.action)(
                        "TAM_NGUNG_HIEU_LUC"
                    )
                    node.changes.append(contradictory)

                request = TemporalValidityRequest(
                    as_of_date=as_of_date,
                    retrieval_context=RetrievalContext(
                        documents=case_documents,
                        document_chunks=[],
                        relationship_trees=[],
                    ),
                    document_changes=case_changes,
                )
                original = request.model_dump()
                result = evaluate_validity_rules(request)
                statuses = {
                    item.doc_id: item.status
                    for item in result.document_results
                }

                self.assertEqual(statuses[target_id], expected_status)
                self.assertEqual(
                    set(statuses), {document.id for document in documents}
                )
                self.assertEqual(request.model_dump(), original)

                if missing_date:
                    self.assertEqual(
                        len(result.missing_effective_dates), 1
                    )
                    missing = result.missing_effective_dates[0]
                    self.assertEqual(missing.doc_id, target_id)
                    self.assertEqual(
                        missing.missing_fields, ["effective_from"]
                    )
                    self.assertEqual(
                        missing.source_chunk_ids, source_ids
                    )
                    self.assertTrue(missing.reason)
                else:
                    self.assertEqual(result.missing_effective_dates, [])

                if conflict:
                    self.assertEqual(len(result.conflicts), 1)
                    reported = result.conflicts[0]
                    self.assertEqual(reported.doc_id, target_id)
                    self.assertIsNone(reported.hierarchy_path)
                    self.assertEqual(
                        reported.source_chunk_ids, source_ids
                    )
                    self.assertTrue(reported.reason)
                else:
                    self.assertEqual(result.conflicts, [])