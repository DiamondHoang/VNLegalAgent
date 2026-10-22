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


class TemporalScopeTests(unittest.TestCase):
    def setUp(self):
        fixtures = Path(__file__).resolve().parents[3] / "fixtures"
        self.fixture = json.loads(
            (fixtures / "member_b_temporal_scopes.json").read_text(
                encoding="utf-8"
            )
        )
        self.chunks = {
            row["chunk_id"]: row
            for row in self.fixture["source_chunks"]
        }

    def make_request(self, source_id, change, as_of_date):
        edge = next(
            row for row in self.fixture["relationships"]
            if row["doc_id"] == source_id
        )
        documents = [
            DocumentMetadata.model_validate({
                **row,
                # Derived from the selected real relationship endpoints.
                "has_relationship": True,
            })
            for row in self.fixture["metadata"]
        ]
        changes = DocumentChangeResult.model_validate({
            "document_change_trees": [{
                "document_id": edge["other_doc_id"],
                "affected_by": [{
                    "document_id": source_id,
                    "relationship": change["action"],
                    "name": edge["relationship"],
                    "category": "LEGAL_EFFECT",
                    "changes_document": True,
                    "changes": [change],
                    "affected_by": [],
                }],
            }]
        })
        return TemporalValidityRequest(
            as_of_date=as_of_date,
            retrieval_context=RetrievalContext(
                documents=documents,
                document_chunks=[],
                relationship_trees=[],
            ),
            document_changes=changes,
        )

    def test_partial_amendment_preserves_scope_text_and_sources(self):
        source_id = "80556ef0-8570-11f1-8b77-4f3fd10418c3"
        target_id = "b6891890-84ae-11f1-87e3-9b1f015b5a92"

        old_clause = self.chunks[
            f"{target_id}_000005_46b7a0c7bef7"
        ]
        old_table = self.chunks[
            f"{target_id}_000006_bc7f1b044f4a"
        ]
        new_clause = self.chunks[
            f"{source_id}_000001_3d4c04061a14"
        ]
        new_table = self.chunks[
            f"{source_id}_000002_4e8c9f835228"
        ]
        source_ids = [
            f"{source_id}_000000_41c941594035",
            new_clause["chunk_id"],
            new_table["chunk_id"],
            f"{source_id}_000005_09ad178ab496",
            f"{source_id}_000006_11545029190f",
        ]
        new_text = "\n".join([
            new_clause["content_text"], new_table["content_text"]
        ])

        # Derived expected extraction from the real amendment and date clauses.
        # Text is copied from source chunks; confidence is a test input.
        change = {
            "action": "SUA_DOI_BO_SUNG",
            "target_hierarchy_path": old_clause["hierarchy_path"],
            "old_text": "\n".join([
                old_clause["content_text"], old_table["content_text"]
            ]),
            "new_text": new_text,
            "effective_from": "2026-07-17",
            "effective_to": None,
            "source_chunk_ids": source_ids,
            "confidence": 1.0,
        }
        request = self.make_request(
            source_id, change, date(2026, 7, 18)
        )
        original = request.model_dump()

        result = evaluate_validity_rules(request)
        statuses = {
            item.doc_id: item.status
            for item in result.document_results
        }
        self.assertEqual(
            statuses[target_id], ValidityStatus.HET_HIEU_LUC_MOT_PHAN
        )
        self.assertEqual(len(result.hierarchy_results), 1)
        scope = result.hierarchy_results[0]
        self.assertEqual(scope.doc_id, target_id)
        self.assertEqual(
            scope.hierarchy_path, old_clause["hierarchy_path"]
        )
        # The amended version of this provision is in effect.
        self.assertEqual(scope.status, ValidityStatus.CON_HIEU_LUC)
        self.assertEqual(scope.effective_text, new_text)
        self.assertEqual(scope.valid_from, date(2026, 7, 17))
        self.assertIsNone(scope.valid_to)
        self.assertEqual(scope.applied_source_chunk_ids, source_ids)
        self.assertEqual(result.conflicts, [])
        self.assertEqual(result.missing_effective_dates, [])
        self.assertEqual(request.model_dump(), original)

    def test_applies_whole_document_suspension(self):
        source_id = "5809dfa0-6de0-11f1-9036-3bddcf58c6b4"
        target_id = "ec1fc0e0-6ddd-11f1-9c1b-63cb287bd5a2"
        source_ids = [
            f"{source_id}_000001_6abd15927f0d",
            f"{source_id}_000002_7faacd3e966a",
            f"{source_id}_000024_aab08b7271a7",
        ]
        for chunk_id in source_ids:
            self.assertIn(chunk_id, self.chunks)

        # Derived extraction from the suspension, target, and start clauses.
        # This scenario supplies no event ending the suspension.
        # It does not establish that the suspension continues indefinitely.
        change = {
            "action": "TAM_NGUNG_HIEU_LUC",
            "target_hierarchy_path": None,
            "old_text": None,
            "new_text": None,
            "effective_from": "2026-04-06",
            "effective_to": None,
            "source_chunk_ids": source_ids,
            "confidence": 1.0,
        }
        request = self.make_request(
            source_id, change, date(2026, 4, 7)
        )
        original = request.model_dump()

        result = evaluate_validity_rules(request)
        statuses = {
            item.doc_id: item.status
            for item in result.document_results
        }
        self.assertEqual(
            statuses[target_id], ValidityStatus.TAM_NGUNG_HIEU_LUC
        )
        self.assertEqual(
            set(statuses),
            {document.id for document in request.retrieval_context.documents},
        )
        self.assertEqual(result.conflicts, [])
        self.assertEqual(result.missing_effective_dates, [])
        self.assertEqual(request.model_dump(), original)

    def test_reports_unknown_when_amendment_scope_is_missing(self):
        source_id = "80556ef0-8570-11f1-8b77-4f3fd10418c3"
        target_id = "b6891890-84ae-11f1-87e3-9b1f015b5a92"
        source_ids = [
            f"{source_id}_000000_41c941594035",
            f"{source_id}_000005_09ad178ab496",
        ]

        # Deliberately incomplete extraction from real evidence:
        # the source identifies a scope, but this input omits it.
        change = {
            "action": "SUA_DOI_BO_SUNG",
            "target_hierarchy_path": None,
            "old_text": None,
            "new_text": None,
            "effective_from": "2026-07-17",
            "effective_to": None,
            "source_chunk_ids": source_ids,
            "confidence": 1.0,
        }
        request = self.make_request(
            source_id, change, date(2026, 7, 18)
        )
        original = request.model_dump()

        result = evaluate_validity_rules(request)
        statuses = {
            item.doc_id: item.status
            for item in result.document_results
        }
        self.assertEqual(
            statuses[target_id], ValidityStatus.KHONG_XAC_DINH
        )
        self.assertEqual(len(result.conflicts), 1)
        report = result.conflicts[0]
        self.assertEqual(report.doc_id, target_id)
        self.assertIsNone(report.hierarchy_path)
        self.assertEqual(report.source_chunk_ids, source_ids)
        self.assertTrue(report.reason)
        self.assertEqual(result.hierarchy_results, [])
        self.assertEqual(request.model_dump(), original)

    def test_duplicate_amendment_produces_one_hierarchy_result(self):
        source_id = "80556ef0-8570-11f1-8b77-4f3fd10418c3"
        target_id = "b6891890-84ae-11f1-87e3-9b1f015b5a92"
        target = self.chunks[
            f"{target_id}_000005_46b7a0c7bef7"
        ]
        clause_id = f"{source_id}_000001_3d4c04061a14"
        table_id = f"{source_id}_000002_4e8c9f835228"
        source_ids = [
            clause_id,
            table_id,
            f"{source_id}_000005_09ad178ab496",
        ]
        new_text = "\n".join(
            self.chunks[chunk_id]["content_text"]
            for chunk_id in (clause_id, table_id)
        )

        # Derived extraction of the real amendment, repeated identically.
        change = {
            "action": "SUA_DOI_BO_SUNG",
            "target_hierarchy_path": target["hierarchy_path"],
            "old_text": None,
            "new_text": new_text,
            "effective_from": "2026-07-17",
            "effective_to": None,
            "source_chunk_ids": source_ids,
            "confidence": 1.0,
        }
        request = self.make_request(
            source_id, change, date(2026, 7, 18)
        )
        node = request.document_changes.document_change_trees[0].affected_by[0]
        node.changes.append(node.changes[0].model_copy(deep=True))
        original = request.model_dump()

        result = evaluate_validity_rules(request)

        self.assertEqual(len(result.hierarchy_results), 1)
        scope = result.hierarchy_results[0]
        self.assertEqual(scope.doc_id, target_id)
        self.assertEqual(scope.hierarchy_path, target["hierarchy_path"])
        self.assertEqual(scope.effective_text, new_text)
        self.assertEqual(scope.applied_source_chunk_ids, source_ids)
        self.assertEqual(request.model_dump(), original)