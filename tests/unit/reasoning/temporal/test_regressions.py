"""Temporal review reproductions; no production rule is replaced or mocked.

All scenarios in this file are SYNTHETIC TEST INPUTS, not legal extractions.
Document IDs, metadata records, chunk IDs, and text are reused from
member_b_temporal_scopes.json. Dates, Article 5/6 paths, event combinations,
and nested edges are deliberately altered to isolate engine behavior.

Regression tests assert invariants from the temporal design: consistent
as-of output, unknown plus provenance for unresolved evidence, and no
arbitrary winner between contradictory changes. They are intentionally left
failing when the current engine violates those invariants.

Characterization tests are named explicitly and do NOT approve a legal
policy. Boundary, source-validity, and invalid-input decisions are documented
in docs/temporal-regression-review.md. Change those tests when policy changes.
"""

from copy import deepcopy
from datetime import date
import json
from pathlib import Path
import unittest

from vnlegalagent.contracts import (
    Change,
    ChangeNode,
    DocumentChangeResult,
    DocumentChangeTree,
    DocumentMetadata,
    RetrievalContext,
    TemporalValidityRequest,
    ValidityStatus,
)
from vnlegalagent.reasoning.temporal.rules import evaluate_validity_rules


# Synthetic scopes; these are NOT asserted to be the real fixture's location.
ARTICLE_5 = {"điều": {"nhãn": "Điều 5"}}
ARTICLE_6 = {"điều": {"nhãn": "Điều 6"}}
PARAGRAPH_1 = {
    "điều": {"nhãn": "Điều 5", "khoản": {"nhãn": "Khoản 1"}}
}
START = date(2026, 1, 1)
EARLY = date(2026, 6, 1)
LATER = date(2026, 7, 1)
QUERY = date(2026, 8, 1)
END = date(2027, 1, 1)


def business_values(decision):
    """Ignore record/source-ID ordering, retaining all other decision values."""
    value = decision.model_dump(mode="json")
    for name in (
        "document_results", "hierarchy_results", "conflicts",
        "missing_effective_dates",
    ):
        for record in value[name]:
            for key in ("source_chunk_ids", "applied_source_chunk_ids"):
                if key in record:
                    record[key] = sorted(record[key])
        value[name] = sorted(
            value[name], key=lambda record: json.dumps(record, sort_keys=True)
        )
    return value


class TemporalFixtureMixin:
    """Reuse the scope fixture without inheriting/rerunning its test methods."""

    def setUp(self):
        self.maxDiff = 1600
        fixture = Path(__file__).resolve().parents[3] / "fixtures"
        self.fixture = json.loads(
            (fixture / "member_b_temporal_scopes.json").read_text(
                encoding="utf-8"
            )
        )
        self.a = "80556ef0-8570-11f1-8b77-4f3fd10418c3"
        self.b = "b6891890-84ae-11f1-87e3-9b1f015b5a92"
        self.c = "5809dfa0-6de0-11f1-9036-3bddcf58c6b4"
        chunks = {
            row["chunk_id"]: row for row in self.fixture["source_chunks"]
        }
        self.source_one = f"{self.a}_000002_4e8c9f835228"
        self.source_two = f"{self.a}_000001_3d4c04061a14"
        self.source_c = f"{self.c}_000001_6abd15927f0d"
        self.text_one = chunks[self.source_one]["content_text"]
        self.text_two = chunks[self.source_two]["content_text"]
        self.assertNotEqual(self.text_one, self.text_two)

    def event(self, *, scope, action="SUA_DOI_BO_SUNG", **overrides):
        # SYNTHETIC extraction: copy fixture text/IDs, not a new legal claim.
        values = {
            "action": action,
            "target_hierarchy_path": deepcopy(scope),
            "old_text": None,
            "new_text": self.text_one,
            "effective_from": EARLY,
            "effective_to": None,
            "source_chunk_ids": [self.source_one],
            "confidence": 1.0,
        }
        values.update(overrides)
        return Change.model_validate(values)

    def node(self, source_id, events, *, children=()):
        # SYNTHETIC edge: the reused document IDs do not prove this relation.
        return ChangeNode.model_validate({
            "document_id": source_id,
            "relationship": events[0].action.value,
            "name": events[0].action.value,
            "category": "LEGAL_EFFECT",
            "changes_document": True,
            "changes": [event.model_dump() for event in events],
            "affected_by": [child.model_dump() for child in children],
        })

    def request(self, nodes=(), *, as_of=QUERY, metadata=None):
        # SYNTHETIC intervals make all three reused records current by default.
        # model_validate (not model_copy(update=...)) exercises the contracts.
        overrides = metadata or {}
        documents = []
        for row in self.fixture["metadata"]:
            if row["id"] not in (self.a, self.b, self.c):
                continue
            values = {
                **row,
                "has_relationship": True,
                "ngay_co_hieu_luc": START,
                "ngay_het_hieu_luc": END,
            }
            values.update(overrides.get(row["id"], {}))
            documents.append(DocumentMetadata.model_validate(values))
        return TemporalValidityRequest.model_validate({
            "as_of_date": as_of,
            "retrieval_context": RetrievalContext(
                documents=documents,
                document_chunks=[],
                relationship_trees=[],
            ).model_dump(),
            "document_changes": DocumentChangeResult(
                document_change_trees=[DocumentChangeTree(
                    document_id=self.b, affected_by=list(nodes)
                )]
            ).model_dump(),
        })

    def evaluate_unchanged(self, request):
        before = request.model_dump(mode="json")
        try:
            return evaluate_validity_rules(request)
        finally:
            self.assertEqual(request.model_dump(mode="json"), before)

    def status(self, result, document_id):
        return next(
            row.status for row in result.document_results
            if row.doc_id == document_id
        )

    def scopes(self, result, document_id):
        return [
            row for row in result.hierarchy_results
            if row.doc_id == document_id
        ]

    def contradictory_events(self):
        return (
            self.event(scope=ARTICLE_5),
            self.event(
                scope=ARTICLE_5, new_text=self.text_two,
                source_chunk_ids=[self.source_two],
            ),
        )


class TemporalRegressionTests(TemporalFixtureMixin, unittest.TestCase):
    """Specification-backed assertions; failures reproduce engine defects."""

    def test_later_whole_replacement_cannot_leave_open_current_article(self):
        amendment = self.event(scope=ARTICLE_5)
        replacement = self.event(
            scope=None, action="THAY_THE", effective_from=LATER,
            new_text=None, source_chunk_ids=[self.source_c],
        )
        result = self.evaluate_unchanged(self.request([
            self.node(self.a, [amendment]),
            self.node(self.c, [replacement]),
        ]))
        self.assertEqual(
            self.status(result, self.b), ValidityStatus.HET_HIEU_LUC_TOAN_BO
        )
        stale = [
            row for row in self.scopes(result, self.b)
            if row.status == ValidityStatus.CON_HIEU_LUC
            and (row.valid_to is None or row.valid_to >= QUERY)
        ]
        # Permit omitted scopes or closed historical versions; do not prescribe
        # a replacement-day inclusion rule. Query is well after replacement.
        self.assertEqual(
            [(row.hierarchy_path, row.status, row.valid_to) for row in stale],
            [], "A fully replaced document still exposes a current Article 5",
        )

    def test_same_date_scope_action_with_different_text_reports_conflict(self):
        events = self.contradictory_events()
        result = self.evaluate_unchanged(self.request([
            self.node(self.a, events)
        ]))
        self.assertEqual(len(result.conflicts), 1)
        report = result.conflicts[0]
        self.assertEqual(report.doc_id, self.b)
        self.assertEqual(report.hierarchy_path, ARTICLE_5)
        self.assertEqual(
            set(report.source_chunk_ids), {self.source_one, self.source_two}
        )
        self.assertTrue(report.reason)
        self.assertEqual(
            self.status(result, self.b), ValidityStatus.KHONG_XAC_DINH
        )

    def test_reversing_equal_date_events_cannot_select_different_text(self):
        first, second = self.contradictory_events()
        forward = self.evaluate_unchanged(self.request([
            self.node(self.a, [first, second])
        ]))
        backward = self.evaluate_unchanged(self.request([
            self.node(self.a, [second, first])
        ]))
        self.assertEqual(business_values(forward), business_values(backward))

    def test_reordering_equal_date_branches_cannot_select_different_text(self):
        first, second = self.contradictory_events()
        branch_a = self.node(self.a, [first])
        branch_c = self.node(self.c, [second])
        forward = self.evaluate_unchanged(self.request([branch_a, branch_c]))
        backward = self.evaluate_unchanged(self.request([branch_c, branch_a]))
        self.assertEqual(business_values(forward), business_values(backward))

    def check_incomplete_amendment(self, **missing):
        unresolved = self.event(scope=ARTICLE_5, **missing)
        valid = self.event(
            scope=ARTICLE_6, effective_from=LATER,
            source_chunk_ids=[self.source_two],
        )
        result = self.evaluate_unchanged(self.request([
            self.node(self.a, [unresolved, valid])
        ]))
        self.assertEqual(
            self.status(result, self.b), ValidityStatus.KHONG_XAC_DINH,
            "A later event on Article 6 hid unresolved Article 5 evidence",
        )
        reports = [
            row for row in result.conflicts
            if row.doc_id == self.b and row.hierarchy_path == ARTICLE_5
        ]
        self.assertTrue(reports, "Missing an explanation for Article 5")
        self.assertTrue(reports[0].reason)
        self.assertEqual(
            reports[0].source_chunk_ids, unresolved.source_chunk_ids
        )

    def test_missing_new_text_is_not_overwritten_by_later_other_scope(self):
        self.check_incomplete_amendment(new_text=None)

    def test_missing_source_ids_are_not_overwritten_by_later_other_scope(self):
        self.check_incomplete_amendment(source_chunk_ids=[])

    def test_document_end_before_start_is_not_a_definitive_expiry(self):
        request = self.request(metadata={self.b: {
            "ngay_co_hieu_luc": LATER,
            "ngay_het_hieu_luc": EARLY,
        }})
        target = next(
            doc for doc in request.retrieval_context.documents
            if doc.id == self.b
        )
        # Contracts currently ACCEPT end < start. No validator is bypassed.
        self.assertLess(target.ngay_het_hieu_luc, target.ngay_co_hieu_luc)
        result = self.evaluate_unchanged(request)
        self.assertEqual(
            self.status(result, self.b), ValidityStatus.KHONG_XAC_DINH
        )
        self.assertTrue(any(
            row.doc_id == self.b and row.reason
            for row in result.conflicts
        ))


class TemporalCharacterizationAndControlTests(TemporalFixtureMixin, unittest.TestCase):
    """Named characterizations record policy gaps; controls check known rules."""

    def test_characterization_overlapping_scopes_only_match_exact_json(self):
        article = self.event(scope=ARTICLE_5)
        paragraph = self.event(
            scope=PARAGRAPH_1, action="TAM_NGUNG_HIEU_LUC",
            new_text=None, source_chunk_ids=[self.source_two],
        )
        result = self.evaluate_unchanged(self.request([
            self.node(self.a, [article]), self.node(self.c, [paragraph]),
        ]))
        self.assertEqual(
            self.status(result, self.b), ValidityStatus.KHONG_XAC_DINH
        )
        # CHARACTERIZATION, NOT APPROVAL: only the unsupported paragraph is
        # reported. Deciding compatibility of parent/child actions needs an
        # overlap policy; different actions alone do not establish precedence.
        report, = result.conflicts
        self.assertEqual(report.doc_id, self.b)
        self.assertEqual(report.hierarchy_path, PARAGRAPH_1)
        self.assertEqual(report.source_chunk_ids, [self.source_two])
        self.assertIn("unsupported", report.reason)
        scope, = self.scopes(result, self.b)
        self.assertEqual(scope.hierarchy_path, ARTICLE_5)
        self.assertEqual(scope.status, ValidityStatus.CON_HIEU_LUC)
        self.assertIsNone(scope.valid_to)

    def test_characterization_event_before_target_start_is_accepted_and_applied(self):
        event = self.event(scope=ARTICLE_5)
        request = self.request(
            [self.node(self.a, [event])],
            metadata={self.b: {"ngay_co_hieu_luc": LATER}},
        )
        target = next(
            doc for doc in request.retrieval_context.documents
            if doc.id == self.b
        )
        self.assertLess(event.effective_from, target.ngay_co_hieu_luc)
        result = self.evaluate_unchanged(request)
        # CHARACTERIZATION, NOT APPROVAL: contract validation accepts this
        # ordering and current code publishes a version starting before B.
        # Do not assume all prospective/pre-start amendments are forbidden.
        self.assertEqual(
            self.status(result, self.b), ValidityStatus.HET_HIEU_LUC_MOT_PHAN
        )
        scope, = self.scopes(result, self.b)
        self.assertEqual(scope.valid_from, EARLY)
        self.assertLess(scope.valid_from, target.ngay_co_hieu_luc)
        self.assertEqual(scope.effective_text, self.text_one)
        self.assertEqual(result.conflicts, [])

    def test_characterization_already_ended_metadata_has_no_current_scope(self):
        amendment = self.event(scope=ARTICLE_5)
        replacement = self.event(
            scope=None, action="THAY_THE", effective_from=LATER,
            new_text=None, source_chunk_ids=[self.source_c],
        )
        result = self.evaluate_unchanged(self.request(
            [self.node(self.a, [amendment]), self.node(self.c, [replacement])],
            metadata={self.b: {"ngay_het_hieu_luc": date(2026, 7, 15)}},
        ))
        self.assertEqual(
            self.status(result, self.b), ValidityStatus.HET_HIEU_LUC_TOAN_BO
        )
        self.assertEqual(self.scopes(result, self.b), [])
        self.assertEqual(result.conflicts, [])

    def test_distinct_dates_are_sorted_independent_of_input_order(self):
        first = self.event(scope=ARTICLE_5)
        second = self.event(
            scope=ARTICLE_5, effective_from=LATER, new_text=self.text_two,
            source_chunk_ids=[self.source_two],
        )
        forward = self.evaluate_unchanged(self.request([
            self.node(self.a, [first, second])
        ]))
        backward = self.evaluate_unchanged(self.request([
            self.node(self.a, [second, first])
        ]))
        self.assertEqual(business_values(forward), business_values(backward))
        scope, = self.scopes(forward, self.b)
        self.assertEqual(scope.effective_text, self.text_two)
        self.assertEqual(scope.valid_from, LATER)

    def test_undated_uncertainty_survives_a_later_other_scope(self):
        undated = self.event(scope=ARTICLE_5, effective_from=None)
        valid = self.event(scope=ARTICLE_6, effective_from=LATER)
        result = self.evaluate_unchanged(self.request([
            self.node(self.a, [undated, valid])
        ]))
        self.assertEqual(
            self.status(result, self.b), ValidityStatus.KHONG_XAC_DINH
        )
        missing, = result.missing_effective_dates
        self.assertEqual(missing.doc_id, self.b)
        self.assertEqual(missing.missing_fields, ["effective_from"])
        self.assertEqual(missing.source_chunk_ids, [self.source_one])

    def test_characterization_nested_c_targets_a_not_b(self):
        amendment = self.event(scope=ARTICLE_5)
        replace_a = self.event(
            scope=None, action="THAY_THE", effective_from=LATER,
            new_text=None, source_chunk_ids=[self.source_c],
        )
        child_c = self.node(self.c, [replace_a])
        result = self.evaluate_unchanged(self.request([
            self.node(self.a, [amendment], children=[child_c])
        ]))
        self.assertEqual(
            self.status(result, self.a), ValidityStatus.HET_HIEU_LUC_TOAN_BO
        )
        # CHARACTERIZATION: A's later replacement does not currently reverse
        # its earlier effect on B. No legal restoration rule is implied.
        self.assertEqual(
            self.status(result, self.b), ValidityStatus.HET_HIEU_LUC_MOT_PHAN
        )
        scope, = self.scopes(result, self.b)
        self.assertEqual(scope.hierarchy_path, ARTICLE_5)
        self.assertEqual(scope.applied_source_chunk_ids, [self.source_one])
        self.assertEqual(self.scopes(result, self.a), [])

    def test_characterization_source_expiry_does_not_gate_target_effect(self):
        amendment = self.event(scope=ARTICLE_5)
        nodes = [self.node(self.a, [amendment])]
        for source_end in (date(2026, 5, 1), LATER):
            with self.subTest(source_end=source_end):
                result = self.evaluate_unchanged(self.request(
                    nodes,
                    metadata={self.a: {"ngay_het_hieu_luc": source_end}},
                ))
                self.assertEqual(
                    self.status(result, self.a),
                    ValidityStatus.HET_HIEU_LUC_TOAN_BO,
                )
                # Covers expiry before AND after the amendment. Whether a
                # source was authorized at event time is an open policy.
                self.assertEqual(
                    self.status(result, self.b),
                    ValidityStatus.HET_HIEU_LUC_MOT_PHAN,
                )
                scope, = self.scopes(result, self.b)
                self.assertEqual(scope.effective_text, self.text_one)
                self.assertEqual(result.conflicts, [])

    def test_characterization_source_not_started_does_not_gate_target_effect(self):
        result = self.evaluate_unchanged(self.request(
            [self.node(self.a, [self.event(scope=ARTICLE_5)])],
            metadata={self.a: {"ngay_co_hieu_luc": date(2026, 9, 1)}},
        ))
        self.assertEqual(
            self.status(result, self.a), ValidityStatus.CHUA_CO_HIEU_LUC
        )
        self.assertEqual(
            self.status(result, self.b), ValidityStatus.HET_HIEU_LUC_MOT_PHAN
        )
        self.assertEqual(result.conflicts, [])

    def test_identical_scopes_with_different_actions_are_reported(self):
        article = self.event(scope=ARTICLE_5)
        suspension = self.event(
            scope=ARTICLE_5, action="TAM_NGUNG_HIEU_LUC",
            new_text=None, source_chunk_ids=[self.source_two],
        )
        result = self.evaluate_unchanged(self.request([
            self.node(self.a, [article]), self.node(self.c, [suspension])
        ]))
        self.assertEqual(
            self.status(result, self.b), ValidityStatus.KHONG_XAC_DINH
        )
        report, = result.conflicts
        self.assertEqual(report.hierarchy_path, ARTICLE_5)
        self.assertEqual(
            set(report.source_chunk_ids), {self.source_one, self.source_two}
        )
        self.assertEqual(self.scopes(result, self.b), [])

    def test_characterization_exact_document_start_and_end_are_unknown(self):
        for query in (START, END):
            with self.subTest(query=query):
                result = self.evaluate_unchanged(self.request(as_of=query))
                self.assertEqual(
                    self.status(result, self.b), ValidityStatus.KHONG_XAC_DINH
                )
                self.assertEqual(result.hierarchy_results, [])
                self.assertEqual(result.conflicts, [])
                self.assertEqual(result.missing_effective_dates, [])

    def test_characterization_exact_event_start_is_unknown(self):
        for action, scope in (
            ("SUA_DOI_BO_SUNG", ARTICLE_5), ("THAY_THE", None),
        ):
            with self.subTest(action=action):
                event = self.event(scope=scope, action=action)
                result = self.evaluate_unchanged(self.request(
                    [self.node(self.a, [event])], as_of=EARLY,
                ))
                self.assertEqual(
                    self.status(result, self.b), ValidityStatus.KHONG_XAC_DINH
                )
                self.assertEqual(result.hierarchy_results, [])
                self.assertEqual(result.conflicts, [])
                self.assertEqual(result.missing_effective_dates, [])

    def test_characterization_start_without_end_remains_unknown(self):
        result = self.evaluate_unchanged(self.request(
            metadata={self.b: {"ngay_het_hieu_luc": None}},
        ))
        self.assertEqual(
            self.status(result, self.b), ValidityStatus.KHONG_XAC_DINH
        )
        self.assertEqual(result.conflicts, [])
        self.assertEqual(result.missing_effective_dates, [])

    def test_characterization_bounded_event_is_unknown_before_on_after_end(self):
        event = self.event(
            scope=None, action="TAM_NGUNG_HIEU_LUC", new_text=None,
            effective_to=LATER,
        )
        for query in (date(2026, 6, 30), LATER, date(2026, 7, 2)):
            with self.subTest(query=query):
                result = self.evaluate_unchanged(self.request(
                    [self.node(self.a, [event])], as_of=query,
                ))
                self.assertEqual(
                    self.status(result, self.b), ValidityStatus.KHONG_XAC_DINH
                )
                report, = result.conflicts
                self.assertEqual(report.doc_id, self.b)
                self.assertIsNone(report.hierarchy_path)
                self.assertEqual(report.source_chunk_ids, [self.source_one])
                self.assertIn("end-date", report.reason)
                self.assertEqual(result.hierarchy_results, [])

    def test_characterization_contract_accepts_event_end_before_start(self):
        event = self.event(
            scope=None, action="TAM_NGUNG_HIEU_LUC", new_text=None,
            effective_from=LATER, effective_to=EARLY,
        )
        # Exercise validation of both the Change and enclosing request.
        request = self.request([self.node(self.a, [event])])
        self.assertLess(event.effective_to, event.effective_from)
        result = self.evaluate_unchanged(request)
        self.assertEqual(
            self.status(result, self.b), ValidityStatus.KHONG_XAC_DINH
        )
        report, = result.conflicts
        self.assertIn("end-date", report.reason)
        self.assertEqual(report.source_chunk_ids, [self.source_one])


if __name__ == "__main__":
    unittest.main()
