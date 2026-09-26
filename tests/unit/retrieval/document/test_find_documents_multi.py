"""A document number is not a key, and the tool must not pretend otherwise."""

from __future__ import annotations

import json
import unittest

from vnlegalagent.contracts import DocumentRetrievalAction, DocumentRetrievalRequest
from vnlegalagent.infrastructure.postgres.errors import UnknownMetadataField
from vnlegalagent.infrastructure.postgres.queries import (
    ALLOWED_METADATA_COLUMNS,
    build_metadata_filters,
)
from vnlegalagent.retrieval.document.collector import EvidenceCollector
from vnlegalagent.retrieval.document.service import retrieve_documents
from vnlegalagent.retrieval.document.tools import document_retrieval_tools

from tests.unit.retrieval.fakes import FakeDocumentStore, load_chunks, load_documents


class FindDocumentsTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.documents = load_documents()
        self.store = FakeDocumentStore(documents=self.documents, chunks=load_chunks())

    async def test_result_is_always_a_list(self) -> None:
        request = DocumentRetrievalRequest(
            action=DocumentRetrievalAction.FIND_DOCUMENTS,
            so_ky_hieu=self.documents[0].so_ky_hieu,
        )
        evidence = await retrieve_documents(request, self.store)
        self.assertIsInstance(evidence.documents, list)

    async def test_tool_returns_disambiguating_fields(self) -> None:
        # 842 so_ky_hieu values are shared, one by 35 documents. Without these
        # fields the model has no way to choose between them.
        collector = EvidenceCollector()
        tools = {t.name: t for t in document_retrieval_tools(self.store, collector)}
        payload = json.loads(
            await tools["find_documents"].ainvoke(
                {"so_ky_hieu": self.documents[0].so_ky_hieu}
            )
        )
        self.assertGreaterEqual(payload["count"], 1)
        first = payload["documents"][0]
        for field in (
            "id",
            "so_ky_hieu",
            "co_quan_ban_hanh",
            "ngay_ban_hanh",
            "pham_vi",
            "tinh_trang_hieu_luc",
        ):
            self.assertIn(field, first)

    async def test_tool_never_exposes_provision_text(self) -> None:
        collector = EvidenceCollector()
        tools = {t.name: t for t in document_retrieval_tools(self.store, collector)}
        raw = await tools["find_documents"].ainvoke({"title": "Quy định"})
        self.assertNotIn("content_text", raw)

    async def test_ordering_puts_newest_first(self) -> None:
        request = DocumentRetrievalRequest(
            action=DocumentRetrievalAction.FIND_DOCUMENTS,
        )
        evidence = await retrieve_documents(request, self.store)
        dated = [d.ngay_ban_hanh for d in evidence.documents if d.ngay_ban_hanh]
        self.assertEqual(dated, sorted(dated, reverse=True))


class MetadataFilterTests(unittest.TestCase):
    def test_allowed_column_becomes_a_bound_parameter(self) -> None:
        sql, params, next_index = build_metadata_filters(
            {"loai_van_ban": "Thông tư"}, first_index=3
        )
        self.assertEqual(sql, "AND loai_van_ban = $3")
        self.assertEqual(params, ["Thông tư"])
        self.assertEqual(next_index, 4)

    def test_unknown_column_is_rejected(self) -> None:
        with self.assertRaises(UnknownMetadataField) as caught:
            build_metadata_filters({"drop_table": "x"}, first_index=3)
        self.assertIn("drop_table", str(caught.exception))

    def test_injection_attempt_is_rejected_as_unknown_field(self) -> None:
        # The key is the only thing ever concatenated, and it must come from
        # the allow-list, so a crafted key can never reach the statement.
        with self.assertRaises(UnknownMetadataField):
            build_metadata_filters({"id = id; DROP TABLE documents --": "x"}, 3)

    def test_values_are_never_interpolated(self) -> None:
        sql, params, _ = build_metadata_filters(
            {"nganh": "'; DROP TABLE documents; --"}, first_index=3
        )
        self.assertNotIn("DROP", sql)
        self.assertEqual(params, ["'; DROP TABLE documents; --"])

    def test_date_columns_are_deliberately_not_filterable(self) -> None:
        for column in ("ngay_ban_hanh", "ngay_co_hieu_luc", "ngay_het_hieu_luc"):
            self.assertNotIn(column, ALLOWED_METADATA_COLUMNS)

    def test_no_filters_produces_no_sql(self) -> None:
        self.assertEqual(build_metadata_filters(None, 3), ("", [], 3))
        self.assertEqual(build_metadata_filters({}, 3), ("", [], 3))


if __name__ == "__main__":
    unittest.main()
