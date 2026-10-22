"""Unknown IDs are skipped quietly, never fabricated, never fatal."""

from __future__ import annotations

import json
import unittest

from vnlegalagent.contracts import DocumentRetrievalAction, DocumentRetrievalRequest
from vnlegalagent.retrieval.document.collector import EvidenceCollector
from vnlegalagent.retrieval.document.service import (
    missing_document_ids,
    retrieve_documents,
)
from vnlegalagent.retrieval.document.tools import document_retrieval_tools

from tests.unit.retrieval.fakes import FakeDocumentStore, load_chunks, load_documents

#: A real relationship endpoint that has no row in `documents`. 16.181 Neo4j
#: nodes look like this. They sit on the outgoing side of `Căn cứ` edges, so
#: an incoming-only traversal never reaches them — but the adapter still has
#: to survive being asked.
UNKNOWN_ID = "this-document-id-is-not-in-the-corpus"


class MissingIdentifierTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.documents = load_documents()
        self.store = FakeDocumentStore(documents=self.documents, chunks=load_chunks())

    async def test_mixed_ids_return_only_real_rows_in_order(self) -> None:
        real_first = self.documents[0].id
        real_second = self.documents[1].id
        request = DocumentRetrievalRequest(
            action=DocumentRetrievalAction.GET_DOCUMENTS_BY_IDS,
            document_ids=[real_first, UNKNOWN_ID, real_second],
        )
        evidence = await retrieve_documents(request, self.store)

        self.assertEqual(
            [d.id for d in evidence.documents], [real_first, real_second]
        )

    async def test_no_empty_placeholder_row_is_inserted(self) -> None:
        request = DocumentRetrievalRequest(
            action=DocumentRetrievalAction.GET_DOCUMENTS_BY_IDS,
            document_ids=[UNKNOWN_ID],
        )
        evidence = await retrieve_documents(request, self.store)
        self.assertEqual(evidence.documents, [])

    async def test_tool_reports_the_gap_without_widening_the_contract(self) -> None:
        collector = EvidenceCollector()
        tools = {t.name: t for t in document_retrieval_tools(self.store, collector)}
        payload = json.loads(
            await tools["get_documents_by_ids"].ainvoke(
                {"document_ids": [self.documents[0].id, UNKNOWN_ID]}
            )
        )
        self.assertEqual(payload["requested"], 2)
        self.assertEqual(payload["count"], 1)
        self.assertEqual(payload["not_found"], [UNKNOWN_ID])

        # DocumentEvidence sets extra="forbid", so the gap must be reported in
        # tool text and never as a new contract field.
        evidence = collector.build()
        self.assertNotIn("not_found", evidence.model_dump())

    def test_missing_helper_preserves_request_order(self) -> None:
        found = [self.documents[1], self.documents[0]]
        requested = [self.documents[0].id, UNKNOWN_ID, self.documents[1].id, "zzz"]
        self.assertEqual(missing_document_ids(requested, found), [UNKNOWN_ID, "zzz"])

    async def test_unknown_chunk_ids_are_skipped(self) -> None:
        chunks = load_chunks()
        request = DocumentRetrievalRequest(
            action=DocumentRetrievalAction.GET_CHUNKS_BY_IDS,
            chunk_ids=[chunks[0].chunk_id, "no-such-chunk"],
        )
        evidence = await retrieve_documents(request, self.store)
        self.assertEqual(
            [c.chunk_id for c in evidence.document_chunks], [chunks[0].chunk_id]
        )

    async def test_empty_id_list_touches_no_store(self) -> None:
        request = DocumentRetrievalRequest(
            action=DocumentRetrievalAction.GET_DOCUMENTS_BY_IDS,
            document_ids=[],
        )
        evidence = await retrieve_documents(request, self.store)
        self.assertEqual(evidence.documents, [])


if __name__ == "__main__":
    unittest.main()
