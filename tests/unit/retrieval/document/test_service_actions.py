"""All five DocumentRetrievalAction branches against an isolated store."""

from __future__ import annotations

import unittest

from vnlegalagent.contracts import DocumentRetrievalAction, DocumentRetrievalRequest
from vnlegalagent.retrieval.document.service import retrieve_documents

from tests.unit.retrieval.fakes import FakeDocumentStore, load_chunks, load_documents


class ServiceActionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.documents = load_documents()
        self.chunks = load_chunks()
        self.store = FakeDocumentStore(documents=self.documents, chunks=self.chunks)

    async def test_find_documents_dispatches_and_returns_no_chunks(self) -> None:
        target = self.documents[0]
        request = DocumentRetrievalRequest(
            action=DocumentRetrievalAction.FIND_DOCUMENTS,
            so_ky_hieu=target.so_ky_hieu,
        )
        evidence = await retrieve_documents(request, self.store)

        self.assertEqual(self.store.call_names, ["find_documents"])
        self.assertIn(target.id, [d.id for d in evidence.documents])
        self.assertEqual(evidence.document_chunks, [])

    async def test_get_documents_by_ids_preserves_input_order(self) -> None:
        ids = [self.documents[2].id, self.documents[0].id, self.documents[1].id]
        request = DocumentRetrievalRequest(
            action=DocumentRetrievalAction.GET_DOCUMENTS_BY_IDS,
            document_ids=ids,
        )
        evidence = await retrieve_documents(request, self.store)

        self.assertEqual([d.id for d in evidence.documents], ids)
        self.assertEqual(evidence.document_chunks, [])

    async def test_get_chunks_by_document_back_fills_metadata(self) -> None:
        doc_id = self.chunks[0].doc_id
        request = DocumentRetrievalRequest(
            action=DocumentRetrievalAction.GET_CHUNKS_BY_DOCUMENT,
            document_ids=[doc_id],
        )
        evidence = await retrieve_documents(request, self.store)

        self.assertTrue(evidence.document_chunks)
        self.assertTrue(
            all(chunk.doc_id == doc_id for chunk in evidence.document_chunks)
        )
        # The back-fill is what gives the orchestration layer has_relationship.
        self.assertEqual(
            self.store.call_names,
            ["get_chunks_by_document", "get_documents_by_ids"],
        )
        self.assertEqual([d.id for d in evidence.documents], [doc_id])

    async def test_get_chunks_by_ids_preserves_rank_order(self) -> None:
        ordered = [self.chunks[4].chunk_id, self.chunks[1].chunk_id, self.chunks[9].chunk_id]
        request = DocumentRetrievalRequest(
            action=DocumentRetrievalAction.GET_CHUNKS_BY_IDS,
            chunk_ids=ordered,
        )
        evidence = await retrieve_documents(request, self.store)

        # Losing this order loses the semantic ranking.
        self.assertEqual([c.chunk_id for c in evidence.document_chunks], ordered)

    async def test_keyword_search_dispatches_with_scope(self) -> None:
        doc_id = self.chunks[0].doc_id
        request = DocumentRetrievalRequest(
            action=DocumentRetrievalAction.SEARCH_CHUNKS_BY_DOCUMENT_KEYWORD,
            document_ids=[doc_id],
            affected_document_id="some-other-document",
            keyword="88/2025/TT-BTC",
        )
        await retrieve_documents(request, self.store)

        call = self.store.calls[0]
        self.assertEqual(call.name, "search_chunks_by_document_keyword")
        self.assertEqual(call.kwargs["document_ids"], [doc_id])
        self.assertEqual(call.kwargs["keyword"], "88/2025/TT-BTC")

    async def test_back_fill_can_be_disabled(self) -> None:
        request = DocumentRetrievalRequest(
            action=DocumentRetrievalAction.GET_CHUNKS_BY_IDS,
            chunk_ids=[self.chunks[0].chunk_id],
        )
        evidence = await retrieve_documents(request, self.store, back_fill_metadata=False)

        self.assertEqual(self.store.call_names, ["get_chunks_by_ids"])
        self.assertEqual(evidence.documents, [])

    async def test_empty_document_with_no_chunks_returns_empty_list(self) -> None:
        # The dataset has documents that produced no chunks at all; that must
        # be an empty result, not an error.
        request = DocumentRetrievalRequest(
            action=DocumentRetrievalAction.GET_CHUNKS_BY_DOCUMENT,
            document_ids=["hhtquyetdinh_466"],
        )
        evidence = await retrieve_documents(request, self.store)

        self.assertEqual(evidence.document_chunks, [])
        self.assertEqual(evidence.documents, [])


if __name__ == "__main__":
    unittest.main()
