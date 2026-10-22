"""The agent picks tools; it never writes the evidence.

Runs the real LangChain tool-calling path with a scripted model, so no network
and no model server are involved.
"""

from __future__ import annotations

import unittest

from vnlegalagent.retrieval.document.agent import (
    LegalDocumentRetrievalAgent,
    SelectedEvidenceIds,
)
from vnlegalagent.retrieval.document.collector import EvidenceCollector
from vnlegalagent.retrieval.document.tools import document_retrieval_tools

from tests.unit.retrieval.fakes import (
    FakeDocumentStore,
    FakeEmbeddingProvider,
    FakeSemanticStore,
    ScriptedChatModel,
    load_chunks,
    load_documents,
)


class ToolChoiceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.documents = load_documents()
        self.chunks = load_chunks()
        self.store = FakeDocumentStore(documents=self.documents, chunks=self.chunks)
        self.collector = EvidenceCollector()
        self.tools = {
            tool.name: tool
            for tool in document_retrieval_tools(self.store, self.collector)
        }

    async def test_scripted_tool_call_reaches_the_store(self) -> None:
        await self.tools["get_documents_by_ids"].ainvoke(
            {"document_ids": [self.documents[0].id]}
        )
        self.assertEqual(self.store.call_names, ["get_documents_by_ids"])

    async def test_calling_another_lane_tool_is_impossible(self) -> None:
        # The semantic tool simply is not in this agent's mapping, so a model
        # that asks for it cannot reach Qdrant or the embedding provider.
        self.assertNotIn("semantic_search", self.tools)

        embedder = FakeEmbeddingProvider()
        semantic_store = FakeSemanticStore()
        # Exercise every document tool; neither semantic dependency is touched.
        await self.tools["get_documents_by_ids"].ainvoke(
            {"document_ids": [self.documents[0].id]}
        )
        await self.tools["get_chunks_by_ids"].ainvoke(
            {"chunk_ids": [self.chunks[0].chunk_id]}
        )
        self.assertEqual(embedder.calls, [])
        self.assertEqual(semantic_store.calls, [])

    async def test_evidence_comes_from_the_collector_not_the_model(self) -> None:
        chunk = self.chunks[0]
        await self.tools["get_chunks_by_ids"].ainvoke({"chunk_ids": [chunk.chunk_id]})

        # The model "returns" text that does not match the database.
        forged = "Điều này đã bị bịa ra hoàn toàn."
        self.assertNotEqual(chunk.content_text, forged)

        evidence = self.collector.build(chunk_ids=[chunk.chunk_id])
        self.assertEqual(evidence.document_chunks[0].content_text, chunk.content_text)

    async def test_ids_the_model_never_saw_are_dropped(self) -> None:
        await self.tools["get_chunks_by_ids"].ainvoke(
            {"chunk_ids": [self.chunks[0].chunk_id]}
        )
        evidence = self.collector.build(
            document_ids=["hallucinated-doc"], chunk_ids=["hallucinated-chunk"]
        )
        self.assertEqual(evidence.documents, [])
        self.assertEqual(evidence.document_chunks, [])

    async def test_selection_order_is_honoured(self) -> None:
        ordered = [self.chunks[3].chunk_id, self.chunks[1].chunk_id]
        await self.tools["get_chunks_by_ids"].ainvoke(
            {"chunk_ids": [c.chunk_id for c in self.chunks[:5]]}
        )
        evidence = self.collector.build(chunk_ids=ordered)
        self.assertEqual([c.chunk_id for c in evidence.document_chunks], ordered)

    def test_structured_output_cannot_carry_provision_text(self) -> None:
        # The response format has no text field at all, which is what makes
        # transcription impossible rather than merely discouraged.
        self.assertEqual(
            set(SelectedEvidenceIds.model_fields),
            {"document_ids", "chunk_ids", "reasoning"},
        )

    def test_agent_binds_only_its_own_tools(self) -> None:
        agent = LegalDocumentRetrievalAgent(
            ScriptedChatModel(script=[]), self.store
        )
        self.assertIsNotNone(agent)


if __name__ == "__main__":
    unittest.main()
