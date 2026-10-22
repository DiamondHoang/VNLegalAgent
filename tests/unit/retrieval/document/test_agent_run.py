"""End-to-end runs of ``LegalDocumentRetrievalAgent.run`` through ``create_agent``.

The scripted model ignores ``tool_choice`` like ``ChatOllama``, so it can finish
with plain text and no ``SelectedEvidenceIds`` — which used to crash with
``'NoneType' object has no attribute 'document_ids'``.
"""

from __future__ import annotations

import unittest

from vnlegalagent.contracts import DocumentRetrievalAction, DocumentRetrievalRequest
from vnlegalagent.retrieval.document.agent import LegalDocumentRetrievalAgent
from vnlegalagent.retrieval.document.tools import DOCUMENT_TOOL_NAMES

from tests.unit.retrieval.fakes import (
    FakeDocumentStore,
    FakeEmbeddingProvider,
    FakeSemanticStore,
    ScriptedChatModel,
    load_chunks,
    load_documents,
)


def call(name: str, **args) -> dict:
    return {"tool_calls": [{"name": name, "args": args}]}


class DocumentAgentRunTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.documents = load_documents()
        self.chunks = load_chunks()
        self.store = FakeDocumentStore(documents=self.documents, chunks=self.chunks)

    def agent(self, script: list[dict]) -> tuple[LegalDocumentRetrievalAgent, ScriptedChatModel]:
        model = ScriptedChatModel(script=script)
        return LegalDocumentRetrievalAgent(model, self.store), model

    def chunk_request(self, chunk_ids: list[str]) -> DocumentRetrievalRequest:
        return DocumentRetrievalRequest(
            action=DocumentRetrievalAction.GET_CHUNKS_BY_IDS, chunk_ids=chunk_ids
        )

    async def test_text_answer_without_structured_output_does_not_crash(self) -> None:
        wanted = [c.chunk_id for c in self.chunks[:3]]
        agent, model = self.agent(
            [call("get_chunks_by_ids", chunk_ids=wanted), {"content": "Đã tìm thấy."}]
        )
        evidence = await agent.run(self.chunk_request(wanted))

        self.assertEqual([c.chunk_id for c in evidence.document_chunks], wanted)
        by_id = {c.chunk_id: c for c in self.chunks}
        for chunk in evidence.document_chunks:
            self.assertEqual(chunk.content_text, by_id[chunk.chunk_id].content_text)
        self.assertIn("any", model.tool_choices)

    async def test_no_tool_call_runs_the_requested_action_deterministically(self) -> None:
        document = self.documents[0]
        agent, _ = self.agent([{"content": "Không cần tra cứu."}])
        evidence = await agent.run(
            DocumentRetrievalRequest(
                action=DocumentRetrievalAction.GET_DOCUMENTS_BY_IDS,
                document_ids=[document.id],
            )
        )
        self.assertEqual([d.id for d in evidence.documents], [document.id])
        self.assertEqual(self.store.call_names, ["get_documents_by_ids"])

    async def test_tool_returning_nothing_is_not_rerun(self) -> None:
        agent, _ = self.agent(
            [call("get_chunks_by_ids", chunk_ids=["không-tồn-tại"]), {"content": "Không có."}]
        )
        evidence = await agent.run(self.chunk_request(["không-tồn-tại"]))

        self.assertEqual(evidence.document_chunks, [])
        self.assertEqual(self.store.call_names, ["get_chunks_by_ids"])

    async def test_structured_selection_keeps_only_ids_a_tool_returned(self) -> None:
        document = next(d for d in self.documents if d.so_ky_hieu)
        agent, _ = self.agent(
            [
                call("find_documents", so_ky_hieu=document.so_ky_hieu),
                call(
                    "SelectedEvidenceIds",
                    document_ids=[document.id, "văn-bản-bịa"],
                    chunk_ids=["chunk-bịa"],
                ),
            ]
        )
        evidence = await agent.run(
            DocumentRetrievalRequest(
                action=DocumentRetrievalAction.FIND_DOCUMENTS,
                so_ky_hieu=document.so_ky_hieu,
            )
        )
        self.assertEqual([d.id for d in evidence.documents], [document.id])
        self.assertEqual(evidence.document_chunks, [])

    async def test_structured_selection_order_is_honoured(self) -> None:
        fetched = [c.chunk_id for c in self.chunks[:4]]
        chosen = [fetched[3], fetched[0]]
        agent, _ = self.agent(
            [
                call("get_chunks_by_ids", chunk_ids=fetched),
                call("SelectedEvidenceIds", chunk_ids=chosen),
            ]
        )
        evidence = await agent.run(self.chunk_request(fetched))
        self.assertEqual([c.chunk_id for c in evidence.document_chunks], chosen)

    async def test_tool_outside_the_allow_list_is_refused(self) -> None:
        embedder, semantic_store = FakeEmbeddingProvider(), FakeSemanticStore()
        wanted = [self.chunks[0].chunk_id]
        agent, model = self.agent(
            [
                call("semantic_search", query="xử phạt"),
                call("get_chunks_by_ids", chunk_ids=wanted),
                {"content": "xong"},
            ]
        )
        evidence = await agent.run(self.chunk_request(wanted))

        self.assertNotIn("semantic_search", model.bound_tool_names)
        self.assertTrue(DOCUMENT_TOOL_NAMES <= set(model.bound_tool_names))
        self.assertEqual(embedder.calls, [])
        self.assertEqual(semantic_store.calls, [])
        self.assertEqual([c.chunk_id for c in evidence.document_chunks], wanted)
        # The refusal is reported back to the model as a tool error.
        refusal = [
            m for m in model.calls[1]
            if getattr(m, "type", "") == "tool" and "semantic_search" in str(m.content)
        ]
        self.assertTrue(refusal)


if __name__ == "__main__":
    unittest.main()
