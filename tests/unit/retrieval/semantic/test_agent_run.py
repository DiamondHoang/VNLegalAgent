"""End-to-end runs of ``SemanticRetrievalAgent.run`` through ``create_agent``.

The scripted model ignores ``tool_choice`` the way ``ChatOllama`` does, so it
can end a run with plain text and no structured output — the situation that
used to crash with ``'NoneType' object has no attribute 'matches'``.
"""

from __future__ import annotations

import unittest

from vnlegalagent.contracts import SemanticCandidate, SemanticRetrievalRequest
from vnlegalagent.retrieval.semantic.agent import SemanticRetrievalAgent

from tests.unit.retrieval.fakes import (
    FakeEmbeddingProvider,
    FakeSemanticStore,
    ScriptedChatModel,
    load_chunks,
)

QUERY = "Người điều khiển xe gây tai nạn giao thông thì bị xử phạt"


def candidates_from_fixture(scores: list[float]) -> list[SemanticCandidate]:
    """Candidates over real chunk and document IDs, in store order."""
    chunks = load_chunks()[: len(scores)]
    return [
        SemanticCandidate(
            rank=position,
            qdrant_id=chunk.qdrant_id,
            chunk_id=chunk.chunk_id,
            doc_id=chunk.doc_id,
            score=score,
        )
        for position, (chunk, score) in enumerate(zip(chunks, scores), start=1)
    ]


def search_call(**args) -> dict:
    return {"tool_calls": [{"name": "semantic_search", "args": {"query": QUERY, **args}}]}


def structured_call(matches: list[dict]) -> dict:
    return {"tool_calls": [{"name": "SemanticCandidates", "args": {"matches": matches}}]}


class SemanticAgentRunTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.candidates = candidates_from_fixture([0.91, 0.73, 0.55])
        self.store = FakeSemanticStore(candidates=self.candidates)
        self.embedder = FakeEmbeddingProvider()

    def agent(self, script: list[dict]) -> tuple[SemanticRetrievalAgent, ScriptedChatModel]:
        model = ScriptedChatModel(script=script)
        return SemanticRetrievalAgent(model, self.embedder, self.store), model

    async def test_text_answer_without_structured_output_does_not_crash(self) -> None:
        # Regression: search, then answer in prose instead of calling the
        # structured output tool. This is what gemma via Ollama did.
        agent, model = self.agent([search_call(), {"content": "Đây là kết quả."}])
        result = await agent.run(SemanticRetrievalRequest(query=QUERY, top_k=10))

        self.assertEqual(
            [m.chunk_id for m in result.matches],
            [c.chunk_id for c in self.candidates],
        )
        self.assertEqual([m.rank for m in result.matches], [1, 2, 3])
        # create_agent did ask to force a tool call; the model ignored it.
        self.assertIn("any", model.tool_choices)

    async def test_no_tool_call_at_all_falls_back_to_deterministic_search(self) -> None:
        agent, _ = self.agent([{"content": "Tôi không cần tra cứu."}])
        result = await agent.run(SemanticRetrievalRequest(query=QUERY, top_k=2))

        self.assertEqual(self.embedder.calls, [QUERY])
        self.assertEqual(
            [m.chunk_id for m in result.matches],
            [c.chunk_id for c in self.candidates[:2]],
        )

    async def test_forged_chunk_and_inflated_score_are_ignored(self) -> None:
        real = self.candidates[2]
        forged = {
            "rank": 1, "qdrant_id": "x", "chunk_id": "bịa-ra",
            "doc_id": real.doc_id, "score": 0.99,
        }
        inflated = real.model_dump() | {"score": 0.999, "rank": 1}
        agent, _ = self.agent([search_call(), structured_call([forged, inflated])])
        result = await agent.run(SemanticRetrievalRequest(query=QUERY))

        self.assertEqual([m.chunk_id for m in result.matches], [real.chunk_id])
        self.assertEqual(result.matches[0].score, real.score)

    async def test_selection_is_a_subset_ranked_by_store_score(self) -> None:
        low, high = self.candidates[2], self.candidates[0]
        selected = [low.model_dump(), high.model_dump()]
        agent, _ = self.agent([search_call(), structured_call(selected)])
        result = await agent.run(SemanticRetrievalRequest(query=QUERY))

        self.assertEqual([m.chunk_id for m in result.matches], [high.chunk_id, low.chunk_id])
        self.assertEqual([m.rank for m in result.matches], [1, 2])

    async def test_selection_of_only_unseen_ids_keeps_what_the_tool_returned(self) -> None:
        forged = {
            "rank": 1, "qdrant_id": "x", "chunk_id": "bịa-ra",
            "doc_id": "bịa-ra", "score": 0.99,
        }
        agent, _ = self.agent([search_call(), structured_call([forged])])
        result = await agent.run(SemanticRetrievalRequest(query=QUERY))

        self.assertEqual(
            [m.chunk_id for m in result.matches],
            [c.chunk_id for c in self.candidates],
        )

    async def test_request_scope_is_enforced_when_the_model_drops_doc_ids(self) -> None:
        scope = self.candidates[1].doc_id
        in_scope = [c.chunk_id for c in self.candidates if c.doc_id == scope]
        agent, _ = self.agent([search_call(), {"content": "xong"}])  # no doc_ids passed
        result = await agent.run(
            SemanticRetrievalRequest(query=QUERY, doc_ids=[scope])
        )
        self.assertEqual([m.chunk_id for m in result.matches], in_scope)

    async def test_empty_doc_ids_returns_nothing_without_calling_the_model(self) -> None:
        agent, model = self.agent([search_call()])
        result = await agent.run(SemanticRetrievalRequest(query=QUERY, doc_ids=[]))

        self.assertEqual(result.matches, [])
        self.assertEqual(model.calls, [])
        self.assertEqual(self.store.calls, [])

    async def test_request_top_k_and_min_score_cap_the_result(self) -> None:
        agent, _ = self.agent([search_call(), {"content": "xong"}])
        result = await agent.run(
            SemanticRetrievalRequest(query=QUERY, top_k=1, min_score=0.5)
        )
        self.assertEqual([m.chunk_id for m in result.matches], [self.candidates[0].chunk_id])

    async def test_several_searches_keep_the_best_score_per_chunk(self) -> None:
        agent, _ = self.agent(
            [search_call(), search_call(query="xử phạt vi phạm giao thông"),
             {"content": "xong"}]
        )
        result = await agent.run(SemanticRetrievalRequest(query=QUERY))

        chunk_ids = [m.chunk_id for m in result.matches]
        self.assertEqual(len(chunk_ids), len(set(chunk_ids)))
        self.assertEqual(chunk_ids, [c.chunk_id for c in self.candidates])


if __name__ == "__main__":
    unittest.main()
