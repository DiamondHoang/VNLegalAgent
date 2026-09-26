"""None, [] and a populated list mean three different things."""

from __future__ import annotations

import unittest

from vnlegalagent.contracts import SemanticCandidate, SemanticRetrievalRequest
from vnlegalagent.infrastructure.qdrant.filters import (
    build_doc_id_filter,
    should_short_circuit,
)
from vnlegalagent.retrieval.semantic.service import retrieve_semantic_candidates

from tests.unit.retrieval.fakes import (
    FakeEmbeddingProvider,
    FakeSemanticStore,
    load_chunks,
)


class DocIdSemanticsTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.embedder = FakeEmbeddingProvider()
        chunks = load_chunks()[:4]
        self.candidates = [
            SemanticCandidate(
                rank=position,
                qdrant_id=chunk.qdrant_id,
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                score=0.9 - position * 0.1,
            )
            for position, chunk in enumerate(chunks, start=1)
        ]
        self.store = FakeSemanticStore(candidates=self.candidates)

    async def test_none_means_search_everything(self) -> None:
        result = await retrieve_semantic_candidates(
            SemanticRetrievalRequest(query="x", doc_ids=None), self.embedder, self.store
        )
        self.assertEqual(len(result.matches), len(self.candidates))
        self.assertIsNone(self.store.calls[0].kwargs["doc_ids"])

    async def test_empty_list_means_nothing_matches(self) -> None:
        # The opposite reading — "no filter" — would silently widen a search
        # the caller deliberately narrowed.
        result = await retrieve_semantic_candidates(
            SemanticRetrievalRequest(query="x", doc_ids=[]), self.embedder, self.store
        )
        self.assertEqual(result.matches, [])

    async def test_empty_list_skips_the_round_trip(self) -> None:
        await retrieve_semantic_candidates(
            SemanticRetrievalRequest(query="x", doc_ids=[]), self.embedder, self.store
        )
        self.assertEqual(self.store.calls, [])
        self.assertEqual(self.embedder.calls, [])

    async def test_populated_list_restricts_results(self) -> None:
        target = self.candidates[0].doc_id
        result = await retrieve_semantic_candidates(
            SemanticRetrievalRequest(query="x", doc_ids=[target]),
            self.embedder,
            self.store,
        )
        self.assertTrue(result.matches)
        self.assertTrue(all(m.doc_id == target for m in result.matches))
        self.assertEqual(self.store.calls[0].kwargs["doc_ids"], [target])


class FilterBuilderTests(unittest.TestCase):
    def test_short_circuit_only_for_the_empty_list(self) -> None:
        self.assertTrue(should_short_circuit([]))
        self.assertFalse(should_short_circuit(None))
        self.assertFalse(should_short_circuit(["a"]))

    def test_no_filter_object_when_nothing_to_filter(self) -> None:
        self.assertIsNone(build_doc_id_filter(None))
        self.assertIsNone(build_doc_id_filter([]))

    def test_filter_targets_the_indexed_payload_field(self) -> None:
        built = build_doc_id_filter(["doc-a", "doc-b"])
        self.assertIsNotNone(built)
        condition = built.must[0]
        self.assertEqual(condition.key, "doc_id")
        self.assertEqual(condition.match.any, ["doc-a", "doc-b"])


if __name__ == "__main__":
    unittest.main()
