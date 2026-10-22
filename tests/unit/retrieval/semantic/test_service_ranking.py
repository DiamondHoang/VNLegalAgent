"""Ranking, threshold and top_k clamping in the semantic lane."""

from __future__ import annotations

import unittest

from vnlegalagent.contracts import SemanticCandidate, SemanticRetrievalRequest
from vnlegalagent.infrastructure.qdrant.semantic_store import MAX_TOP_K
from vnlegalagent.retrieval.semantic.service import (
    chunk_ids_in_rank_order,
    retrieve_semantic_candidates,
)

from tests.unit.retrieval.fakes import (
    FakeEmbeddingProvider,
    FakeSemanticStore,
    load_chunks,
)


def candidates_from_fixture(scores: list[float]) -> list[SemanticCandidate]:
    """Build candidates over real chunk and document IDs."""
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


class RankingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.embedder = FakeEmbeddingProvider()

    async def test_rank_is_contiguous_from_one_and_score_descending(self) -> None:
        store = FakeSemanticStore(
            candidates=candidates_from_fixture([0.91, 0.73, 0.55, 0.42])
        )
        result = await retrieve_semantic_candidates(
            SemanticRetrievalRequest(query="quy định về xử phạt", top_k=10),
            self.embedder,
            store,
        )
        self.assertEqual([m.rank for m in result.matches], [1, 2, 3, 4])
        scores = [m.score for m in result.matches]
        self.assertEqual(scores, sorted(scores, reverse=True))

    async def test_out_of_order_store_results_are_reranked(self) -> None:
        # Rank is recomputed rather than trusted; a backend that returns an
        # unsorted list must not corrupt the fetch order downstream.
        store = FakeSemanticStore(
            candidates=candidates_from_fixture([0.40, 0.95, 0.60])
        )
        result = await retrieve_semantic_candidates(
            SemanticRetrievalRequest(query="x", top_k=10), self.embedder, store
        )
        self.assertEqual([m.rank for m in result.matches], [1, 2, 3])
        self.assertAlmostEqual(result.matches[0].score, 0.95)

    async def test_min_score_filters(self) -> None:
        store = FakeSemanticStore(
            candidates=candidates_from_fixture([0.9, 0.5, 0.2])
        )
        result = await retrieve_semantic_candidates(
            SemanticRetrievalRequest(query="x", min_score=0.5), self.embedder, store
        )
        self.assertEqual(len(result.matches), 2)
        self.assertTrue(all(m.score >= 0.5 for m in result.matches))

    async def test_threshold_is_pushed_down_to_the_store(self) -> None:
        store = FakeSemanticStore(candidates=candidates_from_fixture([0.9]))
        await retrieve_semantic_candidates(
            SemanticRetrievalRequest(query="x", min_score=0.7), self.embedder, store
        )
        self.assertEqual(store.calls[0].kwargs["min_score"], 0.7)

    async def test_top_k_is_clamped_to_the_maximum(self) -> None:
        store = FakeSemanticStore(candidates=candidates_from_fixture([0.9] * 3))
        await retrieve_semantic_candidates(
            SemanticRetrievalRequest(query="x", top_k=10_000), self.embedder, store
        )
        self.assertEqual(store.calls[0].kwargs["top_k"], MAX_TOP_K)

    async def test_result_is_truncated_to_top_k(self) -> None:
        store = FakeSemanticStore(
            candidates=candidates_from_fixture([0.9, 0.8, 0.7, 0.6, 0.5])
        )
        result = await retrieve_semantic_candidates(
            SemanticRetrievalRequest(query="x", top_k=2), self.embedder, store
        )
        self.assertEqual(len(result.matches), 2)

    async def test_query_vector_has_the_indexed_dimensionality(self) -> None:
        store = FakeSemanticStore(candidates=[])
        await retrieve_semantic_candidates(
            SemanticRetrievalRequest(query="x"), self.embedder, store
        )
        self.assertEqual(store.calls[0].kwargs["dimensions"], 1024)

    async def test_dimension_mismatch_is_refused(self) -> None:
        broken = FakeEmbeddingProvider(dimensions=768)
        broken.dimensions = 1024  # claims 1024 but returns 768
        broken_vector = FakeEmbeddingProvider(dimensions=768)

        class Mismatched:
            dimensions = 1024

            async def embed_query(self, text: str) -> list[float]:
                return await broken_vector.embed_query(text)

        with self.assertRaises(ValueError):
            await retrieve_semantic_candidates(
                SemanticRetrievalRequest(query="x"),
                Mismatched(),
                FakeSemanticStore(),
            )

    async def test_empty_query_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            await retrieve_semantic_candidates(
                SemanticRetrievalRequest(query="   "),
                self.embedder,
                FakeSemanticStore(),
            )

    async def test_chunk_ids_hand_off_in_rank_order(self) -> None:
        store = FakeSemanticStore(
            candidates=candidates_from_fixture([0.40, 0.95, 0.60])
        )
        result = await retrieve_semantic_candidates(
            SemanticRetrievalRequest(query="x"), self.embedder, store
        )
        ordered = chunk_ids_in_rank_order(result)
        self.assertEqual(ordered, [m.chunk_id for m in result.matches])
        self.assertEqual(len(ordered), len(set(ordered)))


if __name__ == "__main__":
    unittest.main()
