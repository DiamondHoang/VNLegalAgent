"""QdrantSemanticStore against the real collection."""

from __future__ import annotations

import unittest

from vnlegalagent.infrastructure.embedding.provider import (
    DocumentChunkEmbeddingProvider,
)
from vnlegalagent.infrastructure.qdrant.client import create_qdrant_client
from vnlegalagent.infrastructure.qdrant.semantic_store import (
    MAX_CANDIDATE_DEPTH,
    QdrantSemanticStore,
)
from vnlegalagent.ports import SemanticStore

from tests.integration.support import integration, qdrant_settings


@integration
class SemanticStoreIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        settings = qdrant_settings()
        self.client = create_qdrant_client(settings)
        self.store = QdrantSemanticStore(self.client, settings.collection_name)
        self.embedder = DocumentChunkEmbeddingProvider()

    async def asyncTearDown(self) -> None:
        await self.client.close()

    async def test_adapter_satisfies_the_port(self) -> None:
        self.assertIsInstance(self.store, SemanticStore)

    async def test_search_returns_ranked_candidates(self) -> None:
        vector = await self.embedder.embed_query("quy định về xử phạt hành chính")
        result = await self.store.search(vector, top_k=5)

        self.assertTrue(result.matches)
        self.assertEqual([m.rank for m in result.matches], list(range(1, len(result.matches) + 1)))
        scores = [m.score for m in result.matches]
        self.assertEqual(scores, sorted(scores, reverse=True))

    async def test_payload_carries_only_pointers(self) -> None:
        vector = await self.embedder.embed_query("điều kiện hưởng chế độ hưu trí")
        result = await self.store.search(vector, top_k=3)
        for match in result.matches:
            self.assertTrue(match.chunk_id)
            self.assertTrue(match.doc_id)
            self.assertNotIn("content", match.model_dump_json())

    async def test_top_k_is_clamped(self) -> None:
        vector = await self.embedder.embed_query("thủ tục đăng ký kinh doanh")
        result = await self.store.search(vector, top_k=10_000)
        self.assertLessEqual(len(result.matches), MAX_CANDIDATE_DEPTH)

    async def test_threshold_removes_weak_matches(self) -> None:
        vector = await self.embedder.embed_query("thủ tục đăng ký kinh doanh")
        unfiltered = await self.store.search(vector, top_k=20)
        self.assertTrue(unfiltered.matches)
        cutoff = unfiltered.matches[0].score
        filtered = await self.store.search(vector, top_k=20, min_score=cutoff)
        self.assertLessEqual(len(filtered.matches), len(unfiltered.matches))
        self.assertTrue(all(m.score >= cutoff for m in filtered.matches))

    async def test_empty_doc_ids_returns_nothing_without_a_round_trip(self) -> None:
        result = await self.store.search([0.0] * 1024, doc_ids=[])
        self.assertEqual(result.matches, [])


if __name__ == "__main__":
    unittest.main()
