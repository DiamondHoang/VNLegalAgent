"""Query embeddings must land in the same space as the indexed corpus.

Re-embed a real chunk's own text and compare against the vector stored for it.
Stored vectors are float16, so exact equality is impossible, but quantisation
error is around 1e-4 — a cosine below 0.999 means the model, the prefix or the
normalisation differs from ``processing/embed_document_chunks.py``.

No other test catches that. Every similarity score would simply be wrong, and
nothing would raise.
"""

from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

from vnlegalagent.infrastructure.embedding.provider import (
    DEFAULT_MAX_LENGTH,
    DEFAULT_MODEL,
    EMBEDDING_DIMENSIONS,
    DocumentChunkEmbeddingProvider,
)

from tests.integration.support import integration

ROOT = Path(__file__).resolve().parents[3]
EMBEDDINGS = ROOT / "data" / "processed" / "document_chunk_embeddings.jsonl"

MIN_COSINE = 0.999
SAMPLE_SIZE = 3


def cosine(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    norm_left = math.sqrt(sum(a * a for a in left))
    norm_right = math.sqrt(sum(b * b for b in right))
    return dot / (norm_left * norm_right)


def _load_first_vectors(limit: int) -> dict[str, list[float]]:
    vectors: dict[str, list[float]] = {}
    with EMBEDDINGS.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            vectors[row["chunk_id"]] = row["embedding"]
            if len(vectors) >= limit:
                break
    return vectors


@integration
@unittest.skipUnless(
    EMBEDDINGS.is_file(), "requires data/processed/document_chunk_embeddings.jsonl"
)
class EmbeddingParityTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        from vnlegalagent.infrastructure.postgres.connection import (
            create_connection_pool,
        )
        from vnlegalagent.infrastructure.postgres.document_store import (
            PostgresDocumentStore,
        )

        from tests.integration.support import postgres_settings

        self.pool = await create_connection_pool(postgres_settings())
        self.store = PostgresDocumentStore(self.pool)
        self.provider = DocumentChunkEmbeddingProvider()

    async def asyncTearDown(self) -> None:
        await self.pool.close()

    def test_settings_match_the_indexing_script(self) -> None:
        self.assertEqual(DEFAULT_MODEL, "BAAI/bge-m3")
        self.assertEqual(DEFAULT_MAX_LENGTH, 8192)
        self.assertEqual(EMBEDDING_DIMENSIONS, 1024)
        self.assertEqual(self.provider.dimensions, 1024)

    def test_stored_vectors_are_l2_normalised(self) -> None:
        vector = next(iter(_load_first_vectors(1).values()))
        norm = math.sqrt(sum(value * value for value in vector))
        self.assertAlmostEqual(norm, 1.0, places=3)

    async def test_reembedding_a_chunk_reproduces_its_vector(self) -> None:
        stored = _load_first_vectors(SAMPLE_SIZE)
        chunks = await self.store.get_chunks_by_ids(list(stored))
        self.assertTrue(chunks, "sampled chunk_ids are not in PostgreSQL")

        for chunk in chunks:
            with self.subTest(chunk=chunk.chunk_id):
                fresh = await self.provider.embed_query(chunk.content_text)
                similarity = cosine(fresh, stored[chunk.chunk_id])
                self.assertGreaterEqual(
                    similarity,
                    MIN_COSINE,
                    "query and corpus embeddings diverge — check the model "
                    "name, that no instruction prefix is added, and max_length",
                )

    async def test_query_vector_has_the_indexed_dimensionality(self) -> None:
        vector = await self.provider.embed_query("quy định về xử phạt hành chính")
        self.assertEqual(len(vector), EMBEDDING_DIMENSIONS)

    async def test_empty_query_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            await self.provider.embed_query("   ")


if __name__ == "__main__":
    unittest.main()
