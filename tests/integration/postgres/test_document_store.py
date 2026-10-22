"""PostgresDocumentStore against the real database."""

from __future__ import annotations

import unittest

from vnlegalagent.contracts import DocumentChunk, DocumentMetadata
from vnlegalagent.infrastructure.postgres import queries
from vnlegalagent.infrastructure.postgres.connection import create_connection_pool
from vnlegalagent.infrastructure.postgres.document_store import PostgresDocumentStore
from vnlegalagent.infrastructure.postgres.hierarchy import compile_hierarchy
from vnlegalagent.ports import DocumentStore

from tests.integration.support import (
    EXPECTED_CHUNKS,
    EXPECTED_DOCUMENTS,
    EXPECTED_DOCUMENTS_WITHOUT_RELATIONSHIP,
    EXPECTED_DOCUMENTS_WITH_RELATIONSHIP,
    integration,
    postgres_settings,
)
from tests.unit.retrieval.fakes import load_documents, load_fixture


@integration
class DocumentStoreIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.pool = await create_connection_pool(postgres_settings())
        self.store = PostgresDocumentStore(self.pool)

    async def asyncTearDown(self) -> None:
        await self.pool.close()

    async def test_adapter_satisfies_the_port(self) -> None:
        self.assertIsInstance(self.store, DocumentStore)

    async def test_dataset_counts_match_the_loaded_snapshot(self) -> None:
        async with self.pool.acquire() as connection:
            documents = await connection.fetchval(queries.COUNT_DOCUMENTS)
            chunks = await connection.fetchval(queries.COUNT_CHUNKS)
        self.assertEqual(documents, EXPECTED_DOCUMENTS)
        self.assertEqual(
            chunks,
            EXPECTED_CHUNKS,
            "chunk count differs from the 2026-09-24 snapshot — someone reran "
            "processing/chunk_documents.py, so every chunk_id and qdrant_id "
            "has changed and the fixtures must be re-extracted",
        )

    async def test_has_relationship_matches_the_current_sql_definition(self) -> None:
        # 02-load-documents.sql now flags a document appearing at EITHER end of
        # ANY edge. Both sides are asserted: checking only the true count would
        # still pass if a future edit flagged all 11.337.
        async with self.pool.acquire() as connection:
            flagged = await connection.fetchval(
                queries.COUNT_DOCUMENTS_WITH_RELATIONSHIP
            )
            total = await connection.fetchval(queries.COUNT_DOCUMENTS)
        self.assertEqual(flagged, EXPECTED_DOCUMENTS_WITH_RELATIONSHIP)
        self.assertEqual(
            total - flagged, EXPECTED_DOCUMENTS_WITHOUT_RELATIONSHIP
        )

    async def test_find_documents_returns_every_duplicate(self) -> None:
        fixture = load_documents()
        target = next(d for d in fixture if d.so_ky_hieu)
        found = await self.store.find_documents(so_ky_hieu=target.so_ky_hieu)
        self.assertTrue(found)
        self.assertIn(target.id, [d.id for d in found])
        self.assertTrue(all(isinstance(d, DocumentMetadata) for d in found))

    async def test_get_documents_by_ids_preserves_order(self) -> None:
        ids = [d.id for d in load_documents()[:5]]
        found = await self.store.get_documents_by_ids(ids)
        self.assertEqual([d.id for d in found], [i for i in ids if i in {x.id for x in found}])

    async def test_missing_ids_are_skipped_not_fatal(self) -> None:
        real = load_documents()[0].id
        found = await self.store.get_documents_by_ids([real, "no-such-document-id"])
        self.assertEqual([d.id for d in found], [real])

    async def test_get_chunks_by_ids_preserves_rank_order(self) -> None:
        rows = load_fixture("member_a_chunks.json")
        ordered = [rows[4]["chunk_id"], rows[0]["chunk_id"], rows[2]["chunk_id"]]
        found = await self.store.get_chunks_by_ids(ordered)
        self.assertEqual([c.chunk_id for c in found], ordered)
        self.assertTrue(all(isinstance(c, DocumentChunk) for c in found))

    async def test_chunk_text_matches_the_fixture_exactly(self) -> None:
        rows = [
            row
            for row in load_fixture("member_a_chunks.json")
            if "_truncated_from_chars" not in row
        ][:10]
        found = await self.store.get_chunks_by_ids([r["chunk_id"] for r in rows])
        by_id = {c.chunk_id: c for c in found}
        for row in rows:
            with self.subTest(chunk=row["chunk_id"]):
                self.assertEqual(
                    by_id[row["chunk_id"]].content_text, row["content_text"]
                )
                self.assertEqual(by_id[row["chunk_id"]].qdrant_id, row["qdrant_id"])

    async def test_pagination_is_stable_and_non_overlapping(self) -> None:
        doc_id = load_fixture("member_a_chunks.json")[0]["doc_id"]
        first = await self.store.get_chunks_by_document([doc_id], limit=5, offset=0)
        second = await self.store.get_chunks_by_document([doc_id], limit=5, offset=5)
        self.assertEqual(
            set(c.chunk_id for c in first) & set(c.chunk_id for c in second), set()
        )

    async def test_document_without_chunks_returns_empty(self) -> None:
        found = await self.store.get_chunks_by_document(["hhtquyetdinh_466"])
        self.assertEqual(found, [])

    async def test_empty_hierarchy_chunks_are_reachable(self) -> None:
        # 62.982 preamble chunks have hierarchy_path = '{}'. Without an
        # explicit predicate they vanish from every filtered query.
        doc_id = next(
            row["doc_id"]
            for row in load_fixture("member_a_chunks.json")
            if not row["hierarchy_path"]
        )
        found = await self.store.get_chunks_by_document(
            [doc_id], hierarchy=compile_hierarchy(no_hierarchy=True)
        )
        self.assertTrue(found)
        self.assertTrue(all(c.hierarchy_path == {} for c in found))


if __name__ == "__main__":
    unittest.main()
