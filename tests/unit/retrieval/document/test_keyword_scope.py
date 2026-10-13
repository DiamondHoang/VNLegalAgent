"""Keyword search is always scoped to doc_id, and bounded.

docs/TASKS.md requires both explicitly: the search must be restricted to the
affecting documents, and must not return chunks that merely happen to cite the
same document number from somewhere else in the corpus.
"""

from __future__ import annotations

import unittest

from vnlegalagent.contracts import DocumentRetrievalAction, DocumentRetrievalRequest
from vnlegalagent.infrastructure.postgres import queries
from vnlegalagent.infrastructure.postgres.document_store import (
    MAX_IDENTIFIERS,
    PostgresDocumentStore,
)
from vnlegalagent.infrastructure.postgres.errors import TooManyIdentifiers
from vnlegalagent.retrieval.document.service import retrieve_documents

from tests.unit.retrieval.fakes import FakeDocumentStore, load_chunks, load_documents


class RecordingPool:
    """Capture the statement and parameters without touching a database."""

    def __init__(self) -> None:
        self.statements: list[str] = []
        self.params: list[tuple] = []

    def acquire(self):
        pool = self

        class _Ctx:
            async def __aenter__(self):
                return _Conn(pool)

            async def __aexit__(self, *exc):
                return False

        return _Ctx()


class _Conn:
    def __init__(self, pool: RecordingPool) -> None:
        self._pool = pool

    async def fetch(self, statement: str, *params):
        self._pool.statements.append(statement)
        self._pool.params.append(params)
        return []


class KeywordScopeTests(unittest.IsolatedAsyncioTestCase):
    async def test_statement_always_filters_by_doc_id(self) -> None:
        pool = RecordingPool()
        store = PostgresDocumentStore(pool)
        await store.search_chunks_by_document_keyword(
            ["doc-b"], keyword="38/2025/TT-BCT"
        )

        statement = pool.statements[0]
        self.assertIn("doc_id = ANY($1::text[])", statement)
        # `ILIKE ANY(array) ESCAPE c` is not valid SQL: this statement
        # raised a syntax error at run time and had never once worked -
        # no unit test caught it because they all run against the fake,
        # and the integration tests were skipped by default. Pin both
        # halves of the EXISTS/unnest rewrite that carries ESCAPE legally.
        self.assertIn("unnest($2::text[])", statement)
        self.assertIn("content_text ILIKE pattern ESCAPE", statement)
        self.assertEqual(pool.params[0][0], ["doc-b"])
        self.assertEqual(pool.params[0][1], ["%38/2025/TT-BCT%"])

    async def test_sql_constant_never_omits_the_scope(self) -> None:
        # Guards against a future edit that makes the scope conditional.
        self.assertIn(
            "doc_id = ANY($1::text[])", queries.SEARCH_CHUNKS_BY_DOCUMENT_KEYWORD
        )

    async def test_sql_constant_is_parseable_shape_not_ilike_any(self) -> None:
        # The exact shape that was broken, named so it cannot come back.
        self.assertNotIn(
            "ILIKE ANY(", queries.SEARCH_CHUNKS_BY_DOCUMENT_KEYWORD
        )

    async def test_empty_document_ids_runs_no_query(self) -> None:
        pool = RecordingPool()
        store = PostgresDocumentStore(pool)
        result = await store.search_chunks_by_document_keyword([], keyword="x")

        self.assertEqual(result, [])
        self.assertEqual(pool.statements, [])

    async def test_unusable_keyword_runs_no_query(self) -> None:
        pool = RecordingPool()
        store = PostgresDocumentStore(pool)
        result = await store.search_chunks_by_document_keyword(["doc-b"], keyword="'")

        self.assertEqual(result, [])
        self.assertEqual(pool.statements, [])

    async def test_identifier_list_is_bounded(self) -> None:
        store = PostgresDocumentStore(RecordingPool())
        with self.assertRaises(TooManyIdentifiers):
            await store.search_chunks_by_document_keyword(
                [f"doc-{i}" for i in range(MAX_IDENTIFIERS + 1)], keyword="x"
            )

    async def test_same_bound_applies_to_every_id_action(self) -> None:
        store = PostgresDocumentStore(RecordingPool())
        too_many = [f"doc-{i}" for i in range(MAX_IDENTIFIERS + 1)]
        with self.assertRaises(TooManyIdentifiers):
            await store.get_documents_by_ids(too_many)
        with self.assertRaises(TooManyIdentifiers):
            await store.get_chunks_by_ids(too_many)


class KeywordCrossDocumentTests(unittest.IsolatedAsyncioTestCase):
    """A number cited in the wrong document must not come back."""

    async def test_matches_outside_the_scope_are_excluded(self) -> None:
        chunks = load_chunks()
        documents = load_documents()
        store = FakeDocumentStore(documents=documents, chunks=chunks)

        # Pick a number that really appears in some chunk, then search for it
        # while scoping to a *different* document.
        needle = "15/2026/TT-BCT"
        holders = {
            chunk.doc_id
            for chunk in chunks
            if needle.casefold() in chunk.content_text.casefold()
        }
        self.assertTrue(holders, "fixture must contain the cited number")
        other = next(
            chunk.doc_id for chunk in chunks if chunk.doc_id not in holders
        )

        request = DocumentRetrievalRequest(
            action=DocumentRetrievalAction.SEARCH_CHUNKS_BY_DOCUMENT_KEYWORD,
            document_ids=[other],
            affected_document_id="whatever",
            keyword=needle,
        )
        evidence = await retrieve_documents(request, store)
        self.assertEqual(evidence.document_chunks, [])

    async def test_matches_inside_the_scope_are_returned(self) -> None:
        chunks = load_chunks()
        store = FakeDocumentStore(documents=load_documents(), chunks=chunks)

        needle = "15/2026/TT-BCT"
        holder = next(
            chunk.doc_id
            for chunk in chunks
            if needle.casefold() in chunk.content_text.casefold()
        )
        request = DocumentRetrievalRequest(
            action=DocumentRetrievalAction.SEARCH_CHUNKS_BY_DOCUMENT_KEYWORD,
            document_ids=[holder],
            affected_document_id="whatever",
            keyword=needle,
        )
        evidence = await retrieve_documents(request, store)

        self.assertTrue(evidence.document_chunks)
        self.assertTrue(
            all(c.doc_id == holder for c in evidence.document_chunks)
        )


if __name__ == "__main__":
    unittest.main()
