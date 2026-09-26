"""jsonpath hierarchy filtering against the real jsonb column.

The compiler is unit-tested as a pure function; this checks that PostgreSQL
agrees — in particular that a single label predicate matches both the
chapter-rooted documents (369.588 chunks) and the article-rooted ones
(239.265 chunks).
"""

from __future__ import annotations

import unittest

from vnlegalagent.infrastructure.postgres.connection import create_connection_pool
from vnlegalagent.infrastructure.postgres.document_store import PostgresDocumentStore
from vnlegalagent.infrastructure.postgres.hierarchy import compile_hierarchy

from tests.integration.support import integration, postgres_settings
from tests.unit.retrieval.fakes import load_fixture


def _root_key(hierarchy_path: dict) -> str | None:
    return next(iter(hierarchy_path), None) if hierarchy_path else None


@integration
class HierarchyFilterIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.pool = await create_connection_pool(postgres_settings())
        self.store = PostgresDocumentStore(self.pool)
        self.rows = load_fixture("member_a_chunks.json")

    async def asyncTearDown(self) -> None:
        await self.pool.close()

    def _document_with_root(self, root: str) -> str:
        return next(
            row["doc_id"] for row in self.rows if _root_key(row["hierarchy_path"]) == root
        )

    async def test_label_matches_under_a_chapter(self) -> None:
        doc_id = self._document_with_root("chương")
        label = next(
            row["hierarchy_path"]["chương"]["nhãn"]
            for row in self.rows
            if row["doc_id"] == doc_id and _root_key(row["hierarchy_path"]) == "chương"
        )
        found = await self.store.get_chunks_by_document(
            [doc_id], hierarchy=compile_hierarchy(chuong=label), limit=500
        )
        self.assertTrue(found)
        self.assertTrue(all(c.doc_id == doc_id for c in found))

    async def test_same_expression_matches_an_article_rooted_document(self) -> None:
        # This is the case a single `@>` containment expression would miss.
        doc_id = self._document_with_root("điều")
        label = next(
            row["hierarchy_path"]["điều"]["nhãn"]
            for row in self.rows
            if row["doc_id"] == doc_id and _root_key(row["hierarchy_path"]) == "điều"
        )
        found = await self.store.get_chunks_by_document(
            [doc_id], hierarchy=compile_hierarchy(dieu=label), limit=500
        )
        self.assertTrue(
            found,
            "a recursive jsonpath must match an article that has no chapter above it",
        )

    async def test_empty_hierarchy_predicate_selects_only_preamble(self) -> None:
        doc_id = next(
            row["doc_id"] for row in self.rows if not row["hierarchy_path"]
        )
        found = await self.store.get_chunks_by_document(
            [doc_id], hierarchy=compile_hierarchy(no_hierarchy=True), limit=500
        )
        self.assertTrue(found)
        self.assertTrue(all(c.hierarchy_path == {} for c in found))

    async def test_placeholders_stay_aligned_with_no_hierarchy_filter(self) -> None:
        # The empty-path predicate consumes no bind parameter; if the compiler
        # advanced the index for it anyway, LIMIT/OFFSET would bind wrongly and
        # this query would fail outright.
        doc_id = next(
            row["doc_id"] for row in self.rows if not row["hierarchy_path"]
        )
        page = await self.store.get_chunks_by_document(
            [doc_id],
            hierarchy=compile_hierarchy(no_hierarchy=True),
            limit=2,
            offset=0,
        )
        self.assertLessEqual(len(page), 2)

    async def test_unmatched_label_returns_empty_not_everything(self) -> None:
        doc_id = self.rows[0]["doc_id"]
        found = await self.store.get_chunks_by_document(
            [doc_id], hierarchy=compile_hierarchy(dieu="Điều 99999"), limit=500
        )
        self.assertEqual(found, [])

    async def test_multiple_levels_narrow_the_result(self) -> None:
        doc_id = self._document_with_root("chương")
        nested = next(
            row
            for row in self.rows
            if row["doc_id"] == doc_id
            and _root_key(row["hierarchy_path"]) == "chương"
            and "điều" in row["hierarchy_path"]["chương"]
        )
        chuong = nested["hierarchy_path"]["chương"]["nhãn"]
        dieu = nested["hierarchy_path"]["chương"]["điều"]["nhãn"]

        broad = await self.store.get_chunks_by_document(
            [doc_id], hierarchy=compile_hierarchy(chuong=chuong), limit=500
        )
        narrow = await self.store.get_chunks_by_document(
            [doc_id], hierarchy=compile_hierarchy(chuong=chuong, dieu=dieu), limit=500
        )
        self.assertLessEqual(len(narrow), len(broad))
        self.assertTrue(narrow)


if __name__ == "__main__":
    unittest.main()
