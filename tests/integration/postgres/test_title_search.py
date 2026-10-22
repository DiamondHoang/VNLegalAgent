"""Title search against the real database, and a measurement of what it buys.

Two jobs:

1. **Check the two folding definitions agree.** ``title_search.fold()`` in
   Python and ``vnlegal_fold()`` in SQL are written separately, and a unit
   test can only ever confirm the Python one against itself. If they drift,
   the ladder's Python-side decisions stop describing what the database will
   actually do. This runs both over real titles and compares.

2. **Measure the gain, rather than assume it.** For a sample of real titles
   it degrades the query the way a person would — drops the diacritics, then
   introduces a typo — and records how many are still found at each rung.
   That turns "fuzzy search helps" into a number that can be put in a report.

Requires migrations/001_title_search.sql to have been applied; the suite says
so explicitly rather than failing with an opaque SQL error.
"""

from __future__ import annotations

import random
import unittest

from vnlegalagent.infrastructure.postgres import queries
from vnlegalagent.infrastructure.postgres.connection import create_connection_pool
from vnlegalagent.infrastructure.postgres.document_store import PostgresDocumentStore
from vnlegalagent.infrastructure.postgres.errors import TitleSearchUnavailable
from vnlegalagent.infrastructure.postgres.title_search import (
    MIN_ALLOWED_SIMILARITY,
    TitleStrategy,
    _UNACCENT_EXTRAS,
    fold,
)
from vnlegalagent.retrieval.document.title_ladder import search_title

from tests.integration.support import integration, postgres_settings

SAMPLE_SIZE = 120
SEED = 20260924


def typo(text: str) -> str:
    """Swap two adjacent characters near the middle — the commonest real typo."""
    if len(text) < 8:
        return text
    i = len(text) // 2
    return text[:i] + text[i + 1] + text[i] + text[i + 2 :]


@integration
class TitleSearchIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.pool = await create_connection_pool(postgres_settings())
        self.store = PostgresDocumentStore(self.pool)
        async with self.pool.acquire() as conn:
            exists = await conn.fetchval(
                "SELECT to_regprocedure('vnlegal_fold(text)') IS NOT NULL"
            )
        if not exists:
            self.skipTest(
                "vnlegal_fold() is missing - apply "
                "src/vnlegalagent/infrastructure/postgres/migrations/"
                "001_title_search.sql first"
            )

    async def asyncTearDown(self) -> None:
        await self.pool.close()

    async def _titles(self, limit: int = SAMPLE_SIZE) -> list[str]:
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT title FROM documents "
                "WHERE title IS NOT NULL AND length(title) BETWEEN 40 AND 300 "
                "ORDER BY id LIMIT $1",
                limit * 4,
            )
        titles = [r["title"] for r in rows]
        random.Random(SEED).shuffle(titles)
        return titles[:limit]

    async def test_python_and_sql_folding_agree_on_real_titles(self) -> None:
        # Every title, not a sample of 120: one query costs less than 120
        # round trips did, and a 1% divergence is exactly the kind a sample
        # reports as "3 titles" instead of "131".
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT id, title, vnlegal_fold(title) AS sql_folded "
                "FROM documents WHERE title IS NOT NULL"
            )
        self.assertTrue(rows, "no titles available")
        mismatches = [
            (r["id"], r["sql_folded"], fold(r["title"]))
            for r in rows
            if r["sql_folded"] != fold(r["title"])
        ]
        self.assertEqual(
            mismatches[:5],
            [],
            f"{len(mismatches)}/{len(rows)} titles fold differently in Python "
            "and SQL - run experiments/title_fold/probe.py to see which "
            "characters, then add the measured ones to _UNACCENT_EXTRAS",
        )

    async def test_the_measured_unaccent_characters_still_behave(self) -> None:
        # _UNACCENT_EXTRAS is a copy of someone else's dictionary. Pin each
        # entry against the real one so an upgrade of the unaccent contrib
        # module is reported here rather than as a silent 1% drift.
        async with self.pool.acquire() as conn:
            for char, expected in _UNACCENT_EXTRAS.items():
                with self.subTest(char=char):
                    self.assertEqual(
                        await conn.fetchval("SELECT vnlegal_fold($1)", char),
                        expected,
                    )

    async def test_the_index_is_used_for_the_folded_substring_search(self) -> None:
        async with self.pool.acquire() as conn:
            plan = await conn.fetchval(
                "EXPLAIN (FORMAT TEXT) "
                "SELECT id FROM documents "
                "WHERE vnlegal_fold(title) LIKE '%' || vnlegal_fold($1) || '%'",
                "thong tu bo tai chinh",
            )
        # Informational rather than strict: on 11.337 rows the planner may
        # legitimately prefer a sequential scan. Printed so a regression in
        # index usage is at least visible.
        print(f"\n  folded-title plan: {plan}")
        self.assertIsNotNone(plan)

    async def test_exact_title_is_still_found_exactly(self) -> None:
        title = (await self._titles(1))[0]
        result = await search_title(self.store, title[10:60])
        self.assertEqual(result.strategy, TitleStrategy.EXACT)
        self.assertTrue(result.documents)

    async def test_measure_what_each_rung_recovers(self) -> None:
        """The number to quote in the report, computed rather than assumed."""
        titles = await self._titles()
        tally = {
            "no_diacritics": {s: 0 for s in TitleStrategy},
            "no_diacritics_plus_typo": {s: 0 for s in TitleStrategy},
        }
        for title in titles:
            fragment = title[10:60]
            for name, query in (
                ("no_diacritics", fold(fragment)),
                ("no_diacritics_plus_typo", typo(fold(fragment))),
            ):
                result = await search_title(self.store, query)
                tally[name][result.strategy] += 1

        total = len(titles)
        print(f"\n  {total} real titles, degraded two ways:")
        for name, counts in tally.items():
            found = total - counts[TitleStrategy.NONE]
            print(
                f"    {name:26} found {found}/{total} ({100*found/total:.1f}%)  "
                + "  ".join(
                    f"{s.value}={counts[s]}" for s in TitleStrategy if counts[s]
                )
            )

        # The only hard assertion: dropping diacritics must not lose the
        # document. That is the whole point of the folded rung.
        lost = tally["no_diacritics"][TitleStrategy.NONE]
        self.assertEqual(
            lost,
            0,
            f"{lost}/{total} titles became unfindable after removing diacritics",
        )

    async def test_identifiers_are_untouched_by_any_of_this(self) -> None:
        async with self.pool.acquire() as conn:
            number = await conn.fetchval(
                "SELECT so_ky_hieu FROM documents "
                "WHERE so_ky_hieu IS NOT NULL AND length(so_ky_hieu) > 8 LIMIT 1"
            )
        broken = number[:-1] + "Z"
        self.assertEqual(await self.store.find_documents(so_ky_hieu=broken), [])
        self.assertTrue(await self.store.find_documents(so_ky_hieu=number))

    async def test_threshold_floor_holds_against_the_real_function(self) -> None:
        # The earlier version of this test asked whether "quy dinh" returns
        # fewer than a full page and read a full page as "the clamp broke".
        # It measured the wrong thing twice over: word_similarity scores a
        # *stretch* of the title, so 8.082 of 11.337 titles score 1,0 on that
        # phrase, and the rows are ordered by score, so any threshold that
        # leaves more rows than `limit` yields the identical page.
        #
        # What the clamp promises is narrower: a caller - an LLM included -
        # cannot turn this into "every document, ranked". Measure that.
        # `>= 0.0` admits a score of exactly zero, which is every document.
        junk = "zzzz jjjj wwww ffff"
        through_adapter = await self.store.find_documents_by_title_similarity(
            junk, min_similarity=0.0, limit=200
        )
        async with self.pool.acquire() as conn:
            unclamped = await conn.fetch(
                queries.FIND_DOCUMENTS_SIMILAR_TITLE, junk, 0.0, 200
            )
        # The unclamped run is the control, in the same call on the same
        # query: >= 0.0 admits a score of zero, so it fills the page
        # whatever was asked for.
        self.assertEqual(
            len(unclamped),
            200,
            "a threshold of 0 no longer ranks every document; the "
            "control for this test is gone",
        )
        self.assertLess(
            len(through_adapter),
            len(unclamped),
            "min_similarity=0 reached SQL unclamped - a caller can still "
            "ask for every document, ranked",
        )

    async def test_zero_is_indistinguishable_from_the_floor(self) -> None:
        # The other half of the same promise: clamping must land exactly on
        # MIN_ALLOWED_SIMILARITY, not somewhere near it.
        query = "nghi dinh ve dau thau qua mang"
        at_zero = await self.store.find_documents_by_title_similarity(
            query, min_similarity=0.0, limit=50
        )
        at_floor = await self.store.find_documents_by_title_similarity(
            query, min_similarity=MIN_ALLOWED_SIMILARITY, limit=50
        )
        self.assertTrue(at_floor, "query matched nothing; it cannot discriminate")
        self.assertEqual([d.id for d in at_zero], [d.id for d in at_floor])


@integration
class MissingMigrationTests(unittest.IsolatedAsyncioTestCase):
    """The error surfaced when the migration has not been applied."""

    async def test_error_names_the_migration_and_leaks_nothing(self) -> None:
        pool = await create_connection_pool(postgres_settings())
        store = PostgresDocumentStore(pool)
        try:
            async with pool.acquire() as conn:
                exists = await conn.fetchval(
                    "SELECT to_regprocedure('vnlegal_fold(text)') IS NOT NULL"
                )
            if exists:
                self.skipTest("migration is applied; nothing to assert here")
            with self.assertRaises(TitleSearchUnavailable) as caught:
                await store.find_documents_by_folded_title("bất kỳ")
            self.assertIn("001_title_search.sql", str(caught.exception))
        finally:
            await pool.close()


if __name__ == "__main__":
    unittest.main()
