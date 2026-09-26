"""Keyword search measured against every real legal-effect pair.

This is the regression guard for the 87% figure. It recomputes the in-corpus
legal-effect pairs from ``relationships.json`` and runs the real query for
each, so a change to normalisation, escaping or the SQL predicate shows up as
a drop in hit rate rather than as a silent behaviour change.

Skipped when the dataset is not present, since it reads ``data/export/``.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from vnlegalagent.infrastructure.postgres.connection import create_connection_pool
from vnlegalagent.infrastructure.postgres.document_store import PostgresDocumentStore
from vnlegalagent.infrastructure.postgres.keyword import normalise_so_ky_hieu

from tests.integration.support import integration, postgres_settings

ROOT = Path(__file__).resolve().parents[3]
METADATA = ROOT / "data" / "export" / "metadata.json"
RELATIONSHIPS = ROOT / "data" / "export" / "relationships.json"

LEGAL_EFFECT = {
    "Bãi bỏ",
    "Đình chỉ thi hành",
    "Đính chính",
    "Hợp nhất",
    "Sửa đổi, bổ sung",
    "Tạm ngưng hiệu lực",
    "Thay thế",
}

#: Measured at 86.7% on a 60-pair sample of the 2026-09-24 dataset. The floor
#: leaves room for sampling noise while still catching a real regression.
MIN_HIT_RATE = 0.80

#: Full run is ~972 queries; cap it so the suite stays usable.
MAX_PAIRS = 250


@integration
@unittest.skipUnless(
    METADATA.is_file() and RELATIONSHIPS.is_file(),
    "requires data/export/*.json",
)
class KeywordSearchIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.pool = await create_connection_pool(postgres_settings())
        self.store = PostgresDocumentStore(self.pool)
        metadata = json.loads(METADATA.read_text(encoding="utf-8"))
        relationships = json.loads(RELATIONSHIPS.read_text(encoding="utf-8"))
        self.by_id = {row["id"]: row for row in metadata}
        self.pairs = [
            edge
            for edge in relationships
            if edge["relationship"] in LEGAL_EFFECT
            and edge["doc_id"] in self.by_id
            and edge["other_doc_id"] in self.by_id
        ]

    async def asyncTearDown(self) -> None:
        await self.pool.close()

    async def test_in_corpus_legal_effect_pair_count(self) -> None:
        self.assertEqual(
            len(self.pairs),
            972,
            "the number of pairs where both endpoints are in the corpus "
            "changed; the dataset is not the 2026-09-24 snapshot",
        )

    async def test_hit_rate_by_document_number(self) -> None:
        sample = self.pairs[:MAX_PAIRS]
        hits = 0
        for edge in sample:
            affected = self.by_id[edge["other_doc_id"]]
            keyword = normalise_so_ky_hieu(affected["so_ky_hieu"])
            if not keyword:
                continue
            chunks = await self.store.search_chunks_by_document_keyword(
                [edge["doc_id"]], keyword=keyword
            )
            if chunks:
                hits += 1
                self.assertTrue(
                    all(c.doc_id == edge["doc_id"] for c in chunks),
                    "keyword search escaped its document scope",
                )
        rate = hits / len(sample)
        self.assertGreaterEqual(
            rate,
            MIN_HIT_RATE,
            f"hit rate dropped to {rate:.1%} over {len(sample)} real pairs; "
            "check keyword normalisation and the ILIKE predicate",
        )

    async def test_full_title_finds_almost_nothing(self) -> None:
        # Pins the measured 0/60: nobody should re-add a title-first strategy.
        hits = 0
        for edge in self.pairs[:50]:
            title = (self.by_id[edge["other_doc_id"]].get("title") or "").strip()
            if not title:
                continue
            chunks = await self.store.search_chunks_by_document_keyword(
                [edge["doc_id"]], keyword=title
            )
            if chunks:
                hits += 1
        self.assertLessEqual(
            hits, 2, "full titles are not quoted verbatim inside provisions"
        )

    async def test_results_are_bounded(self) -> None:
        edge = self.pairs[0]
        keyword = normalise_so_ky_hieu(
            self.by_id[edge["other_doc_id"]]["so_ky_hieu"]
        )
        chunks = await self.store.search_chunks_by_document_keyword(
            [edge["doc_id"]], keyword=keyword, limit=3
        )
        self.assertLessEqual(len(chunks), 3)


if __name__ == "__main__":
    unittest.main()
