"""The A<-B<-C scenario required by docs/TASKS.md.

Built entirely from a flat fixture of real relationship pairs. This test opens
no Neo4j connection and builds no relationship tree: member A receives ready
requests and answers them. Deciding which pairs exist is another member's job.
"""

from __future__ import annotations

import unittest

from vnlegalagent.contracts import DocumentRetrievalAction, DocumentRetrievalRequest
from vnlegalagent.retrieval.document.service import retrieve_documents

from tests.unit.retrieval.fakes import (
    FakeDocumentStore,
    load_chunks,
    load_documents,
    load_fixture,
)


class RelationshipPairTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.pairs = load_fixture("member_a_relationship_pairs.json")
        self.store = FakeDocumentStore(
            documents=load_documents(), chunks=load_chunks()
        )
        self.by_role = {pair["role"]: pair for pair in self.pairs}

    def test_fixture_contains_a_real_chain(self) -> None:
        self.assertIn("chain_a_from_b", self.by_role)
        self.assertIn("chain_b_from_c", self.by_role)
        a_from_b = self.by_role["chain_a_from_b"]
        b_from_c = self.by_role["chain_b_from_c"]
        # B is affected by C and also affects A: that is the chain.
        self.assertEqual(
            a_from_b["affecting_document_id"], b_from_c["affected_document_id"]
        )

    async def _search(self, pair: dict):
        request = DocumentRetrievalRequest(
            action=DocumentRetrievalAction.SEARCH_CHUNKS_BY_DOCUMENT_KEYWORD,
            document_ids=[pair["affecting_document_id"]],
            affected_document_id=pair["affected_document_id"],
            keyword=pair["affected_so_ky_hieu"],
        )
        return await retrieve_documents(request, self.store)

    async def test_each_pair_is_an_independent_request(self) -> None:
        for role in ("chain_a_from_b", "chain_b_from_c"):
            with self.subTest(role=role):
                pair = self.by_role[role]
                evidence = await self._search(pair)
                for chunk in evidence.document_chunks:
                    self.assertEqual(
                        chunk.doc_id, pair["affecting_document_id"]
                    )

    async def test_chain_finds_the_amending_provisions(self) -> None:
        # A is amended by B: B's text should quote A's document number.
        pair = self.by_role["chain_a_from_b"]
        evidence = await self._search(pair)
        self.assertTrue(
            evidence.document_chunks,
            f"expected {pair['affecting_so_ky_hieu']} to cite "
            f"{pair['affected_so_ky_hieu']}",
        )
        needle = pair["affected_so_ky_hieu"].lstrip("'").casefold()
        self.assertTrue(
            any(needle in c.content_text.casefold() for c in evidence.document_chunks)
        )

    async def test_apostrophe_pair_matches_after_normalisation(self) -> None:
        pair = self.by_role["apostrophe_so_ky_hieu"]
        self.assertTrue(pair["affected_so_ky_hieu"].startswith("'"))

        evidence = await self._search(pair)
        self.assertTrue(
            evidence.document_chunks,
            "the Excel apostrophe must not prevent the match",
        )

    async def test_raw_apostrophe_keyword_would_find_nothing(self) -> None:
        # Demonstrates why normalisation exists: the raw value never occurs in
        # provision text.
        pair = self.by_role["apostrophe_so_ky_hieu"]
        raw = pair["affected_so_ky_hieu"]
        chunks = load_chunks()
        self.assertFalse(
            any(raw.casefold() in c.content_text.casefold() for c in chunks)
        )

    async def test_metadata_is_back_filled_for_the_affecting_document(self) -> None:
        pair = self.by_role["chain_a_from_b"]
        evidence = await self._search(pair)
        if evidence.document_chunks:
            self.assertEqual(
                [d.id for d in evidence.documents],
                [pair["affecting_document_id"]],
            )

    async def test_full_title_search_finds_nothing(self) -> None:
        # Measured at 0/60 on real pairs: titles are never quoted verbatim.
        # This pins the finding so nobody re-adds a title-first strategy.
        chunks = load_chunks()
        for pair in self.pairs:
            title = (pair.get("affected_title") or "").strip()
            if not title:
                continue
            with self.subTest(role=pair["role"]):
                self.assertFalse(
                    any(title.casefold() in c.content_text.casefold() for c in chunks)
                )


if __name__ == "__main__":
    unittest.main()
