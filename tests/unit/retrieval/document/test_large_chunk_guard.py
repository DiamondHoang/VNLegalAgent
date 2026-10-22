"""Oversized provisions are truncated for the model, never for the evidence.

The dataset's largest chunk is 12.647.010 characters. The fixture carries that
exact chunk, shortened on disk by the extraction script, and the annotation
recording its true length.
"""

from __future__ import annotations

import json
import unittest

from vnlegalagent.retrieval.document.collector import (
    LARGE_CHUNK_THRESHOLD,
    SUMMARY_PREVIEW_CHARS,
    EvidenceCollector,
    hierarchy_labels,
)
from vnlegalagent.retrieval.document.tools import document_retrieval_tools

from tests.unit.retrieval.fakes import (
    FakeDocumentStore,
    load_chunks,
    load_documents,
    truncated_chunk_lengths,
)


class LargeChunkTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.chunks = load_chunks()
        self.documents = load_documents()
        self.store = FakeDocumentStore(documents=self.documents, chunks=self.chunks)

    def test_fixture_carries_the_real_oversized_chunk(self) -> None:
        lengths = truncated_chunk_lengths()
        self.assertTrue(lengths, "fixture must include the oversized provision")
        self.assertGreater(max(lengths.values()), 12_000_000)

    def test_summary_is_truncated_and_reports_true_length(self) -> None:
        collector = EvidenceCollector()
        longest = max(self.chunks, key=lambda c: len(c.content_text))
        summary = collector.summarise_chunk(longest)

        self.assertEqual(summary["content_length"], len(longest.content_text))
        self.assertLessEqual(
            len(str(summary["preview"])), SUMMARY_PREVIEW_CHARS + 1
        )

    async def test_tool_output_stays_small_for_a_large_document(self) -> None:
        collector = EvidenceCollector()
        tools = {t.name: t for t in document_retrieval_tools(self.store, collector)}
        doc_id = max(self.chunks, key=lambda c: len(c.content_text)).doc_id

        raw = await tools["get_chunks_by_document"].ainvoke(
            {"document_ids": [doc_id], "limit": 50}
        )
        payload = json.loads(raw)
        self.assertGreater(payload["count"], 0)
        for chunk in payload["chunks"]:
            self.assertLessEqual(
                len(str(chunk["preview"])), SUMMARY_PREVIEW_CHARS + 1
            )

    async def test_evidence_keeps_the_full_text(self) -> None:
        collector = EvidenceCollector()
        tools = {t.name: t for t in document_retrieval_tools(self.store, collector)}
        doc_id = max(self.chunks, key=lambda c: len(c.content_text)).doc_id
        await tools["get_chunks_by_document"].ainvoke(
            {"document_ids": [doc_id], "limit": 50}
        )

        evidence = collector.build()
        by_id = {c.chunk_id: c for c in self.chunks}
        for chunk in evidence.document_chunks:
            self.assertEqual(chunk.content_text, by_id[chunk.chunk_id].content_text)

    async def test_oversized_chunks_are_flagged_for_downstream(self) -> None:
        collector = EvidenceCollector()
        big = max(self.chunks, key=lambda c: len(c.content_text))
        collector.add_chunks([big])
        if len(big.content_text) > LARGE_CHUNK_THRESHOLD:
            self.assertIn(big.chunk_id, collector.oversized_chunk_ids)

    def test_hierarchy_labels_are_flattened_for_citation(self) -> None:
        nested = {
            "chương": {
                "nhãn": "Chương I",
                "tiêu_đề": "NHỮNG QUY ĐỊNH CHUNG",
                "điều": {"nhãn": "Điều 1", "khoản": {"nhãn": "Khoản 2"}},
            }
        }
        self.assertEqual(
            hierarchy_labels(nested), ["Chương I", "Điều 1", "Khoản 2"]
        )
        self.assertEqual(hierarchy_labels({}), [])


if __name__ == "__main__":
    unittest.main()
