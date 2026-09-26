"""The ask pipeline and its rendering, driven by fakes.

Runs the same code path the terminal uses, so a formatting or wiring mistake
shows up offline instead of the first time someone points it at a database.
"""

from __future__ import annotations

import json
import unittest

from vnlegalagent.contracts import SemanticCandidate
from vnlegalagent.retrieval.cli import AskResult, as_json, ask, build_parser, render

from tests.unit.retrieval.fakes import (
    FakeDocumentStore,
    FakeEmbeddingProvider,
    FakeSemanticStore,
    load_chunks,
    load_documents,
)


def candidates_for(chunks, scores):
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


class AskPipelineTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.chunks = load_chunks()
        self.documents = load_documents()
        self.document_store = FakeDocumentStore(
            documents=self.documents, chunks=self.chunks
        )
        self.embedder = FakeEmbeddingProvider()

    async def _ask(self, scores=(0.91, 0.72, 0.55), **kwargs) -> AskResult:
        store = FakeSemanticStore(
            candidates=candidates_for(self.chunks[: len(scores)], scores)
        )
        return await ask(
            "quy định về xử phạt",
            self.embedder,
            store,
            self.document_store,
            **kwargs,
        )

    async def test_chunks_arrive_in_semantic_rank_order(self) -> None:
        result = await self._ask()
        expected = [m.chunk_id for m in result.candidates.matches]
        self.assertEqual(
            [c.chunk_id for c in result.evidence.document_chunks], expected
        )

    async def test_text_comes_from_the_document_store(self) -> None:
        result = await self._ask()
        by_id = {c.chunk_id: c for c in self.chunks}
        for chunk in result.evidence.document_chunks:
            self.assertEqual(chunk.content_text, by_id[chunk.chunk_id].content_text)

    async def test_metadata_is_back_filled_for_display(self) -> None:
        result = await self._ask()
        self.assertTrue(result.evidence.documents)

    async def test_every_stage_is_timed(self) -> None:
        result = await self._ask()
        self.assertEqual(set(result.timings.stages), {"semantic", "postgres"})
        self.assertGreater(result.timings.total, 0)

    async def test_no_matches_skips_the_database(self) -> None:
        store = FakeSemanticStore(candidates=[])
        result = await ask(
            "câu hỏi không khớp gì",
            self.embedder,
            store,
            self.document_store,
        )
        self.assertEqual(result.evidence.document_chunks, [])
        self.assertNotIn("postgres", result.timings.stages)
        self.assertIn("Không tìm thấy", render(result))

    async def test_doc_id_filter_is_passed_through(self) -> None:
        target = self.chunks[0].doc_id
        store = FakeSemanticStore(candidates=candidates_for(self.chunks[:3], [0.9] * 3))
        await ask(
            "x", self.embedder, store, self.document_store, doc_ids=[target]
        )
        self.assertEqual(store.calls[0].kwargs["doc_ids"], [target])


class RenderingTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.chunks = load_chunks()
        store = FakeSemanticStore(
            candidates=candidates_for(self.chunks[:2], [0.88, 0.61])
        )
        self.result = await ask(
            "quy định về xử phạt",
            FakeEmbeddingProvider(),
            store,
            FakeDocumentStore(documents=load_documents(), chunks=self.chunks),
        )

    def test_render_shows_score_position_and_timings(self) -> None:
        output = render(self.result)
        self.assertIn("score 0.8800", output)
        self.assertIn("chunk_id:", output)
        self.assertIn("TỔNG", output)
        self.assertIn("ms", output)

    def test_preview_is_collapsed_and_bounded(self) -> None:
        output = render(self.result)
        for line in output.splitlines():
            self.assertLess(len(line), 400)

    def test_full_text_mode_keeps_everything(self) -> None:
        longest = max(
            self.result.evidence.document_chunks, key=lambda c: len(c.content_text)
        )
        output = render(self.result, full_text=True)
        self.assertIn(longest.content_text.split("\n")[0][:60], output)

    def test_json_output_is_machine_readable(self) -> None:
        payload = json.loads(as_json(self.result))
        self.assertEqual(payload["question"], "quy định về xử phạt")
        self.assertIn("total_ms", payload)
        first = payload["results"][0]
        self.assertEqual(first["rank"], 1)
        self.assertIn("content_text", first)
        self.assertIn("labels", first)


class ParserTests(unittest.TestCase):
    def test_defaults(self) -> None:
        args = build_parser().parse_args(["câu hỏi"])
        self.assertEqual(args.question, ["câu hỏi"])
        self.assertEqual(args.top_k, 5)
        self.assertIsNone(args.min_score)
        self.assertFalse(args.agent)

    def test_several_questions_and_filters(self) -> None:
        args = build_parser().parse_args(
            ["a", "b", "--top-k", "10", "--min-score", "0.5", "--doc-id", "x", "--json"]
        )
        self.assertEqual(args.question, ["a", "b"])
        self.assertEqual(args.top_k, 10)
        self.assertEqual(args.min_score, 0.5)
        self.assertEqual(args.doc_id, ["x"])
        self.assertTrue(args.json)


if __name__ == "__main__":
    unittest.main()
