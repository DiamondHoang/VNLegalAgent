"""The ask pipeline, the chat loop and their rendering, driven by fakes.

Exercises the same code path the terminal uses, including the interactive
session, so a wiring or formatting mistake surfaces offline rather than the
first time someone points it at a database.
"""

from __future__ import annotations

import json
import unittest

from vnlegalagent.contracts import SemanticCandidate
from vnlegalagent.retrieval.semantic.service import FINAL_TOP_K
from vnlegalagent.retrieval.cli import (
    AskResult,
    ask_document,
    render_documents,
    Progress,
    SessionState,
    as_json,
    ask,
    build_parser,
    chat_loop,
    describe_settings,
    parse_command,
    render_results,
)

from tests.unit.retrieval.fakes import (
    load_fixture,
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


def collecting_progress() -> tuple[Progress, list[str]]:
    lines: list[str] = []
    return Progress(sink=lines.append, live=False), lines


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
        kwargs.setdefault("progress", collecting_progress()[0])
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

    async def test_embedding_is_timed_separately_from_the_search(self) -> None:
        progress, _ = collecting_progress()
        await self._ask(progress=progress)
        self.assertEqual(
            set(progress.stages), {"embed", "qdrant", "postgres"}
        )
        self.assertGreater(progress.total, 0)

    async def test_the_query_is_embedded_exactly_once(self) -> None:
        # The CLI times embedding itself, then hands the vector to the service.
        # A second call would mean the work is being done twice.
        await self._ask()
        self.assertEqual(len(self.embedder.calls), 1)

    async def test_progress_lines_name_each_stage(self) -> None:
        progress, lines = collecting_progress()
        await self._ask(progress=progress)
        joined = "\n".join(lines)
        self.assertIn("Embed câu hỏi", joined)
        self.assertIn("ứng viên", joined)
        self.assertIn("điều khoản", joined)

    async def test_no_matches_skips_the_database(self) -> None:
        progress, _ = collecting_progress()
        result = await ask(
            "câu hỏi không khớp gì",
            self.embedder,
            FakeSemanticStore(candidates=[]),
            self.document_store,
            progress=progress,
        )
        self.assertEqual(result.evidence.document_chunks, [])
        self.assertNotIn("postgres", progress.stages)
        self.assertIn("Không tìm thấy", render_results(result))

    async def test_doc_id_filter_is_passed_through(self) -> None:
        target = self.chunks[0].doc_id
        store = FakeSemanticStore(candidates=candidates_for(self.chunks[:3], [0.9] * 3))
        await ask(
            "x",
            self.embedder,
            store,
            self.document_store,
            doc_ids=[target],
            progress=collecting_progress()[0],
        )
        self.assertEqual(store.calls[0].kwargs["doc_ids"], [target])

    async def test_works_without_a_progress_reporter(self) -> None:
        store = FakeSemanticStore(candidates=candidates_for(self.chunks[:2], [0.9, 0.8]))
        result = await ask("x", self.embedder, store, self.document_store)
        self.assertTrue(result.evidence.document_chunks)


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
            progress=collecting_progress()[0],
        )

    def test_render_shows_score_and_position(self) -> None:
        output = render_results(self.result)
        self.assertIn("score 0.8800", output)
        self.assertIn("chunk_id:", output)
        self.assertIn("Văn bản :", output)

    def test_preview_is_collapsed_and_bounded(self) -> None:
        for line in render_results(self.result).splitlines():
            self.assertLess(len(line), 400)

    def test_full_text_mode_keeps_everything(self) -> None:
        longest = max(
            self.result.evidence.document_chunks, key=lambda c: len(c.content_text)
        )
        output = render_results(self.result, full_text=True)
        self.assertIn(longest.content_text.split("\n")[0][:60], output)

    def test_json_output_is_machine_readable(self) -> None:
        payload = json.loads(as_json(self.result))
        self.assertEqual(payload["question"], "quy định về xử phạt")
        self.assertIn("total_ms", payload)
        first = payload["results"][0]
        self.assertEqual(first["rank"], 1)
        self.assertIn("content_text", first)


class CommandTests(unittest.TestCase):
    def setUp(self) -> None:
        self.state = SessionState()

    def test_quit_words(self) -> None:
        for word in ("q", "quit", "QUIT", "exit", "thoát", ":q", "  q  "):
            with self.subTest(word=word):
                self.assertEqual(parse_command(word, self.state).kind, "quit")

    def test_blank_line_is_ignored(self) -> None:
        self.assertEqual(parse_command("   ", self.state).kind, "noop")

    def test_plain_text_is_a_question(self) -> None:
        command = parse_command("điều kiện hưởng chế độ hưu trí", self.state)
        self.assertEqual(command.kind, "ask")
        self.assertEqual(command.text, "điều kiện hưởng chế độ hưu trí")

    def test_a_question_starting_with_q_is_not_a_quit(self) -> None:
        command = parse_command("quy định về xử phạt", self.state)
        self.assertEqual(command.kind, "ask")

    def test_topk_changes_state_and_is_clamped(self) -> None:
        parse_command(":topk 12", self.state)
        self.assertEqual(self.state.top_k, 12)
        parse_command(":topk 9999", self.state)
        self.assertEqual(self.state.top_k, 50)
        parse_command(":topk 0", self.state)
        self.assertEqual(self.state.top_k, 1)

    def test_topk_rejects_nonsense(self) -> None:
        command = parse_command(":topk nhiều", self.state)
        self.assertEqual(command.kind, "error")
        # Giá trị hỏng không được âm thầm đổi trạng thái; mặc định vẫn là số
        # điều khoản đã chốt để giao cho khâu tổng hợp.
        self.assertEqual(self.state.top_k, FINAL_TOP_K)

    def test_score_set_and_cleared(self) -> None:
        parse_command(":score 0.6", self.state)
        self.assertEqual(self.state.min_score, 0.6)
        parse_command(":score off", self.state)
        self.assertIsNone(self.state.min_score)

    def test_full_toggles(self) -> None:
        parse_command(":full", self.state)
        self.assertTrue(self.state.full_text)
        parse_command(":full", self.state)
        self.assertFalse(self.state.full_text)

    def test_doc_filter_set_and_cleared(self) -> None:
        parse_command(":doc 181834", self.state)
        self.assertEqual(self.state.doc_ids, ["181834"])
        parse_command(":doc off", self.state)
        self.assertEqual(self.state.doc_ids, [])

    def test_unknown_command_is_reported(self) -> None:
        command = parse_command(":khong-co-lenh-nay", self.state)
        self.assertEqual(command.kind, "error")
        self.assertIn(":help", command.text)

    def test_settings_line_shows_everything(self) -> None:
        line = describe_settings(self.state)
        for key in ("top_k", "min_score", "nguyên_văn", "văn_bản"):
            self.assertIn(key, line)


class ChatLoopTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.chunks = load_chunks()
        self.document_store = FakeDocumentStore(
            documents=load_documents(), chunks=self.chunks
        )
        self.semantic_store = FakeSemanticStore(
            candidates=candidates_for(self.chunks[:2], [0.9, 0.7])
        )
        self.embedder = FakeEmbeddingProvider()

    async def _run(self, inputs: list[str]) -> tuple[SessionState, list[str]]:
        script = iter(inputs)
        out: list[str] = []
        state = await chat_loop(
            self.embedder,
            self.semantic_store,
            self.document_store,
            SessionState(),
            read_line=lambda: next(script),
            write=out.append,
            progress_factory=lambda: Progress(sink=out.append, live=False),
        )
        return state, out

    async def test_session_runs_until_quit(self) -> None:
        state, out = await self._run(["câu hỏi một", "câu hỏi hai", "q"])
        self.assertEqual(state.asked, 2)
        self.assertIn("Kết thúc phiên: 2 câu hỏi", "\n".join(out))

    async def test_results_are_printed_for_each_question(self) -> None:
        _, out = await self._run(["quy định về xử phạt", "q"])
        joined = "\n".join(out)
        self.assertIn("score 0.9000", joined)
        self.assertIn("chunk_id:", joined)
        self.assertIn("chặng · tổng", joined)

    async def test_average_is_reported(self) -> None:
        state, _ = await self._run(["a", "b", "q"])
        self.assertGreater(state.average_ms, 0)

    async def test_settings_commands_do_not_count_as_questions(self) -> None:
        state, out = await self._run([":topk 3", ":full", ":set", "q"])
        self.assertEqual(state.asked, 0)
        self.assertEqual(state.top_k, 3)
        self.assertTrue(state.full_text)
        self.assertIn("top_k=3", "\n".join(out))

    async def test_settings_take_effect_on_the_next_question(self) -> None:
        await self._run([":topk 1", "câu hỏi", "q"])
        self.assertEqual(self.semantic_store.calls[0].kwargs["top_k"], 1)

    async def test_help_is_available(self) -> None:
        _, out = await self._run([":help", "q"])
        self.assertIn("kết thúc phiên", "\n".join(out))

    async def test_eof_ends_the_session(self) -> None:
        def reader():
            raise EOFError

        out: list[str] = []
        state = await chat_loop(
            self.embedder,
            self.semantic_store,
            self.document_store,
            SessionState(),
            read_line=reader,
            write=out.append,
            progress_factory=lambda: Progress(sink=out.append, live=False),
        )
        self.assertEqual(state.asked, 0)
        self.assertIn("Kết thúc phiên", "\n".join(out))

    async def test_a_failing_query_does_not_end_the_session(self) -> None:
        calls = {"n": 0}

        async def flaky(question, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("mất kết nối PostgreSQL")
            return await ask(question, *args, **kwargs)

        script = iter(["câu gây lỗi", "câu bình thường", "q"])
        out: list[str] = []
        state = await chat_loop(
            self.embedder,
            self.semantic_store,
            self.document_store,
            SessionState(),
            read_line=lambda: next(script),
            write=out.append,
            ask_fn=flaky,
            progress_factory=lambda: Progress(sink=out.append, live=False),
        )
        joined = "\n".join(out)
        self.assertIn("Lỗi khi truy vấn: mất kết nối PostgreSQL", joined)
        self.assertEqual(state.asked, 1)


class ParserTests(unittest.TestCase):
    def test_no_question_means_interactive(self) -> None:
        args = build_parser().parse_args([])
        self.assertEqual(args.question, [])

    def test_one_shot_with_flags(self) -> None:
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


class DocumentCommandTests(unittest.IsolatedAsyncioTestCase):
    """The document lane reachable from the prompt, exercised end to end."""

    def setUp(self) -> None:
        self.chunks = load_chunks()
        self.documents = load_documents()
        self.store = FakeDocumentStore(documents=self.documents, chunks=self.chunks)
        self.state = SessionState()

    def test_find_parses_to_an_exact_number_lookup(self) -> None:
        from vnlegalagent.contracts import DocumentRetrievalAction

        command = parse_command(":find 88/2025/TT-BTC", self.state)
        self.assertEqual(command.kind, "document")
        self.assertEqual(
            command.payload,
            {
                "action": DocumentRetrievalAction.FIND_DOCUMENTS,
                "so_ky_hieu": "88/2025/TT-BTC",
            },
        )

    def test_key_splits_document_id_from_keyword(self) -> None:
        command = parse_command(":key 187566 38/2025/TT-BCT", self.state)
        self.assertEqual(command.payload["document_ids"], ["187566"])
        self.assertEqual(command.payload["keyword"], "38/2025/TT-BCT")

    def test_chunks_accepts_an_optional_label(self) -> None:
        plain = parse_command(":chunks 181834", self.state)
        self.assertNotIn("label", plain.payload)
        labelled = parse_command(":chunks 181834 Điều 5", self.state)
        self.assertEqual(labelled.payload["label"], "Điều 5")

    def test_commands_without_arguments_are_rejected(self) -> None:
        for line in (":find", ":key 181834", ":get"):
            with self.subTest(line=line):
                self.assertEqual(parse_command(line, self.state).kind, "error")

    async def test_find_runs_against_the_store(self) -> None:
        target = self.documents[0]
        command = parse_command(f":find {target.so_ky_hieu}", self.state)
        result = await ask_document(command.payload, self.store)

        self.assertEqual(self.store.call_names, ["find_documents"])
        self.assertIn(target.id, [d.id for d in result.evidence.documents])
        self.assertEqual(result.evidence.document_chunks, [])

    async def test_get_returns_verbatim_text(self) -> None:
        chunk = self.chunks[0]
        command = parse_command(f":get {chunk.chunk_id}", self.state)
        result = await ask_document(command.payload, self.store)

        self.assertEqual(
            result.evidence.document_chunks[0].content_text, chunk.content_text
        )

    async def test_keyword_search_stays_inside_the_document(self) -> None:
        pairs = load_fixture("member_a_relationship_pairs.json")
        pair = next(p for p in pairs if p["role"] == "chain_a_from_b")
        command = parse_command(
            f":key {pair['affecting_document_id']} {pair['affected_so_ky_hieu']}",
            self.state,
        )
        result = await ask_document(command.payload, self.store)

        self.assertTrue(result.evidence.document_chunks)
        for chunk in result.evidence.document_chunks:
            self.assertEqual(chunk.doc_id, pair["affecting_document_id"])

    async def test_document_stage_is_timed(self) -> None:
        progress, _ = collecting_progress()
        command = parse_command(":find 88/2025/TT-BTC", self.state)
        await ask_document(command.payload, self.store, progress=progress)
        self.assertIn("document", progress.stages)

    def test_metadata_listing_names_the_exact_match_rule(self) -> None:
        empty = AskResult(
            question="FIND_DOCUMENTS",
            candidates=__import__(
                "vnlegalagent.contracts", fromlist=["SemanticCandidates"]
            ).SemanticCandidates(matches=[]),
            evidence=__import__(
                "vnlegalagent.contracts", fromlist=["DocumentEvidence"]
            ).DocumentEvidence(documents=[], document_chunks=[]),
            progress=Progress(sink=lambda line: None, live=False),
        )
        self.assertIn("CHÍNH XÁC", render_documents(empty))

    async def test_session_can_mix_both_lanes(self) -> None:
        script = iter([":find " + (self.documents[0].so_ky_hieu or ""), "câu hỏi", "q"])
        out: list[str] = []
        semantic = FakeSemanticStore(
            candidates=candidates_for(self.chunks[:1], [0.9])
        )
        state = await chat_loop(
            FakeEmbeddingProvider(),
            semantic,
            self.store,
            SessionState(),
            read_line=lambda: next(script),
            write=out.append,
            progress_factory=lambda: Progress(sink=out.append, live=False),
        )
        # Only the natural-language line counts as a semantic question.
        self.assertEqual(state.asked, 2)
        self.assertEqual(len(semantic.calls), 1)
        self.assertIn("find_documents", self.store.call_names)
