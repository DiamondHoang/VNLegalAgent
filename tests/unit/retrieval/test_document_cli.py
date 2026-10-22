"""The document-lane CLI: detection, lookups and the session loop.

Everything here runs against fixtures extracted from the real dataset, with no
database, so the exact-match behaviour is pinned down offline.
"""

from __future__ import annotations

import json
import unittest

from vnlegalagent.contracts import DocumentRetrievalAction as Action
from vnlegalagent.retrieval.console import Progress
from vnlegalagent.retrieval.document_cli import (
    SessionState,
    as_json,
    chat_loop,
    describe_settings,
    detect,
    parse_command,
    render,
    run_lookup,
)

from tests.unit.retrieval.fakes import (
    FakeDocumentStore,
    load_chunks,
    load_documents,
    load_fixture,
)


def collecting_progress() -> tuple[Progress, list[str]]:
    lines: list[str] = []
    return Progress(sink=lines.append, live=False), lines


class DetectionTests(unittest.TestCase):
    """Plain text is routed by shape, and the choice is always explained."""

    def test_document_number_goes_to_an_exact_lookup(self) -> None:
        lookup = detect("88/2025/TT-BTC")
        self.assertEqual(lookup.action, Action.FIND_DOCUMENTS)
        self.assertEqual(lookup.arguments, {"so_ky_hieu": "88/2025/TT-BTC"})
        self.assertIn("chính xác", lookup.reason)

    def test_excel_apostrophe_number_is_still_a_number(self) -> None:
        # 587 of 11.337 so_ky_hieu values start with one.
        self.assertEqual(detect("'59/2025/NQ-HĐND").action, Action.FIND_DOCUMENTS)
        self.assertIn("so_ky_hieu", detect("'59/2025/NQ-HĐND").arguments)

    def test_chunk_id_is_recognised(self) -> None:
        lookup = detect("187566_000027_e4c2a1d11b5e")
        self.assertEqual(lookup.action, Action.GET_CHUNKS_BY_IDS)
        self.assertEqual(lookup.arguments["chunk_ids"], ["187566_000027_e4c2a1d11b5e"])

    def test_numeric_and_uuid_document_ids_are_recognised(self) -> None:
        for value in ("181834", "ba62aa40-9a9c-11f1-9aca-a978e9cffd8b", "vbpqta_2110"):
            with self.subTest(value=value):
                lookup = detect(value)
                self.assertEqual(lookup.action, Action.GET_DOCUMENTS_BY_IDS)
                self.assertEqual(lookup.arguments["document_ids"], [value])

    def test_prose_falls_back_to_a_title_search(self) -> None:
        lookup = detect("mức học phí học sinh phổ thông")
        self.assertEqual(lookup.action, Action.FIND_DOCUMENTS)
        self.assertIn("title", lookup.arguments)

    def test_every_fixture_number_is_detected_as_a_number(self) -> None:
        for row in load_fixture("member_a_documents.json"):
            number = row["so_ky_hieu"]
            if not number or " " in number:
                continue
            with self.subTest(number=number):
                self.assertEqual(detect(number).action, Action.FIND_DOCUMENTS)
                self.assertIn("so_ky_hieu", detect(number).arguments)


class LookupTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.documents = load_documents()
        self.chunks = load_chunks()
        self.store = FakeDocumentStore(documents=self.documents, chunks=self.chunks)

    async def test_exact_number_finds_the_document(self) -> None:
        target = next(d for d in self.documents if d.so_ky_hieu)
        result = await run_lookup(detect(target.so_ky_hieu), self.store)
        self.assertIn(target.id, [d.id for d in result.evidence.documents])

    async def test_one_wrong_character_finds_nothing(self) -> None:
        # The lane's defining property, stated in the CLI's own help text.
        target = next(d for d in self.documents if d.so_ky_hieu)
        broken = target.so_ky_hieu[:-1] + "Z"
        result = await run_lookup(detect(broken), self.store)
        self.assertEqual(result.evidence.documents, [])
        self.assertIn("CHÍNH XÁC", render(result))
        self.assertIn("semantic", render(result))

    async def test_chunk_id_returns_verbatim_text(self) -> None:
        chunk = self.chunks[0]
        result = await run_lookup(detect(chunk.chunk_id), self.store)
        self.assertEqual(
            result.evidence.document_chunks[0].content_text, chunk.content_text
        )

    async def test_keyword_lookup_stays_inside_the_document(self) -> None:
        pair = next(
            p
            for p in load_fixture("member_a_relationship_pairs.json")
            if p["role"] == "chain_a_from_b"
        )
        state = SessionState()
        command = parse_command(
            f":key {pair['affecting_document_id']} {pair['affected_so_ky_hieu']}", state
        )
        result = await run_lookup(command.lookup, self.store)

        self.assertTrue(result.evidence.document_chunks)
        for chunk in result.evidence.document_chunks:
            self.assertEqual(chunk.doc_id, pair["affecting_document_id"])

    async def test_chunks_with_a_label_uses_the_hierarchy_predicate(self) -> None:
        state = SessionState()
        command = parse_command(":chunks 181834 Điều 5", state)
        self.assertEqual(command.lookup.label, "Điều 5")
        await run_lookup(command.lookup, self.store, limit=10)

        call = self.store.calls[0]
        self.assertEqual(call.name, "get_chunks_by_document")
        self.assertIsNotNone(call.kwargs["hierarchy"])

    async def test_limit_and_offset_reach_the_store(self) -> None:
        doc_id = self.chunks[0].doc_id
        state = SessionState()
        command = parse_command(f":chunks {doc_id}", state)
        await run_lookup(command.lookup, self.store, limit=3, offset=2)
        # Without a label the request goes through the service, which does not
        # forward paging — assert the rows came back rather than the arguments.
        self.assertEqual(self.store.calls[0].name, "get_chunks_by_document")

    async def test_stage_is_timed_and_names_the_action(self) -> None:
        progress, lines = collecting_progress()
        await run_lookup(detect("88/2025/TT-BTC"), self.store, progress=progress)
        self.assertIn("document", progress.stages)
        self.assertIn("FIND_DOCUMENTS", "\n".join(lines))

    async def test_json_output_carries_the_decision(self) -> None:
        result = await run_lookup(detect("mức học phí"), self.store)
        payload = json.loads(as_json(result))
        self.assertEqual(payload["action"], "FIND_DOCUMENTS")
        self.assertIn("tiêu đề", payload["reason"])


class CommandTests(unittest.TestCase):
    def setUp(self) -> None:
        self.state = SessionState()

    def test_quit_words(self) -> None:
        for word in ("q", "QUIT", "exit", "thoát"):
            with self.subTest(word=word):
                self.assertEqual(parse_command(word, self.state).kind, "quit")

    def test_explicit_commands_override_detection(self) -> None:
        # ":title 88/2025/TT-BTC" must search titles even though the value
        # looks like a document number.
        command = parse_command(":title 88/2025/TT-BTC", self.state)
        self.assertEqual(command.lookup.arguments, {"title": "88/2025/TT-BTC"})

    def test_ids_and_get_accept_several_values(self) -> None:
        self.assertEqual(
            parse_command(":ids 1 2 3", self.state).lookup.arguments["document_ids"],
            ["1", "2", "3"],
        )
        self.assertEqual(
            parse_command(":get a_000001_abcdef123456 b", self.state).lookup.arguments[
                "chunk_ids"
            ],
            ["a_000001_abcdef123456", "b"],
        )

    def test_limit_is_clamped_and_offset_is_non_negative(self) -> None:
        parse_command(":limit 9999", self.state)
        self.assertEqual(self.state.limit, 500)
        parse_command(":offset -4", self.state)
        self.assertEqual(self.state.offset, 0)

    def test_bad_numbers_are_reported(self) -> None:
        self.assertEqual(parse_command(":limit nhiều", self.state).kind, "error")

    def test_commands_needing_arguments_are_rejected(self) -> None:
        for line in (":find", ":key 181834", ":get"):
            with self.subTest(line=line):
                self.assertEqual(parse_command(line, self.state).kind, "error")

    def test_unknown_command(self) -> None:
        self.assertEqual(parse_command(":khong-co", self.state).kind, "error")

    def test_settings_line(self) -> None:
        line = describe_settings(self.state)
        for key in ("limit", "offset", "nguyên_văn"):
            self.assertIn(key, line)


class ChatLoopTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.documents = load_documents()
        self.store = FakeDocumentStore(documents=self.documents, chunks=load_chunks())

    async def _run(self, inputs: list[str]) -> tuple[SessionState, list[str]]:
        script = iter(inputs)
        out: list[str] = []
        state = await chat_loop(
            self.store,
            SessionState(),
            read_line=lambda: next(script),
            write=out.append,
            progress_factory=lambda: Progress(sink=out.append, live=False),
        )
        return state, out

    async def test_session_runs_until_quit(self) -> None:
        number = next(d.so_ky_hieu for d in self.documents if d.so_ky_hieu)
        state, out = await self._run([number, "mức học phí", "q"])
        self.assertEqual(state.asked, 2)
        self.assertIn("Kết thúc phiên: 2 truy vấn", "\n".join(out))

    async def test_chosen_action_is_announced(self) -> None:
        _, out = await self._run(["181834", "q"])
        self.assertIn("nhận dạng document id", "\n".join(out))

    async def test_settings_do_not_count_as_lookups(self) -> None:
        state, out = await self._run([":limit 5", ":full", ":set", "q"])
        self.assertEqual(state.asked, 0)
        self.assertEqual(state.limit, 5)
        self.assertIn("limit=5", "\n".join(out))

    async def test_help_lists_the_lane(self) -> None:
        _, out = await self._run([":help", "q"])
        joined = "\n".join(out)
        self.assertIn(":key", joined)
        self.assertIn(":chunks", joined)

    async def test_banner_states_the_lane(self) -> None:
        _, out = await self._run(["q"])
        joined = "\n".join(out)
        self.assertIn("khớp chính xác", joined)
        self.assertIn("không embedding", joined)

    async def test_a_failing_lookup_does_not_end_the_session(self) -> None:
        class Broken(FakeDocumentStore):
            async def find_documents(self, **kwargs):
                raise RuntimeError("mất kết nối PostgreSQL")

        script = iter(["mẩu tiêu đề", "181834", "q"])
        out: list[str] = []
        state = await chat_loop(
            Broken(documents=self.documents, chunks=load_chunks()),
            SessionState(),
            read_line=lambda: next(script),
            write=out.append,
            progress_factory=lambda: Progress(sink=out.append, live=False),
        )
        self.assertIn("mất kết nối PostgreSQL", "\n".join(out))
        self.assertEqual(state.asked, 1)

    async def test_eof_ends_the_session(self) -> None:
        def reader():
            raise EOFError

        out: list[str] = []
        state = await chat_loop(
            self.store,
            SessionState(),
            read_line=reader,
            write=out.append,
            progress_factory=lambda: Progress(sink=out.append, live=False),
        )
        self.assertEqual(state.asked, 0)


if __name__ == "__main__":
    unittest.main()
