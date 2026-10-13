"""Công tắc agent của CLI lane document.

Hai điều được kiểm ở đây, và cả hai đều là để phép đối chứng còn dùng được:

* lệnh ":" luôn chạy tất định, kể cả khi agent đang bật — chúng là đường
  chuẩn để biết câu trả lời ĐÚNG là gì, nên không được đổi hành vi theo công
  tắc;
* model chỉ được dựng khi agent thật sự chạy, không phải lúc mở phiên.
"""

from __future__ import annotations

import unittest

from vnlegalagent.contracts import DocumentEvidence
from vnlegalagent.retrieval.console import Progress
from vnlegalagent.retrieval.document.agent import AgentRun
from vnlegalagent.retrieval.document_cli import (
    SessionState,
    chat_loop,
    describe_settings,
    parse_command,
)

from tests.unit.retrieval.fakes import FakeDocumentStore, load_chunks, load_documents


class AgentToggleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.state = SessionState()

    def test_agent_defaults_to_off(self) -> None:
        self.assertFalse(self.state.agent)

    def test_agent_on_and_off(self) -> None:
        parse_command(":agent on", self.state)
        self.assertTrue(self.state.agent)
        parse_command(":agent off", self.state)
        self.assertFalse(self.state.agent)

    def test_agent_rejects_anything_else(self) -> None:
        command = parse_command(":agent maybe", self.state)
        self.assertEqual(command.kind, "error")
        self.assertFalse(self.state.agent)

    def test_settings_line_shows_the_switch(self) -> None:
        self.assertIn("agent=tắt", describe_settings(self.state))
        self.state.agent = True
        self.assertIn("agent=bật", describe_settings(self.state))

    def test_free_text_is_not_forced_but_colon_commands_are(self) -> None:
        self.assertFalse(parse_command("336/2025/NĐ-CP", self.state).forced)
        self.assertFalse(parse_command("xử phạt đường bộ", self.state).forced)
        for line in (":find 336/2025/NĐ-CP", ":title xử phạt", ":ids 185666",
                     ":get a_000000_0", ":chunks 185666 Điều 3", ":key 185666 cảnh cáo"):
            with self.subTest(line=line):
                self.assertTrue(parse_command(line, self.state).forced, line)


class FakeAgent:
    def __init__(self) -> None:
        self.questions: list[str] = []

    async def run_question(self, question: str) -> AgentRun:
        self.questions.append(question)
        return AgentRun(
            evidence=DocumentEvidence(documents=[], document_chunks=[]),
            tool_calls=["find_documents"],
            reasoning="vì đây là bản giả",
        )


class ChatLoopRoutingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.store = FakeDocumentStore(documents=load_documents(), chunks=load_chunks())
        self.agent = FakeAgent()
        self.built = 0

    def factory(self):
        self.built += 1
        return self.agent

    async def drive(self, lines: list[str], *, agent: bool) -> list[str]:
        out: list[str] = []
        script = iter(lines + ["q"])
        await chat_loop(
            self.store,
            SessionState(agent=agent),
            read_line=lambda: next(script),
            write=out.append,
            progress_factory=lambda: Progress(live=False),
            agent_factory=self.factory,
        )
        return out

    async def test_model_is_not_built_when_the_switch_is_off(self) -> None:
        await self.drive(["336/2025/NĐ-CP"], agent=False)
        self.assertEqual(self.built, 0, "dựng model khi không ai bật agent")
        self.assertEqual(self.agent.questions, [])

    async def test_free_text_goes_to_the_agent_when_the_switch_is_on(self) -> None:
        await self.drive(["nghị định nào phạt vượt đèn đỏ"], agent=True)
        self.assertEqual(self.agent.questions, ["nghị định nào phạt vượt đèn đỏ"])

    async def test_colon_commands_stay_deterministic_with_the_switch_on(self) -> None:
        """Đường đối chứng phải miễn nhiễm với công tắc.

        Nếu ":find" cũng đi qua agent thì không còn cách nào biết kết quả đúng
        là gì, và toàn bộ việc bật/tắt để so sánh trở nên vô nghĩa.
        """
        await self.drive([":find 336/2025/NĐ-CP"], agent=True)
        self.assertEqual(self.agent.questions, [])
        self.assertIn("find_documents", self.store.call_names)

    async def test_switch_can_flip_inside_one_session(self) -> None:
        await self.drive(
            ["336/2025/NĐ-CP", ":agent on", "cùng câu hỏi đó", ":agent off", "336/2025/NĐ-CP"],
            agent=False,
        )
        self.assertEqual(self.agent.questions, ["cùng câu hỏi đó"])
        self.assertEqual(self.built, 1, "model chỉ dựng một lần cho cả phiên")


if __name__ == "__main__":
    unittest.main()
