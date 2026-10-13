"""``run_question``: model tự chọn tool từ một câu hỏi tự nhiên.

Khác ``test_agent_run.py``, nơi request đã nêu sẵn action và LLM chỉ còn việc
thu hẹp. Ở đây quyết định thuộc về model, nên thứ cần kiểm là chính cái quyết
định đó: nó gọi tool nào, theo thứ tự nào, và chuyện gì xảy ra khi nó không
gọi gì cả.

``ScriptedChatModel`` bỏ qua ``tool_choice`` y như ``ChatOllama``, nên đường
"model kết thúc bằng văn bản thường, structured_response là None" — đã quan
sát 5/5 lần ở lane semantic — chạy được ở đây mà không cần model thật.
"""

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from vnlegalagent.retrieval.document.agent import (
    _DOCUMENT_NUMBER,
    PREFETCH_SATURATED_PREVIEW,
    LegalDocumentRetrievalAgent,
)
from vnlegalagent.retrieval.document.collector import EvidenceCollector
from vnlegalagent.retrieval.document.tools import (
    DEFAULT_MAX_TOOL_CALLS,
    document_retrieval_tools,
)

from tests.unit.retrieval.fakes import (
    FakeDocumentStore,
    ScriptedChatModel,
    load_chunks,
    load_documents,
)


def call(name: str, **args) -> dict:
    return {"tool_calls": [{"name": name, "args": args}]}


class RunQuestionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.documents = load_documents()
        self.chunks = load_chunks()
        self.store = FakeDocumentStore(documents=self.documents, chunks=self.chunks)

    def agent(self, script: list[dict], **kwargs) -> LegalDocumentRetrievalAgent:
        return LegalDocumentRetrievalAgent(
            ScriptedChatModel(script=script), self.store, **kwargs
        )

    # -- quyết định đã phê duyệt: không có dự phòng tất định ---------------

    async def test_no_tool_call_and_nothing_prefetched_returns_empty(self) -> None:
        """Model không gọi tool, tra sẵn cũng không ra gì -> rỗng kèm lý do.

        Không chạy lại bằng detect(). Đây là quyết định có chủ ý: dự phòng
        tất định sẽ che đúng thứ bộ đối chứng sinh ra để đo — tỷ lệ model
        chọn đúng tool — bằng cách biến một lần chọn hỏng thành một kết quả
        trông bình thường.
        """
        agent = self.agent([{"content": "Tôi nghĩ là nghị định 100."}])
        run = await agent.run_question("zzzz jjjj wwww ffff qqqq")

        self.assertEqual(run.evidence.documents, [])
        self.assertEqual(run.evidence.document_chunks, [])
        self.assertEqual(run.tool_calls, [], "tra sẵn không phải model gọi")
        self.assertIsNotNone(run.note, "phải nói vì sao rỗng, không im lặng")

    async def test_prefetch_answers_even_when_the_model_calls_nothing(self) -> None:
        """Tra sẵn bằng nguyên văn câu hỏi là bằng chứng thật, không vứt đi.

        Trước khi có tra sẵn, "model không gọi tool" đồng nghĩa "không có
        dòng nào". Giờ thì không còn: hệ thống đã tra. Trả rỗng ở đây là
        vứt đi một kết quả thật — nhưng ghi chú vẫn phải nói rõ câu trả lời
        dựa hoàn toàn vào lần tra tự động.
        """
        # 24 ký tự đầu của tiêu đề là 'Thông tư số 88/2025/TT-B' — có số ký
        # hiệu, nên tra sẵn bị chặn cửa và test đo nhầm. Lấy mảnh KHÔNG có
        # số ký hiệu, và khẳng định luôn điều kiện đó.
        document = self.documents[0]
        fragment = document.title[60:100]
        self.assertIsNone(
            _DOCUMENT_NUMBER.search(fragment),
            "mảnh dùng để thử tra sẵn không được chứa số ký hiệu",
        )

        # Model không gọi tool tra cứu nào, chỉ chốt id — mà id ấy chỉ có
        # thể đến từ lần tra sẵn.
        run = await self.agent([
            call("SelectedEvidenceIds", document_ids=[document.id]),
        ]).run_question(fragment)

        self.assertEqual(run.tool_calls, [], "tra sẵn không tính vào trần")
        self.assertEqual(run.model_calls, [], "model thật sự không gọi gì")
        self.assertTrue(
            any(c.name == "find_documents" for c in run.trace),
            "lần tra tự động vẫn phải hiện trong dấu vết",
        )
        self.assertEqual(
            [d.id for d in run.evidence.documents],
            [document.id],
            "bằng chứng từ lần tra sẵn không được vứt đi",
        )
        self.assertIn("tra tự động", run.note or "")

    async def test_a_document_number_skips_the_title_prefetch(self) -> None:
        """Ném cả câu vào thang nấc tiêu đề khi đã có số ký hiệu là vô ích.

        Nấc SIMILARITY tốn tới 334 ms trên 11.337 tiêu đề để trả về rác.
        """
        await self.agent([{"content": "x"}]).run_question(
            "điều 4 của 76/2025/TT-BNNMT quy định gì"
        )
        self.assertEqual(self.store.call_names, [], "không được chạm CSDL")

        self.store.calls.clear()
        await self.agent([{"content": "x"}]).run_question("quyết định 4562/QĐ-UBND")
        self.assertEqual(self.store.call_names, [], "thiếu năm vẫn là số ký hiệu")

    async def test_a_settled_document_blocks_a_second_title_search(self) -> None:
        """Đã xác định xong thì tool phải CHẶN, không phải dặn model đừng làm.

        Đo được: 28 câu có lần tra sẵn ra đúng một văn bản ở nấc EXACT hoặc
        FOLDED. 14 lần model dùng luôn thì đúng 14/14; 14 lần nó đi tìm lại
        thì chỉ đúng 11/14 — và ba câu hỏng ấy là toàn bộ số câu sai còn
        lại của nhóm. Một dòng prompt chỉ thuyết phục được nửa số lần, nên
        ràng buộc phải nằm ở tool.
        """
        document = self.documents[0]
        fragment = document.title[60:100]
        self.assertEqual(
            len(await self.store.find_documents(title=fragment)),
            1,
            "mảnh này phải định danh được đúng một văn bản",
        )

        run = await self.agent([
            call("find_documents", title="một cụm khác hẳn"),
            call("SelectedEvidenceIds", document_ids=[document.id]),
        ]).run_question(fragment)

        step = run.model_calls[0]
        self.assertTrue(step.notes.get("settled"), "lượt tìm lại phải bị chặn")
        self.assertEqual(
            [d.id for d in run.evidence.documents],
            [document.id],
            "chặn xong vẫn phải trả lại đúng văn bản đã xác định",
        )

    async def test_a_saturated_page_is_shown_but_never_settled(self) -> None:
        """Chạm trần: vẫn đưa cho model, nhưng không được coi là xác định.

        Bản đầu vứt cả trang bão hoà đi. Sai — "không định danh được" khác
        "không chứa thông tin": cả 5 câu còn sai của bộ đối chứng đều có
        bản vàng nằm trong 5 hạng đầu của chính trang bị vứt ấy. Nhưng nó
        cũng không được bật khoá ``settled``: khoá là dành cho đúng một
        dòng khớp chuỗi con thật, không phải cho một trang bị cắt.
        """
        collector = EvidenceCollector()
        agent = self.agent([{"content": "x"}])
        # Fixture chỉ có 10 văn bản nên không thể chạm trần 50; hạ trần
        # xuống để nhánh ấy chạy được thật thay vì chỉ đọc bằng mắt.
        with patch(
            "vnlegalagent.retrieval.document.title_ladder."
            "DEFAULT_LADDER_LIMIT",
            2,
        ):
            block = await agent._prefetch_title(
                "Sửa đổi, bổ sung một số điều của ", collector
            )

        self.assertIsNotNone(block, "trang bão hoà vẫn phải được đưa cho model")
        self.assertIn("CHẠM TRẦN", block)
        self.assertEqual(
            collector.settled_documents, [],
            "trang bị cắt không được khoá tool lại",
        )
        self.assertLessEqual(
            len(collector.documents), PREFETCH_SATURATED_PREVIEW,
            "chỉ đăng ký những dòng model thực sự nhìn thấy",
        )

    # -- chuỗi hai bước ----------------------------------------------------

    async def test_two_step_chain_resolves_the_document_before_its_provisions(self) -> None:
        """get_chunks_by_document cần id, mà id chỉ có từ find_documents.

        Đây là mẫu mà prompt phải dạy được; nếu model bỏ bước đầu thì không có
        gì để truyền vào bước sau.
        """
        document = self.documents[0]
        owned = [c for c in self.chunks if c.doc_id == document.id]
        self.assertTrue(owned, "cần ít nhất một điều khoản thuộc văn bản này")

        run = await self.agent([
            call("find_documents", so_ky_hieu=document.so_ky_hieu),
            call("get_chunks_by_document", document_ids=[document.id]),
            call("SelectedEvidenceIds", chunk_ids=[owned[0].chunk_id]),
        ]).run_question("điều đầu tiên của văn bản này quy định gì")

        self.assertEqual(
            run.tool_calls, ["find_documents", "get_chunks_by_document"]
        )
        self.assertEqual(
            [c.chunk_id for c in run.evidence.document_chunks], [owned[0].chunk_id]
        )

    # -- trần số lần gọi ---------------------------------------------------

    async def test_cap_stops_the_fifth_tool_call_without_killing_the_run(self) -> None:
        """Chạm trần thì tool từ chối, nhưng những gì đã thu vẫn được giữ.

        Ném ngoại lệ sẽ vứt bỏ bốn lần gọi hợp lệ trước đó, tệ hơn hẳn so với
        việc bảo model dừng lại và chốt bằng dữ liệu đang có.
        """
        document = self.documents[0]
        script = [call("find_documents", so_ky_hieu=document.so_ky_hieu)] * 6
        script.append({"content": "xong"})

        # Câu hỏi có số ký hiệu nên tra sẵn bị chặn cửa: phép đếm dưới đây
        # nói về lượt gọi của model, không lẫn ba truy vấn của thang nấc.
        run = await self.agent(script).run_question(
            "văn bản 88/2025/TT-BTC này là gì"
        )

        self.assertEqual(len(run.tool_calls), DEFAULT_MAX_TOOL_CALLS)
        self.assertEqual(
            len(self.store.call_names), DEFAULT_MAX_TOOL_CALLS,
            "lần gọi bị từ chối không được chạm tới cơ sở dữ liệu",
        )
        self.assertTrue(run.evidence.documents, "giữ lại những gì đã thu")

    async def test_cap_is_configurable(self) -> None:
        document = self.documents[0]
        script = [call("find_documents", so_ky_hieu=document.so_ky_hieu)] * 4
        script.append({"content": "xong"})

        run = await self.agent(script, max_tool_calls=2).run_question("x")
        self.assertEqual(len(run.tool_calls), 2)

    # -- structured output hỏng, đúng lỗi đã quan sát ----------------------

    async def test_plain_text_ending_keeps_every_collected_row(self) -> None:
        """Lỗi quan sát 5/5 lần ở lane semantic, tái hiện ở lane này.

        structured_response là None nên mất phần thu hẹp và mất `reasoning`,
        nhưng các dòng tool đã thu vẫn là dữ liệu thật từ PostgreSQL.
        """
        document = self.documents[0]
        run = await self.agent([
            call("find_documents", so_ky_hieu=document.so_ky_hieu),
            {"content": "Văn bản bạn cần là cái này."},
        ]).run_question("văn bản này là gì")

        self.assertTrue(run.evidence.documents)
        self.assertIsNone(run.reasoning, "không có structured output thì không có lý do")
        self.assertIsNotNone(run.note)
        self.assertEqual(run.tool_calls, ["find_documents"])

    # -- chống bịa đặt -----------------------------------------------------

    async def test_ids_no_tool_returned_are_dropped(self) -> None:
        document = self.documents[0]
        run = await self.agent([
            call("find_documents", so_ky_hieu=document.so_ky_hieu),
            call("SelectedEvidenceIds", document_ids=[document.id, "999999-bia-dat"]),
        ]).run_question("văn bản này là gì")

        self.assertEqual([d.id for d in run.evidence.documents], [document.id])
        self.assertIn("Bỏ 1", run.note or "")

    async def test_empty_selection_falls_back_to_everything_collected(self) -> None:
        document = self.documents[0]
        run = await self.agent([
            call("find_documents", so_ky_hieu=document.so_ky_hieu),
            call("SelectedEvidenceIds"),
        ]).run_question("văn bản này là gì")

        self.assertTrue(run.evidence.documents)
        self.assertIsNotNone(run.note)

    # -- reasoning đi tới được CLI ----------------------------------------

    async def test_reasoning_is_carried_out_of_the_agent(self) -> None:
        """CLI cần `reasoning` để in dòng "lý do"; DocumentEvidence không chở nổi.

        Đó là lý do run_question trả AgentRun chứ không trả DocumentEvidence:
        contracts/ là file của người phụ trách tích hợp, không sửa được.
        """
        document = self.documents[0]
        run = await self.agent([
            call("find_documents", so_ky_hieu=document.so_ky_hieu),
            call(
                "SelectedEvidenceIds",
                document_ids=[document.id],
                reasoning="chọn vì Chính phủ ban hành và còn hiệu lực",
            ),
        ]).run_question("văn bản này là gì")

        self.assertEqual(run.reasoning, "chọn vì Chính phủ ban hành và còn hiệu lực")
        self.assertIsNone(run.note, "lượt chạy sạch thì không có ghi chú")


class TraceTests(unittest.IsolatedAsyncioTestCase):
    """Dấu vết phải đọc được, không chỉ đếm được.

    Một lượt chạy thật cho ra bốn dòng "find_documents" giống hệt nhau. Không
    có tham số thì không biết model đang thử bốn cụm từ khác nhau hay đang
    lặp một truy vấn vô vọng — hai chuyện đòi hai cách sửa trái ngược.
    """

    def setUp(self) -> None:
        self.documents = load_documents()
        self.chunks = load_chunks()
        self.store = FakeDocumentStore(documents=self.documents, chunks=self.chunks)

    def agent(self, script: list[dict], **kwargs) -> LegalDocumentRetrievalAgent:
        return LegalDocumentRetrievalAgent(
            ScriptedChatModel(script=script), self.store, **kwargs
        )

    async def test_trace_keeps_arguments_and_row_counts(self) -> None:
        document = self.documents[0]
        run = await self.agent([
            call("find_documents", so_ky_hieu=document.so_ky_hieu),
            {"content": "xong"},
        ]).run_question("văn bản này là gì")

        self.assertEqual(len(run.model_calls), 1)
        step = run.model_calls[0]
        self.assertEqual(step.name, "find_documents")
        self.assertEqual(step.arguments, {"so_ky_hieu": document.so_ky_hieu})
        self.assertEqual(step.rows, 1)
        self.assertFalse(step.refused)
        self.assertIn(document.so_ky_hieu, step.describe())

    async def test_unset_arguments_are_dropped_but_zeros_are_kept(self) -> None:
        """Bỏ cái chưa đặt, giữ cái đã đặt — kể cả khi nó bằng 0.

        get_chunks_by_document có bảy tham số tuỳ chọn; in hết ra thì dấu vết
        dài gấp ba. Nhưng ``0 == False`` trong Python, nên một bộ lọc viết là
        ``v not in (None, False)`` sẽ nuốt mất cả ``limit=0`` — tham số làm
        thay đổi hẳn kết quả. Test này khoá lại ranh giới đó.
        """
        document = self.documents[0]
        run = await self.agent([
            call("get_chunks_by_document", document_ids=[document.id], dieu="Điều 1"),
            {"content": "xong"},
        ]).run_question("điều 1 nói gì")

        args = run.model_calls[0].arguments
        self.assertEqual(args["dieu"], "Điều 1")
        self.assertNotIn("chuong", args, "tham số không đặt thì không in")
        self.assertNotIn("no_hierarchy", args, "cờ tắt thì không in")
        self.assertIn("offset", args, "0 là giá trị thật, không phải 'chưa đặt'")
        self.assertEqual(args["offset"], 0)

    async def test_a_refused_call_shows_in_the_trace_but_not_in_the_count(self) -> None:
        """Model bị chặn khác hẳn model tự thấy đủ.

        Lần bị từ chối phải hiện ra để đọc, nhưng không được tính vào bộ đếm
        quyết định trần — tính thì một model cố chấp sẽ tự đẩy bộ đếm lên mãi.
        """
        document = self.documents[0]
        script = [call("find_documents", so_ky_hieu=document.so_ky_hieu)] * 4
        script.append({"content": "xong"})

        run = await self.agent(script, max_tool_calls=2).run_question("x")

        self.assertEqual(len(run.tool_calls), 2, "trần vẫn là 2")
        calls = run.model_calls
        self.assertEqual(len(calls), 4, "cả bốn lần model định gọi đều hiện")
        self.assertEqual([t.refused for t in calls], [False, False, True, True])
        self.assertIn("bị trần từ chối", calls[-1].describe())


class AdapterErrorsReachTheModelTests(unittest.IsolatedAsyncioTestCase):
    """Lỗi do model gây ra phải quay về làm kết quả, không được giết lượt chạy.

    Bộ đối chứng bắt được: model truyền `ngay_ban_hanh` làm metadata filter,
    `UnknownMetadataField` ném ra và xuyên qua agent. Mà thông điệp của chính
    lỗi đó lại liệt kê các khoá hợp lệ — vô dụng nếu model không đọc được.
    """

    def setUp(self) -> None:
        self.store = FakeDocumentStore(documents=load_documents(), chunks=load_chunks())

    async def test_bad_metadata_filter_comes_back_as_a_tool_result(self) -> None:
        collector = EvidenceCollector()
        tools = {t.name: t for t in document_retrieval_tools(self.store, collector)}
        out = await tools["find_documents"].ainvoke(
            {"title": "x", "metadata_filters": {"ngay_ban_hanh": "2025-01-01"}}
        )
        payload = json.loads(out)
        self.assertIn("error", payload)
        self.assertIn("ngay_ban_hanh", payload["error"])
        self.assertIn("loai_loi", payload)

    async def test_the_agent_survives_and_can_retry(self) -> None:
        document = self.store.documents[0]
        agent = LegalDocumentRetrievalAgent(
            ScriptedChatModel(script=[
                call("find_documents", title="x",
                     metadata_filters={"ngay_ban_hanh": "2025-01-01"}),
                call("find_documents", so_ky_hieu=document.so_ky_hieu),
                call("SelectedEvidenceIds", document_ids=[document.id]),
            ]),
            self.store,
        )
        run = await agent.run_question("thử lại sau khi lọc sai")
        self.assertEqual([d.id for d in run.evidence.documents], [document.id])
        self.assertEqual(len(run.tool_calls), 2, "lần gọi hỏng vẫn được tính")


if __name__ == "__main__":
    unittest.main()
