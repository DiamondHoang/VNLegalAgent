"""Ngữ cảnh khoản đầu của Điều: ghim đúng liều đã đo.

Liều chốt là 1 khoản / 250 ký tự / chỉ chunk ngắn hơn 200 ký tự. Ba liều cao
hơn đều đã đo và đều thua, nên mấy test dưới đây ghim từng điều kiện một —
nới bất kỳ cái nào cũng là đổi sang một phương pháp chưa đo.
"""

from __future__ import annotations

import unittest

from vnlegalagent.contracts.agents import DocumentChunk
from vnlegalagent.agents.hybrid_retrieval.parent_context import (
    PARENT_CHARS,
    PARENT_MAX_LEN,
    PARENT_SIBLINGS,
    dieu_heading,
    dieu_label,
    needs_context,
    parent_contexts,
)
from vnlegalagent.agents.hybrid_retrieval.rerank import build_rerank_text

DIEU_4 = {
    "chương": {
        "nhãn": "Chương I",
        "điều": {
            "nhãn": "Điều 4",
            "tiêu_đề": "Trách nhiệm quản lý",
            "khoản": {"nhãn": "Khoản 2"},
        },
    }
}


def chunk(chunk_id: str, text: str, *, doc_id: str = "d1", path=DIEU_4) -> DocumentChunk:
    return DocumentChunk(
        id=1, qdrant_id=f"q-{chunk_id}", chunk_id=chunk_id, doc_id=doc_id,
        chunk_type=None, hierarchy_path=path, content_text=text,
    )


class FakeReader:
    """Kho giả, ghi lại đúng những gì nó được hỏi."""

    def __init__(self, data: dict[tuple[str, str], list[tuple[str, str]]]) -> None:
        self.data = data
        self.calls: list[tuple[list[tuple[str, str]], int]] = []

    async def get_first_clauses_of_dieu(
        self, keys: list[tuple[str, str]], *, limit: int
    ) -> list[list[tuple[str, str]]]:
        self.calls.append((list(keys), limit))
        return [list(self.data.get(key, []))[:limit] for key in keys]


class LabelTests(unittest.TestCase):
    def test_the_dieu_is_found_under_a_chapter(self) -> None:
        self.assertEqual(dieu_label(DIEU_4), "Điều 4")
        self.assertEqual(dieu_heading(DIEU_4), "Điều 4. Trách nhiệm quản lý")

    def test_a_dieu_at_the_root_is_found_too(self) -> None:
        # 239.265 chunk bắt đầu thẳng ở ``điều``, không có chương nào trên.
        path = {"điều": {"nhãn": "Điều 1"}}
        self.assertEqual(dieu_label(path), "Điều 1")
        self.assertEqual(dieu_heading(path), "Điều 1")

    def test_a_chunk_outside_any_dieu_has_no_key(self) -> None:
        self.assertEqual(dieu_label({}), "")
        self.assertEqual(dieu_label({"chương": {"nhãn": "Chương I"}}), "")


class NeedsContextTests(unittest.TestCase):
    def test_the_threshold_is_the_one_that_was_measured(self) -> None:
        self.assertEqual(PARENT_MAX_LEN, 200)
        self.assertEqual(PARENT_SIBLINGS, 1)
        self.assertEqual(PARENT_CHARS, 250)

    def test_short_in_long_out(self) -> None:
        """Phát ngữ cảnh cho MỌI chunk là nhánh tệ nhất cho tầng B.

        (+14/−40 ở k=1: gold dài tự bị pha loãng.) Nên điều kiện này không
        phải tối ưu hoá, nó là điều kiện để phương pháp còn đúng dấu.
        """
        self.assertTrue(needs_context(chunk("c1", "x" * 199)))
        self.assertFalse(needs_context(chunk("c1", "x" * 200)))


class ParentContextsTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_chunk_is_not_its_own_context(self) -> None:
        # c1 đứng đầu Điều, nên nó nằm ngay trong kết quả kho trả về.
        reader = FakeReader(
            {("d1", "Điều 4"): [("c1", "Chính nó"), ("c2", "Khoản bên cạnh")]}
        )

        out = await parent_contexts([chunk("c1", "ngắn")], reader)

        self.assertEqual(out, {"c1": "Khoản bên cạnh"})

    async def test_it_asks_for_one_more_than_it_keeps(self) -> None:
        # Chính chunk đang xét thường là một trong những khoản đầu, nên phải
        # lấy dư một chỗ rồi mới loại nó ra.
        reader = FakeReader({("d1", "Điều 4"): [("c0", "Khoản đầu")]})

        await parent_contexts([chunk("c1", "ngắn")], reader)

        self.assertEqual(reader.calls[0][1], PARENT_SIBLINGS + 1)

    async def test_one_question_per_dieu_not_per_candidate(self) -> None:
        reader = FakeReader({("d1", "Điều 4"): [("c0", "Khoản đầu")]})

        await parent_contexts(
            [chunk("c1", "ngắn"), chunk("c2", "ngắn"), chunk("c3", "ngắn")], reader
        )

        self.assertEqual(len(reader.calls), 1)
        self.assertEqual(reader.calls[0][0], [("d1", "Điều 4")])

    async def test_a_long_chunk_is_never_asked_about(self) -> None:
        reader = FakeReader({("d1", "Điều 4"): [("c0", "Khoản đầu")]})

        out = await parent_contexts([chunk("c1", "x" * 500)], reader)

        self.assertEqual(out, {})
        self.assertEqual(reader.calls, [])

    async def test_the_only_clause_of_a_dieu_gets_no_entry(self) -> None:
        # Không có mục rỗng: người gọi chỉ cần kiểm tra sự tồn tại.
        reader = FakeReader({("d1", "Điều 4"): [("c1", "Chính nó")]})

        self.assertEqual(await parent_contexts([chunk("c1", "ngắn")], reader), {})

    async def test_the_budget_is_applied(self) -> None:
        reader = FakeReader({("d1", "Điều 4"): [("c0", "y" * 400)]})

        out = await parent_contexts([chunk("c1", "ngắn")], reader)

        self.assertEqual(len(out["c1"]), PARENT_CHARS)


class RenderedShapeTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_string_matches_the_experiment(self) -> None:
        """Chuỗi này là thứ đã cho ra R@1 0,491. Lệch một ký tự là mất số đo."""
        text = build_rerank_text(
            chunk("c1", "Đơn vị sự nghiệp công lập;"),
            doc_title="Nghị định số 1/2026/NĐ-CP",
            parent_context="Đối tượng áp dụng gồm:",
        )

        self.assertEqual(
            text,
            "Nghị định số 1/2026/NĐ-CP › Đơn vị sự nghiệp công lập;"
            "  ⟦điều: Điều 4. Trách nhiệm quản lý · Đối tượng áp dụng gồm:⟧",
        )

    async def test_the_provision_comes_before_the_context(self) -> None:
        # Chạm trần token thì thứ bị cắt phải là ngữ cảnh, không phải bằng chứng.
        text = build_rerank_text(
            chunk("c1", "NGUYÊN VĂN"), parent_context="NGỮ CẢNH"
        )
        self.assertLess(text.index("NGUYÊN VĂN"), text.index("NGỮ CẢNH"))

    async def test_a_long_chunk_ignores_a_context_handed_to_it(self) -> None:
        text = build_rerank_text(chunk("c1", "x" * 500), parent_context="NGỮ CẢNH")
        self.assertNotIn("NGỮ CẢNH", text)


if __name__ == "__main__":
    unittest.main()
