"""Dấu nháy đơn còn sót lại từ bản xuất Excel trong ``so_ky_hieu``.

587/11.337 giá trị ``so_ky_hieu`` trong bộ dữ liệu mở đầu bằng ``'``. Khi
``find_documents`` so khớp thô, 9 văn bản không còn cách nào gõ tới, và tệ
hơn: 578 văn bản khác vẫn "tìm thấy" một văn bản *khác* mang đúng số ấy —
của tỉnh khác — rồi im lặng bỏ sót bản có dấu nháy.

Fixture ở đây là 21 văn bản thật cùng mang số ``01/2025/QĐ-UBND`` (13 bản
sạch, 8 bản có dấu nháy) cộng một ca không-thể-gõ-tới, lấy nguyên từ
``data/export/metadata.json``.
"""

from __future__ import annotations

import json
import unittest

from vnlegalagent.retrieval.document.collector import EvidenceCollector
from vnlegalagent.retrieval.document.tools import document_retrieval_tools

from tests.unit.retrieval.fakes import FakeDocumentStore, load_documents

FIXTURE = "member_a_apostrophe_documents.json"
SHARED_NUMBER = "01/2025/QĐ-UBND"
UNREACHABLE_NUMBER = "28/2025/QĐ-UBNDQ"


class SoKyHieuApostropheTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.documents = load_documents(FIXTURE)
        self.store = FakeDocumentStore(documents=self.documents)

    def test_fixture_holds_both_spellings(self) -> None:
        # Nếu fixture mất một trong hai dạng thì các test dưới không còn
        # chứng minh được gì nữa.
        raw = [d.so_ky_hieu for d in self.documents]
        self.assertEqual(sum(1 for v in raw if v and v.startswith("'")), 9)
        self.assertEqual(sum(1 for v in raw if v and not v.startswith("'")), 13)

    async def test_clean_number_finds_apostrophe_rows_too(self) -> None:
        found = await self.store.find_documents(so_ky_hieu=SHARED_NUMBER)
        self.assertEqual(len(found), 21)
        self.assertEqual(
            sum(1 for d in found if d.so_ky_hieu.startswith("'")),
            8,
            "gõ số sạch vẫn bỏ sót các bản có dấu nháy",
        )

    async def test_apostrophe_number_finds_clean_rows_too(self) -> None:
        found = await self.store.find_documents(so_ky_hieu="'" + SHARED_NUMBER)
        self.assertEqual(len(found), 21)

    async def test_otherwise_unreachable_document_is_reachable(self) -> None:
        found = await self.store.find_documents(so_ky_hieu=UNREACHABLE_NUMBER)
        self.assertEqual([d.id for d in found], ["180696"])

    async def test_tool_layer_sees_the_same_rows(self) -> None:
        collector = EvidenceCollector()
        tools = {t.name: t for t in document_retrieval_tools(self.store, collector)}
        payload = json.loads(
            await tools["find_documents"].ainvoke({"so_ky_hieu": SHARED_NUMBER})
        )
        self.assertEqual(payload["count"], 21)

    async def test_a_different_number_is_still_rejected(self) -> None:
        # Chuẩn hoá chỉ được cắt dấu nháy, không được nới lỏng phép so khớp.
        found = await self.store.find_documents(so_ky_hieu="02/2025/QĐ-UBND")
        self.assertEqual(found, [])


if __name__ == "__main__":
    unittest.main()
