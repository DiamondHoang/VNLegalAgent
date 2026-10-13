"""Dấu nháy đơn Excel trong ``so_ky_hieu``, đo trên cơ sở dữ liệu thật.

Test đơn vị chạy trên fake; chỉ test này chứng minh được câu SQL. Nếu ai đó
bỏ ``btrim(ltrim(btrim(...)))`` khỏi ``FIND_DOCUMENTS_BASE``, hai khẳng định
dưới đây hỏng ngay.
"""

from __future__ import annotations

import unittest

from vnlegalagent.infrastructure.postgres.connection import create_connection_pool
from vnlegalagent.infrastructure.postgres.document_store import PostgresDocumentStore

from tests.integration.support import integration, postgres_settings

#: Đếm trên ảnh dữ liệu 2026-09-24. Con số này là lý do câu truy vấn phải
#: chuẩn hoá: 587 văn bản mang số có dấu nháy dẫn đầu.
EXPECTED_APOSTROPHE_ROWS = 587

#: 21 văn bản của 21 địa phương khác nhau cùng mang số này; 8 trong số đó lưu
#: kèm dấu nháy. Trước khi sửa, gõ bản sạch chỉ ra 13 bản và im lặng bỏ 8.
SHARED_NUMBER = "01/2025/QĐ-UBND"
SHARED_TOTAL = 21
SHARED_APOSTROPHE = 8

#: Một trong 9 văn bản mà trước khi sửa không có cách nào gõ tới: không văn
#: bản nào khác mang số này ở dạng sạch.
UNREACHABLE_NUMBER = "28/2025/QĐ-UBNDQ"
UNREACHABLE_ID = "180696"


@integration
class SoKyHieuApostropheIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.pool = await create_connection_pool(postgres_settings())
        self.store = PostgresDocumentStore(self.pool)

    async def asyncTearDown(self) -> None:
        await self.pool.close()

    async def test_snapshot_still_carries_the_excel_apostrophes(self) -> None:
        async with self.pool.acquire() as connection:
            count = await connection.fetchval(
                "SELECT count(*) FROM documents WHERE so_ky_hieu LIKE $1", "'%"
            )
        self.assertEqual(count, EXPECTED_APOSTROPHE_ROWS)

    async def test_clean_number_returns_the_apostrophe_rows_too(self) -> None:
        found = await self.store.find_documents(so_ky_hieu=SHARED_NUMBER)
        self.assertEqual(len(found), SHARED_TOTAL)
        self.assertEqual(
            sum(1 for d in found if (d.so_ky_hieu or "").startswith("'")),
            SHARED_APOSTROPHE,
            "câu truy vấn lại so khớp thô: 8 văn bản bị bỏ sót trong im lặng",
        )

    async def test_apostrophe_number_returns_the_clean_rows_too(self) -> None:
        found = await self.store.find_documents(so_ky_hieu="'" + SHARED_NUMBER)
        self.assertEqual(len(found), SHARED_TOTAL)

    async def test_otherwise_unreachable_document_is_reachable(self) -> None:
        found = await self.store.find_documents(so_ky_hieu=UNREACHABLE_NUMBER)
        self.assertEqual([d.id for d in found], [UNREACHABLE_ID])

    async def test_normalisation_does_not_loosen_the_match(self) -> None:
        # Cắt dấu nháy là tất cả những gì được phép nới.
        found = await self.store.find_documents(so_ky_hieu="01/2025/QD-UBND")
        self.assertEqual(found, [])


if __name__ == "__main__":
    unittest.main()
