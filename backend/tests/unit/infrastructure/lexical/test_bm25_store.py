"""BM25 trong tiến trình: ghim tách từ, quy tắc doc_id, và tham số đã đo."""

from __future__ import annotations

import json
import os
import tempfile
import unittest

from vnlegalagent.infrastructure.lexical.bm25_store import (
    DEFAULT_B,
    DEFAULT_INDEX_NAME,
    DEFAULT_K1,
    Bm25LexicalStore,
    doc_id_of,
)
from vnlegalagent.infrastructure.lexical.tokenizer import tokenize


class TokenizerTests(unittest.TestCase):
    def test_diacritics_survive_the_split(self) -> None:
        """Thiếu cờ UNICODE thì "điều" bị cắt thành "i" và "u"."""
        self.assertEqual(tokenize("Điều 5 của Nghị định"),
                         ["điều", "5", "của", "nghị", "định"])

    def test_two_spellings_of_the_same_syllable_normalise_together(self) -> None:
        # Dấu tổ hợp so với dấu dựng sẵn. Không NFC thì cùng một chữ thành
        # hai token khác nhau, và chỉ mục lệch với câu hỏi mà không báo gì.
        self.assertEqual(tokenize("vật"), tokenize("vật"))

    def test_syllables_not_words(self) -> None:
        # Tách âm tiết hỏng mềm: "vật tư" vẫn ăn được "vật" của tiêu đề.
        # underthesea thua có ý nghĩa thống kê (p = 0,001, qua Holm).
        self.assertEqual(tokenize("vật liệu xây dựng"),
                         ["vật", "liệu", "xây", "dựng"])


class DocIdTests(unittest.TestCase):
    def test_a_plain_uuid_doc_id(self) -> None:
        self.assertEqual(
            doc_id_of("a1fb2c90-6539-11f1-af62-0b752ffbc929_000003_951dc3ac9e72"),
            "a1fb2c90-6539-11f1-af62-0b752ffbc929",
        )

    def test_a_doc_id_that_itself_contains_an_underscore(self) -> None:
        """218 chunk trong kho như thế. ``split("_", 1)`` cắt nhầm tất cả."""
        self.assertEqual(
            doc_id_of("hhtquyetdinh_371_000000_92a65918da8c"), "hhtquyetdinh_371"
        )


class ParameterTests(unittest.TestCase):
    def test_the_measured_parameters(self) -> None:
        # b đã quét 0,3 / 0,5 / 0,75 / 1,0 — đơn điệu, 1,0 thắng.
        self.assertEqual(DEFAULT_K1, 0.9)
        self.assertEqual(DEFAULT_B, 1.0)
        # Bản chỉ nội dung cho đúng bằng dense thuần: lợi ích là ở TÊN.
        self.assertEqual(DEFAULT_INDEX_NAME, "bm25_title")


class MissingIndexTests(unittest.IsolatedAsyncioTestCase):
    def test_an_absent_index_reports_itself(self) -> None:
        # Thiếu chỉ mục thì hệ chạy một kênh — kém hơn, không hỏng.
        self.assertFalse(Bm25LexicalStore(index_dir="/khong/ton/tai").available())

    async def test_an_empty_query_never_touches_the_index(self) -> None:
        store = Bm25LexicalStore(index_dir="/khong/ton/tai")
        self.assertEqual((await store.search("  ")).matches, [])

    async def test_no_qualifying_document_returns_nothing(self) -> None:
        # ``doc_ids=[]`` nghĩa là "không văn bản nào hợp lệ". Cùng quy ước
        # với kênh vector.
        store = Bm25LexicalStore(index_dir="/khong/ton/tai")
        self.assertEqual((await store.search("abc", doc_ids=[])).matches, [])


try:
    import numpy as np
    from scipy import sparse
except ImportError:  # pragma: no cover
    sparse = None


@unittest.skipIf(sparse is None, "scipy chưa cài")
class ScoringTests(unittest.IsolatedAsyncioTestCase):
    """Chỉ mục đồ chơi, dựng đúng định dạng mà kịch bản thật ghi ra."""

    def setUp(self) -> None:
        self.dir = tempfile.mkdtemp()
        docs = {
            "d1_000000_aa": "nghị định vật liệu xây dựng",
            "d1_000001_bb": "quyết định này có hiệu lực",
            "hhtquyetdinh_371_000000_cc": "vật liệu nổ công nghiệp",
        }
        vocab: dict[str, int] = {}
        rows, cols, vals, lengths, ids = [], [], [], [], []
        for row, (chunk_id, text) in enumerate(docs.items()):
            tokens = tokenize(text)
            counts: dict[int, int] = {}
            for token in tokens:
                column = vocab.setdefault(token, len(vocab))
                counts[column] = counts.get(column, 0) + 1
            for column, count in counts.items():
                rows.append(row), cols.append(column), vals.append(float(count))
            lengths.append(len(tokens))
            ids.append(chunk_id)

        matrix = sparse.csr_matrix(
            (vals, (rows, cols)), shape=(len(docs), len(vocab)), dtype=np.float32
        )
        name = "bm25_title"
        sparse.save_npz(os.path.join(self.dir, f"{name}.npz"), matrix)
        np.save(os.path.join(self.dir, f"{name}.len.npy"),
                np.asarray(lengths, dtype=np.float32))
        for suffix, payload in (("vocab.json", vocab), ("ids.json", ids)):
            with open(os.path.join(self.dir, f"{name}.{suffix}"), "w",
                      encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False)
        self.store = Bm25LexicalStore(index_dir=self.dir)

    async def test_it_finds_the_matching_provision(self) -> None:
        result = await self.store.search("vật liệu xây dựng", top_k=5)
        self.assertEqual(result.matches[0].chunk_id, "d1_000000_aa")
        self.assertEqual(result.matches[0].rank, 1)

    async def test_a_lexical_candidate_carries_no_qdrant_id(self) -> None:
        result = await self.store.search("vật liệu", top_k=5)
        self.assertTrue(all(m.qdrant_id == "" for m in result.matches))

    async def test_doc_id_comes_from_the_chunk_id(self) -> None:
        result = await self.store.search("nổ công nghiệp", top_k=5)
        self.assertEqual(result.matches[0].doc_id, "hhtquyetdinh_371")

    async def test_a_provision_matching_nothing_is_left_out(self) -> None:
        # Điểm 0 giữ lại thì nó chiếm chỗ trong gói ứng viên bằng đúng số không.
        result = await self.store.search("vật liệu xây dựng", top_k=3)
        self.assertNotIn("d1_000001_bb", [m.chunk_id for m in result.matches])

    async def test_the_doc_id_filter_narrows_the_search(self) -> None:
        result = await self.store.search("vật liệu", doc_ids=["hhtquyetdinh_371"])
        self.assertEqual(
            [m.chunk_id for m in result.matches], ["hhtquyetdinh_371_000000_cc"]
        )


if __name__ == "__main__":
    unittest.main()
