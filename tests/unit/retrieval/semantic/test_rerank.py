"""Xếp lại hạng bằng cross-encoder: giữ đúng phương pháp đã đo.

Con số R@1 0,303 -> 0,440 (1.000 câu, ``experiments/fullscale/BEST.md``) đo
với một chuỗi đầu vào cụ thể: ``<tên văn bản> › <nguyên văn điều khoản>``,
KHÔNG tiền tố phân cấp. Lệch khỏi nó thì con số ấy không còn nói về thứ đang
chạy nữa, nên mấy test dưới đây ghim từng quy tắc một.
"""

from __future__ import annotations

import unittest

from vnlegalagent.contracts import (
    DocumentChunk,
    SemanticCandidate,
    SemanticCandidates,
)
from vnlegalagent.infrastructure.reranker import FixtureReranker
from vnlegalagent.retrieval.semantic.rerank import (
    RERANK_VARIANT,
    TITLE_SEPARATOR,
    build_rerank_text,
    rerank_candidates,
)

from tests.unit.retrieval.fakes import load_chunks


def candidate(rank: int, chunk_id: str, score: float) -> SemanticCandidate:
    return SemanticCandidate(
        rank=rank,
        qdrant_id=f"q-{chunk_id}",
        chunk_id=chunk_id,
        doc_id=chunk_id.split("_")[0],
        score=score,
    )


class BuildRerankTextTests(unittest.TestCase):
    def setUp(self) -> None:
        self.chunks = load_chunks()

    def test_the_separator_is_the_one_that_was_measured(self) -> None:
        # rerank_full.py dựng f"{title} › {text}". Lệch một dấu cách ở đây là
        # cross-encoder đọc một chuỗi khác với chuỗi đã cho ra 0,440.
        self.assertEqual(TITLE_SEPARATOR, " › ")
        self.assertEqual(RERANK_VARIANT, "V0")

    def test_the_document_title_actually_appears(self) -> None:
        """Mất tên văn bản là hỏng im lặng.

        Vẫn chạy, vẫn ra kết quả, chỉ là R@1 tụt từ 0,440 về 0,303 mà không
        có lỗi nào bật ra.
        """
        chunk = next(c for c in self.chunks if len(c.content_text) < 4000)

        text = build_rerank_text(chunk, doc_title="Nghị định số 1/2026/NĐ-CP")

        self.assertEqual(
            text, f"Nghị định số 1/2026/NĐ-CP › {chunk.content_text}"
        )

    def test_two_identical_chunks_in_different_documents_differ(self) -> None:
        """Đây là toàn bộ lý do tồn tại của tên văn bản.

        Câu "Quyết định này có hiệu lực thi hành kể từ ngày ký ban hành."
        xuất hiện không sai một ký tự ở 238 văn bản khác nhau. Không có tên
        văn bản thì cross-encoder nhận y hệt một chuỗi cho cả 238 và chấm
        chúng bằng điểm nhau.
        """
        boilerplate = "Quyết định này có hiệu lực thi hành kể từ ngày ký ban hành."
        a = DocumentChunk(
            id=1, qdrant_id="q1", chunk_id="c1", doc_id="d1", chunk_type=None,
            hierarchy_path={}, content_text=boilerplate,
        )
        b = a.model_copy(update={"chunk_id": "c2", "doc_id": "d2"})

        self.assertNotEqual(
            build_rerank_text(a, doc_title="QĐ 86/2026 phân cấp thẩm quyền PPP"),
            build_rerank_text(b, doc_title="QĐ 87/2026 bãi bỏ quy chế tài chính"),
        )

    def test_a_chunk_without_a_title_renders_as_bare_text(self) -> None:
        # KHÔNG chèn chuỗi giữ chỗ: một nhãn "(không rõ)" lặp hàng nghìn lần
        # là tín hiệu giả, và nó sẽ hiện ra trong bảng đo như khác biệt thật.
        bare = DocumentChunk(
            id=1, qdrant_id="q", chunk_id="c1", doc_id="d1",
            chunk_type=None, hierarchy_path={}, content_text="Nội dung",
        )
        self.assertEqual(build_rerank_text(bare), "Nội dung")
        self.assertEqual(build_rerank_text(bare, doc_title="   "), "Nội dung")

    def test_the_hierarchy_prefix_is_deliberately_absent(self) -> None:
        """Tiền tố phân cấp đã được đo và bị loại, không phải bị quên.

        Nó hoà với bản không tiền tố trong ±3 điểm R@1 trong khi đắt thêm
        43% ký tự. Test này đứng đây để việc thêm lại nó là một hành động có
        chủ ý chứ không phải một lần sửa vô tình.
        """
        chunk = DocumentChunk(
            id=1, qdrant_id="q", chunk_id="c1", doc_id="d1", chunk_type=None,
            hierarchy_path={"điều": {"nhãn": "Điều 1", "tiêu_đề": "Phạm vi"}},
            content_text="Nội dung",
        )

        self.assertEqual(build_rerank_text(chunk), "Nội dung")

    def test_content_is_capped_before_the_title_is_attached(self) -> None:
        # Cắt SAU khi gắn tên sẽ làm tên đẩy mất phần đuôi điều khoản, và hai
        # bản không còn so được với nhau.
        long_chunk = DocumentChunk(
            id=1, qdrant_id="q", chunk_id="c1", doc_id="d1", chunk_type=None,
            hierarchy_path={}, content_text="x" * 5000,
        )

        text = build_rerank_text(long_chunk, doc_title="Luật A", max_content_chars=100)

        self.assertEqual(text, "Luật A › " + "x" * 100)
        self.assertEqual(text.count("x"), 100)


class RerankCandidatesTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.chunks = load_chunks()[:4]
        self.candidates = SemanticCandidates(
            matches=[
                candidate(i, c.chunk_id, 1.0 - i / 10)
                for i, c in enumerate(self.chunks, start=1)
            ]
        )

    def texts(self) -> list[str]:
        return [build_rerank_text(c) for c in self.chunks]

    async def test_a_better_score_moves_a_candidate_up(self) -> None:
        texts = self.texts()
        reranker = FixtureReranker({texts[3]: 9.0}, default=0.0)

        result = await rerank_candidates(
            "câu hỏi", self.candidates, self.chunks, reranker
        )

        self.assertEqual(result.matches[0].chunk_id, self.chunks[3].chunk_id)
        self.assertEqual([m.rank for m in result.matches], [1, 2, 3, 4])

    async def test_the_new_score_is_written_so_rank_and_score_agree(self) -> None:
        """service._normalise() sắp xếp lại theo score giảm dần.

        Đổi thứ tự mà không ghi điểm mới thì bất kỳ lần chuẩn hoá nào sau đó
        cũng xoá sạch kết quả rerank — im lặng, và bảng đo sẽ chỉ nói
        "reranker không có tác dụng".
        """
        texts = self.texts()
        reranker = FixtureReranker({texts[3]: 9.0, texts[0]: -2.0}, default=0.0)

        result = await rerank_candidates(
            "câu hỏi", self.candidates, self.chunks, reranker
        )
        scores = [m.score for m in result.matches]

        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual(scores[0], 9.0)
        self.assertEqual(scores[-1], -2.0, "điểm cross-encoder có thể âm")

    async def test_ties_keep_the_retrieval_order(self) -> None:
        # Mọi điểm bằng nhau: thứ tự phải y nguyên, để một lượt chạy lặp lại
        # được và một khối điểm hoà không âm thầm đảo lộn.
        before = [m.chunk_id for m in self.candidates.matches]
        reranker = FixtureReranker({}, default=1.0)

        result = await rerank_candidates(
            "câu hỏi", self.candidates, self.chunks, reranker
        )

        self.assertEqual([m.chunk_id for m in result.matches], before)

    async def test_candidates_beyond_top_k_keep_their_retrieval_rank(self) -> None:
        """Cross-encoder chưa hề nhìn thấy phần đuôi, nên xáo nó là bịa.

        Chấm phần đuôi là "không tìm thấy" thì lại tâng bốc reranker bằng cách
        giấu đi phần recall mà nó vốn không có.
        """
        texts = self.texts()
        reranker = FixtureReranker({texts[2]: 9.0}, default=0.0)

        result = await rerank_candidates(
            "câu hỏi", self.candidates, self.chunks, reranker, top_k=2
        )
        ids = [m.chunk_id for m in result.matches]

        self.assertEqual(ids[2:], [self.chunks[2].chunk_id, self.chunks[3].chunk_id])

    async def test_a_candidate_with_no_chunk_is_not_guessed_at(self) -> None:
        # Thiếu chữ thì không chấm được. Đoán một điểm cho nó là bịa.
        orphan = candidate(5, "khong-co-trong-kho", 0.5)
        padded = SemanticCandidates(matches=[*self.candidates.matches, orphan])
        reranker = FixtureReranker({}, default=1.0)

        result = await rerank_candidates(
            "câu hỏi", padded, self.chunks, reranker
        )

        self.assertEqual(result.matches[-1].chunk_id, "khong-co-trong-kho")
        self.assertEqual(result.matches[-1].score, 0.5, "điểm cũ giữ nguyên")

    async def test_a_miscounted_score_list_is_refused(self) -> None:
        # Ghép lệch một ô là xáo nhầm toàn bộ, mà nhìn kết quả thì không thấy.
        class ShortReranker:
            async def score_pairs(self, pairs):
                return [1.0]

        with self.assertRaises(ValueError):
            await rerank_candidates(
                "câu hỏi", self.candidates, self.chunks, ShortReranker()
            )

    async def test_an_empty_question_changes_nothing(self) -> None:
        reranker = FixtureReranker({}, default=1.0)
        result = await rerank_candidates(
            "   ", self.candidates, self.chunks, reranker
        )
        self.assertEqual(result, self.candidates)


if __name__ == "__main__":
    unittest.main()
