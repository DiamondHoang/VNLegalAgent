"""Xếp lại hạng bằng cross-encoder: giữ đúng phương pháp đã đo.

Con số +4.792 (R@1 0,376 -> 0,450 trên 1.000 câu) đo với một phương pháp cụ
thể. Lệch khỏi nó thì con số ấy không còn nói về thứ đang chạy nữa, nên mấy
test dưới đây ghim từng quy tắc một.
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

    def test_the_hierarchy_prefix_actually_appears(self) -> None:
        """Nếu tiền tố biến mất thì arm R0_prefixed thành R0_plain.

        Đó là hỏng im lặng: vẫn chạy, vẫn ra kết quả, chỉ là mất phần lợi ích
        đã đo. ``hierarchy_path`` là dict thuần với khoá tiếng Việt; đổi nó
        thành model pydantic có alias tiếng Anh sẽ làm render không thấy tầng
        nào và lặng lẽ trả về mỗi content.
        """
        with_path = next(
            c for c in self.chunks
            if c.hierarchy_path and len(c.content_text) < 4000
        )
        text = build_rerank_text(with_path)

        self.assertNotEqual(text, with_path.content_text)
        self.assertTrue(text.endswith(with_path.content_text))
        prefix, _, _ = text.partition(with_path.content_text)
        self.assertTrue(prefix.endswith("\n"))
        self.assertIn("Điều", prefix)

    def test_a_chunk_without_a_position_renders_as_bare_text(self) -> None:
        # 62.982 chunk (9,4%) thật sự không có vị trí. Đó không phải lỗi.
        bare = DocumentChunk(
            id=1, qdrant_id="q", chunk_id="c1", doc_id="d1",
            chunk_type=None, hierarchy_path={}, content_text="Nội dung",
        )
        self.assertEqual(build_rerank_text(bare), "Nội dung")

    def test_content_is_capped_before_the_prefix_is_attached(self) -> None:
        # Cắt SAU khi gắn tiền tố sẽ làm tiền tố đẩy mất phần đuôi điều khoản,
        # và bản có tiền tố không còn so được với bản không.
        long_chunk = DocumentChunk(
            id=1, qdrant_id="q", chunk_id="c1", doc_id="d1", chunk_type=None,
            hierarchy_path={"điều": {"nhãn": "Điều 1", "tiêu_đề": "Phạm vi"}},
            content_text="x" * 5000,
        )
        text = build_rerank_text(long_chunk, max_content_chars=100)

        self.assertIn("Điều 1. Phạm vi", text)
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
