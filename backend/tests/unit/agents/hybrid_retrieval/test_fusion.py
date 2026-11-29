"""RRF: ghim trọng số, hằng số k, và quy tắc phá hoà.

1:1 và k=20 là kết quả quét (1:1 cho 0,904; 3:1 cho 0,843; 5:1 cho 0,775),
không phải mặc định của thư viện. Đổi chúng là đổi sang một cấu hình chưa đo.
"""

from __future__ import annotations

import unittest

from vnlegalagent.agents.hybrid_retrieval.fusion import (
    DEFAULT_FUSION_LIMIT,
    DEFAULT_RRF_K,
    DEFAULT_WEIGHTS,
    fuse,
    reciprocal_rank_fusion,
)
from vnlegalagent.contracts.agents import SemanticCandidate, SemanticCandidates


def ranked(chunk_ids: list[str], *, with_qdrant_id: bool) -> SemanticCandidates:
    return SemanticCandidates(
        matches=[
            SemanticCandidate(
                rank=position,
                qdrant_id=f"q-{chunk_id}" if with_qdrant_id else "",
                chunk_id=chunk_id,
                doc_id=chunk_id.rsplit("_", 2)[0],
                score=1.0 / position,
            )
            for position, chunk_id in enumerate(chunk_ids, start=1)
        ]
    )


class ConstantsTests(unittest.TestCase):
    def test_the_measured_configuration(self) -> None:
        self.assertEqual(DEFAULT_WEIGHTS, (1.0, 1.0))
        self.assertEqual(DEFAULT_RRF_K, 20)
        self.assertEqual(DEFAULT_FUSION_LIMIT, 200)


class ReciprocalRankFusionTests(unittest.TestCase):
    def test_agreement_between_channels_wins(self) -> None:
        """Hạng 2 ở cả hai kênh thắng hạng 1 ở một kênh.

        Đó là toàn bộ ý của RRF: ứng viên được hai cách nhìn khác nhau cùng
        chỉ vào thì đáng tin hơn ứng viên chỉ một kênh thấy.
        """
        fused = reciprocal_rank_fusion([["a", "b", "c"], ["x", "b", "y"]], limit=4)
        self.assertEqual(fused[0], "b")

    def test_the_first_channel_breaks_ties(self) -> None:
        """Không có quy tắc này thì một lượt chạy không lặp lại được."""
        fused = reciprocal_rank_fusion([["a", "b"], ["b", "a"]], limit=2)
        self.assertEqual(fused, ["a", "b"])

    def test_a_weight_per_channel_is_required(self) -> None:
        # Lệch số lượng là âm thầm bỏ qua một kênh — đúng kiểu hỏng không
        # bật lỗi mà cả module này sinh ra để tránh.
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion([["a"], ["b"]], weights=[1.0])

    def test_the_limit_is_applied(self) -> None:
        self.assertEqual(len(reciprocal_rank_fusion([["a", "b", "c"]], limit=2)), 2)


class FuseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dense = ranked(["d1_000000_aa", "d2_000000_bb"], with_qdrant_id=True)
        self.lexical = ranked(["d3_000000_cc", "d1_000000_aa"], with_qdrant_id=False)

    def test_a_lexical_only_hit_survives_fusion(self) -> None:
        """149 câu của bộ đề chỉ có kênh từ vựng tìm ra. Không phải hiếm."""
        fused = fuse(self.dense, self.lexical)
        self.assertIn("d3_000000_cc", [m.chunk_id for m in fused.matches])

    def test_ranks_are_renumbered_from_one(self) -> None:
        fused = fuse(self.dense, self.lexical)
        self.assertEqual([m.rank for m in fused.matches], [1, 2, 3])

    def test_the_qdrant_id_is_kept_when_either_channel_has_it(self) -> None:
        fused = fuse(self.dense, self.lexical)
        by_id = {m.chunk_id: m for m in fused.matches}
        self.assertEqual(by_id["d1_000000_aa"].qdrant_id, "q-d1_000000_aa")
        # Ứng viên chỉ kênh từ vựng thấy thì không có — kho từ vựng không
        # biết gì về Qdrant, và bịa một id ở đây là bịa.
        self.assertEqual(by_id["d3_000000_cc"].qdrant_id, "")

    def test_the_score_becomes_an_rrf_score(self) -> None:
        """Sau hợp nhất, score không còn là cosine và không so với min_score được."""
        fused = fuse(self.dense, self.lexical)
        for match in fused.matches:
            self.assertLessEqual(match.score, 2.0 / (DEFAULT_RRF_K + 1))

    def test_score_and_rank_agree(self) -> None:
        # service._normalise() sắp lại theo score; lệch hai thứ này là xoá
        # sạch kết quả hợp nhất, im lặng.
        fused = fuse(self.dense, self.lexical)
        scores = [m.score for m in fused.matches]
        self.assertEqual(scores, sorted(scores, reverse=True))


if __name__ == "__main__":
    unittest.main()
