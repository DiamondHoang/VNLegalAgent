"""Hợp nhất hai bảng xếp hạng bằng RRF có trọng số — thành viên A.

**Vì sao RRF chứ không cộng điểm.** Cosine của BGE-M3 nằm trong [−1, 1];
điểm BM25 là một số dương không chặn, phụ thuộc idf của từ trong câu hỏi.
Hai thang đo không so được với nhau, và mọi cách chuẩn hoá đều phải giả định
một phân phối. RRF chỉ dùng HẠNG nên không cần giả định nào.

**Trọng số 1:1 là kết quả đo, không phải mặc định.** Đã quét::

    1:1   0,904      3:1   0,843      5:1   0,775

Nghiêng về dense làm kết quả tệ đi đều đặn. Đó là bằng chứng ngược với trực
giác thông thường ("dense mạnh hơn nên cho nó nặng hơn"), và lý do nằm ở chỗ
hai kênh hỏng ở hai chỗ khác nhau: dìm kênh từ vựng là dìm đúng những câu mà
chỉ nó tìm ra được — 149 câu trong bộ đề.

**Đo trên 1000 câu gold, MRR@10**, kênh từ vựng là BM25 store có tên văn bản::

    1:1 k=20   0,378      1:2 k=20   0,381      1:0,25 k=60   0,333

`hybrid_search` (runtime, e2e, baseline) dùng chung đúng cấu hình này: BM25 store, 1:1, k=20, depth 200.

**Một dè dặt phải nói ra.** Bộ đề chỉ có 4 câu trích số hiệu văn bản, tức
loại truy vấn mà BM25 mạnh nhất gần như vắng mặt. 1:1 vì vậy được khớp với
một phân bố thiếu hẳn phần sở trường của kênh từ vựng; nếu người dùng thật
hay gõ số hiệu thì trọng số đúng còn nghiêng về lexical hơn nữa.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from vnlegalagent.contracts.agents import SemanticCandidate, SemanticCandidates

#: Hằng số làm phẳng của RRF. Mặc định trong sách là 60; 20 là con số đã đo
#: ở đây. k nhỏ hơn làm khoảng cách giữa hạng 1 và hạng 10 rõ hơn.
DEFAULT_RRF_K = 20

#: ``(dense, lexical)``. Xem docstring — đây là kết quả quét, không phải
#: điểm khởi đầu.
DEFAULT_WEIGHTS: tuple[float, float] = (1.0, 1.0)

#: Số ứng viên giữ lại sau hợp nhất, cũng là số cặp đưa cho cross-encoder.
#: Prefetch 400 và 800 đã thử: 0,885 và 0,882, không hơn 200.
DEFAULT_FUSION_LIMIT = 200


def reciprocal_rank_fusion(
    channels: Sequence[Sequence[str]],
    *,
    weights: Sequence[float] | None = None,
    k: int = DEFAULT_RRF_K,
    limit: int = DEFAULT_FUSION_LIMIT,
) -> list[str]:
    """Trộn các bảng xếp hạng thành một, trả về ``chunk_id`` theo thứ tự mới.

    Kênh ĐẦU TIÊN là kênh phá hoà: hai ứng viên bằng điểm RRF thì ứng viên
    đứng trước trong kênh 0 được xếp trước. Không có quy tắc này thì thứ tự
    phụ thuộc vào thứ tự duyệt dict và một lượt chạy không lặp lại được.
    """
    if not channels:
        return []
    if weights is None:
        weights = [1.0] * len(channels)
    if len(weights) != len(channels):
        raise ValueError(
            f"{len(weights)} trọng số cho {len(channels)} kênh; "
            "lệch số lượng là âm thầm bỏ qua một kênh."
        )

    total: dict[str, float] = defaultdict(float)
    for weight, ranked in zip(weights, channels, strict=True):
        for position, chunk_id in enumerate(ranked, start=1):
            total[chunk_id] += weight / (k + position)

    tie_break = {chunk_id: i for i, chunk_id in enumerate(channels[0])}
    ordered = sorted(
        total.items(),
        key=lambda item: (-item[1], tie_break.get(item[0], len(tie_break) + 10**9)),
    )
    return [chunk_id for chunk_id, _ in ordered[:limit]]


def fuse(
    dense: SemanticCandidates,
    lexical: SemanticCandidates,
    *,
    weights: Sequence[float] = DEFAULT_WEIGHTS,
    k: int = DEFAULT_RRF_K,
    limit: int = DEFAULT_FUSION_LIMIT,
) -> SemanticCandidates:
    """RRF trên hai kênh, trả lại ứng viên đã đánh số hạng từ 1.

    ``score`` của kết quả là **điểm RRF**, không còn là cosine. Nó nằm trong
    khoảng rất hẹp quanh ``1/k`` và không so được với ``min_score`` nữa —
    ngưỡng điểm phải áp TRƯỚC khi hợp nhất, ở tầng kho vector, nơi nó còn có
    nghĩa.

    ``qdrant_id`` chỉ có với ứng viên mà kênh vector cũng thấy. Ứng viên do
    riêng kênh từ vựng tìm ra để chuỗi rỗng — và đó là 149 câu của bộ đề,
    không phải trường hợp hiếm.
    """
    by_id: dict[str, SemanticCandidate] = {}
    for match in list(lexical.matches) + list(dense.matches):
        existing = by_id.get(match.chunk_id)
        if existing is None or (not existing.qdrant_id and match.qdrant_id):
            by_id[match.chunk_id] = match

    dense_ranked = sorted(dense.matches, key=lambda m: m.rank)
    lexical_ranked = sorted(lexical.matches, key=lambda m: m.rank)
    fused = reciprocal_rank_fusion(
        [
            [m.chunk_id for m in dense_ranked],
            [m.chunk_id for m in lexical_ranked],
        ],
        weights=weights,
        k=k,
        limit=limit,
    )

    scores = _rrf_scores(dense, lexical, weights=weights, k=k)
    return SemanticCandidates(
        matches=[
            by_id[chunk_id].model_copy(update={"rank": position, "score": scores[chunk_id]})
            for position, chunk_id in enumerate(fused, start=1)
        ]
    )


def _rrf_scores(
    dense: SemanticCandidates,
    lexical: SemanticCandidates,
    *,
    weights: Sequence[float],
    k: int,
) -> dict[str, float]:
    total: dict[str, float] = defaultdict(float)
    for weight, candidates in zip(weights, (dense, lexical), strict=True):
        ranked = sorted(candidates.matches, key=lambda m: m.rank)
        for position, match in enumerate(ranked, start=1):
            total[match.chunk_id] += weight / (k + position)
    return total


__all__ = [
    "DEFAULT_FUSION_LIMIT",
    "DEFAULT_RRF_K",
    "DEFAULT_WEIGHTS",
    "fuse",
    "reciprocal_rank_fusion",
]
