"""Xếp lại hạng danh sách ngắn bằng cross-encoder — thành viên A.

Đo trên 1.000 câu hỏi, arm ``R0_prefixed``::

    V0 (không rerank)   R@1 0,376   R@10 0,751   MRR@10 0,486
    R0_prefixed         R@1 0,450   R@10 0,785   MRR@10 0,551
                        357 câu tốt lên / 232 xấu đi, net +4.792, p≈0

**Không phải nhúng lại gì cả.** Index vẫn là V0; chỉ text đưa cho cross-encoder
mới mang tiền tố phân cấp, dựng tại lúc truy vấn từ ``hierarchy_path`` vốn đã
nằm sẵn trong PostgreSQL. Đó là toàn bộ cái hay của arm này — V2 (nhúng lại
kèm tiền tố) đo được **kém hơn V0** có ý nghĩa thống kê.

**Vì sao nằm ở đây chứ không trong ``service.py``.** Reranker cần CHỮ của điều
khoản, mà chữ nằm ở PostgreSQL chứ không ở Qdrant. Nhét nó vào
``retrieve_semantic_candidates`` là buộc lane semantic phải biết đến kho văn
bản. Thay vào đó, hàm này nhận danh sách ngắn cộng các chunk mà người gọi
ĐÃ lấy về rồi, và chỉ trả lại thứ tự mới.

**Bẫy phải biết.** ``service._normalise()`` sắp xếp đầu ra theo ``score`` giảm
dần. Nếu ai đó chuyển việc rerank vào trong service mà không ghi điểm mới vào
``score`` thì ``_normalise`` sẽ xoá sạch kết quả rerank — im lặng, không lỗi,
và bảng đo sẽ chỉ nói "reranker không có tác dụng". Hàm này ghi đè ``score``
chính vì thế: hạng và điểm luôn đi cùng chiều.

**Hệ quả của việc ghi đè ``score``.** Điểm sau khi rerank là logit của
cross-encoder, thang đo khác hẳn điểm cosine của Qdrant và **có thể âm**.
Không được đem so với ``min_score`` nữa. Lọc theo ngưỡng phải làm TRƯỚC khi
rerank, ở tầng Qdrant, nơi ngưỡng ấy có nghĩa.
"""

from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable

from vnlegalagent.contracts import DocumentChunk, SemanticCandidates

from .hierarchy_text import render

#: Chỉ chấm lại từng này ứng viên đầu bảng. Đúng con số đã đo; nới ra là một
#: phương pháp khác, chưa đo, và chi phí tăng tuyến tính (1,21 giây/câu cho
#: 50 cặp trên GPU của lần đo).
DEFAULT_RERANK_TOP_K = 50

#: Cắt ``content_text`` TRƯỚC khi gắn tiền tố, y như lúc đo. Cắt sau sẽ âm
#: thầm làm tiền tố đẩy mất phần đuôi của điều khoản, và hai bên không còn so
#: được với nhau.
DEFAULT_MAX_CONTENT_CHARS = 4000


@runtime_checkable
class Reranker(Protocol):
    """Chấm điểm từng cặp ``[câu hỏi, text]``, cùng thứ tự với đầu vào."""

    async def score_pairs(self, pairs: Sequence[Sequence[str]]) -> list[float]: ...


def build_rerank_text(
    chunk: DocumentChunk,
    *,
    max_content_chars: int = DEFAULT_MAX_CONTENT_CHARS,
) -> str:
    """Text đưa cho cross-encoder: tiền tố phân cấp + nguyên văn điều khoản.

    ``HierarchyPath`` là ``dict[str, Any]`` thuần, lấy thẳng từ cột jsonb,
    nên khoá vẫn là tiếng Việt (``nhãn``, ``tiêu_đề``, ``điều``…) — đúng thứ
    ``render`` chờ đợi. Nếu một ngày nó thành model pydantic có alias tiếng
    Anh thì ``render`` sẽ không thấy tầng nào và lặng lẽ trả về mỗi content:
    tiền tố biến mất, không lỗi, và lợi ích +4.792 bốc hơi. Test đơn vị
    ghim lại điều đó.
    """
    content = (chunk.content_text or "")[:max_content_chars]
    return render("V2", chunk.hierarchy_path, content)


async def rerank_candidates(
    question: str,
    candidates: SemanticCandidates,
    chunks: Sequence[DocumentChunk],
    reranker: Reranker,
    *,
    top_k: int = DEFAULT_RERANK_TOP_K,
    max_content_chars: int = DEFAULT_MAX_CONTENT_CHARS,
) -> SemanticCandidates:
    """Chấm lại ``top_k`` ứng viên đầu, giữ nguyên phần đuôi.

    Hai quy tắc, sai cái nào cũng làm phương pháp trông đẹp hơn thực tế:

    * **Đuôi ngoài ``top_k`` giữ nguyên hạng truy xuất.** Cross-encoder chưa
      hề nhìn thấy chúng, nên xáo chúng là bịa. Đây cũng là điều một pipeline
      thật làm, và là cách lần đo đã chấm.
    * **Hoà điểm thì phá hoà bằng thứ tự truy xuất.** Nhờ vậy một lượt chạy
      lặp lại được, và một khối điểm bằng nhau không âm thầm đảo lộn.

    Ứng viên không có chunk đi kèm cũng giữ nguyên hạng: thiếu chữ thì không
    chấm được, và đoán một điểm cho nó là bịa.
    """
    matches = list(candidates.matches)
    if not matches or not question or not question.strip():
        return candidates

    by_chunk_id = {chunk.chunk_id: chunk for chunk in chunks}
    head = matches[:top_k]
    tail = matches[top_k:]

    scorable = [m for m in head if m.chunk_id in by_chunk_id]
    unscorable = [m for m in head if m.chunk_id not in by_chunk_id]
    if not scorable:
        return candidates

    pairs = [
        [question, build_rerank_text(
            by_chunk_id[m.chunk_id], max_content_chars=max_content_chars
        )]
        for m in scorable
    ]
    scores = await reranker.score_pairs(pairs)
    if len(scores) != len(scorable):
        raise ValueError(
            f"Reranker trả {len(scores)} điểm cho {len(scorable)} cặp; "
            "không ghép lại được, và ghép lệch một ô là xáo nhầm toàn bộ."
        )

    order = sorted(
        range(len(scorable)),
        key=lambda i: (-scores[i], scorable[i].rank),
    )
    reordered = [scorable[i].model_copy(update={"score": scores[i]}) for i in order]

    # Ứng viên không chấm được xếp sau nhóm đã chấm nhưng vẫn giữ thứ tự cũ
    # của nhau, rồi mới tới phần đuôi ngoài top_k.
    final = reordered + unscorable + tail
    return SemanticCandidates(
        matches=[
            match.model_copy(update={"rank": position})
            for position, match in enumerate(final, start=1)
        ]
    )


__all__ = [
    "DEFAULT_MAX_CONTENT_CHARS",
    "DEFAULT_RERANK_TOP_K",
    "Reranker",
    "build_rerank_text",
    "rerank_candidates",
]
