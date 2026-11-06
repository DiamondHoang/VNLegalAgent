"""Xếp lại hạng danh sách ngắn bằng cross-encoder — thành viên A.

Đo trên 1.000 câu (``experiments/fullscale/BEST.md``, chốt 2026-10-31)::

    không rerank                        R@1 0,303
    rerank, text = <tên văn bản> › nội dung   R@1 0,440

**Thứ có tác dụng là TÊN VĂN BẢN, không phải tiền tố phân cấp.** Lý do nằm ở
dữ liệu: 125.640 chunk (22,1% kho) trùng y hệt một chunk ở văn bản khác, và
riêng câu "Quyết định này có hiệu lực thi hành kể từ ngày ký ban hành." xuất
hiện không sai một ký tự ở 238 văn bản. Cross-encoder nhận cùng một chuỗi cho
cả 238 nên chấm chúng bằng điểm nhau. Ghép tên văn bản vào trước biến 238
chuỗi giống nhau thành 238 chuỗi khác nhau.

**Tiền tố phân cấp đã được thử và bị loại**, không phải vì nó sai mà vì nó
hoà: chênh với bản không tiền tố trong ±3 điểm R@1 trong khi đắt thêm 43% ký
tự (tầng A +67%). Đừng thêm lại nó mà không đo.

**Không phải nhúng lại gì cả.** Index vẫn nguyên; chỉ chuỗi đưa cho
cross-encoder mới được dựng lại lúc truy vấn, từ ``title`` vốn đã nằm sẵn
trong ``DocumentEvidence.documents``.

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

from collections.abc import Mapping
from typing import Protocol, Sequence, runtime_checkable

from vnlegalagent.contracts import DocumentChunk, SemanticCandidates

from .hierarchy_text import render
from .parent_context import PARENT_MAX_LEN, dieu_heading, needs_context

#: Chỉ chấm lại từng này ứng viên đầu bảng — đúng con số đã đo.
#:
#: Đây là đánh đổi chất lượng/tốc độ, không phải một hằng số tuỳ ý::
#:
#:     độ sâu 50    R@10 0,718    ~0,8 giây/câu
#:     độ sâu 200   R@10 0,790    ~3,0 giây/câu
#:
#: Cross-encoder chiếm 98% thời gian một câu hỏi, và chi phí tăng tuyến tính
#: theo con số này. Hạ xuống 50 là một cấu hình đã đo và chấp nhận được cho
#: lúc dùng tương tác; mọi giá trị khác thì chưa đo.
DEFAULT_RERANK_TOP_K = 200

#: Cắt ``content_text`` TRƯỚC khi gắn tiền tố, y như lúc đo. Cắt sau sẽ âm
#: thầm làm tiền tố đẩy mất phần đuôi của điều khoản, và hai bên không còn so
#: được với nhau.
DEFAULT_MAX_CONTENT_CHARS = 4000

#: Biến thể dựng text: ``V0`` = chỉ nguyên văn điều khoản, không tiền tố.
#: Để ở đây dưới dạng hằng số có tên để một lần đổi ý còn tìm thấy chỗ, và
#: để test ghim được nó.
RERANK_VARIANT = "V0"

#: Ngăn tên văn bản với nguyên văn. Phải GIỐNG HỆT chuỗi mà
#: ``experiments/fullscale/rerank_full.py`` dựng (``f"{title} › {text}"``):
#: lệch một dấu cách là cross-encoder đọc một chuỗi khác với chuỗi đã đo, và
#: bảng kết quả không còn nói về thứ đang chạy nữa.
TITLE_SEPARATOR = " › "

#: Bọc ngữ cảnh điều cha. Hai dấu cách trước ``⟦`` là của chuỗi đã đo.
CONTEXT_OPEN = "  ⟦điều: "
CONTEXT_CLOSE = "⟧"


@runtime_checkable
class Reranker(Protocol):
    """Chấm điểm từng cặp ``[câu hỏi, text]``, cùng thứ tự với đầu vào."""

    async def score_pairs(self, pairs: Sequence[Sequence[str]]) -> list[float]: ...


def build_rerank_text(
    chunk: DocumentChunk,
    *,
    doc_title: str | None = None,
    parent_context: str | None = None,
    max_content_chars: int = DEFAULT_MAX_CONTENT_CHARS,
) -> str:
    """Text đưa cho cross-encoder: ``<tên văn bản> › <nguyên văn điều khoản>``.

    Không tra cứu gì ở đây. ``doc_title`` do người gọi truyền vào, lấy từ
    ``DocumentEvidence.documents`` mà bước trước đã nạp sẵn — nhét một lượt
    đọc kho vào hàm này là buộc nó phải biết đến PostgreSQL.

    Chunk không tra được tên thì trả về nguyên văn, **không chèn chuỗi giữ
    chỗ**: một nhãn kiểu "(không rõ)" lặp lại hàng nghìn lần là tín hiệu giả
    cho cross-encoder, và nó sẽ hiện ra trong bảng đo như một khác biệt có
    thật.
    """
    content = (chunk.content_text or "")[:max_content_chars]
    text = render(RERANK_VARIANT, chunk.hierarchy_path, content)

    # NGUYÊN VĂN ĐẶT TRƯỚC, ngữ cảnh đặt sau: chạm trần token thì thứ bị cắt
    # là ngữ cảnh chứ không phải bằng chứng.
    if parent_context and needs_context(chunk, max_len=PARENT_MAX_LEN):
        heading = dieu_heading(chunk.hierarchy_path)
        inner = f"{heading} · {parent_context}" if heading else parent_context
        text = f"{text}{CONTEXT_OPEN}{inner}{CONTEXT_CLOSE}"

    title = (doc_title or "").strip()
    return f"{title}{TITLE_SEPARATOR}{text}" if title else text


async def rerank_candidates(
    question: str,
    candidates: SemanticCandidates,
    chunks: Sequence[DocumentChunk],
    reranker: Reranker,
    *,
    titles: Mapping[str, str] | None = None,
    contexts: Mapping[str, str] | None = None,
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

    by_doc_id = titles or {}
    by_parent = contexts or {}
    pairs = [
        [question, build_rerank_text(
            by_chunk_id[m.chunk_id],
            doc_title=by_doc_id.get(by_chunk_id[m.chunk_id].doc_id),
            parent_context=by_parent.get(m.chunk_id),
            max_content_chars=max_content_chars,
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
    "CONTEXT_CLOSE",
    "CONTEXT_OPEN",
    "DEFAULT_MAX_CONTENT_CHARS",
    "DEFAULT_RERANK_TOP_K",
    "RERANK_VARIANT",
    "TITLE_SEPARATOR",
    "Reranker",
    "build_rerank_text",
    "rerank_candidates",
]
