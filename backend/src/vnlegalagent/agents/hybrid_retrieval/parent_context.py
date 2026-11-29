"""Ngữ cảnh "khoản đầu của Điều" đưa thêm cho cross-encoder — thành viên A.

Vấn đề: 90 trong 96 câu còn ngoài tầm với có điều khoản **dưới 200 ký tự**.
Một khoản như "Đơn vị sự nghiệp công lập;" không tự trả lời được câu hỏi nào
— chủ thể của nó nằm ở khoản đầu của Điều, không nằm trong chính nó.

Liều đã chốt là **1 khoản, trần 250 ký tự, chỉ cho chunk ngắn hơn 200 ký tự**
(``experiments/fullscale/BEST.md``). Ba liều cao hơn đều đã đo và đều thua:

====================  ========  ========  =========
nấc liều              tầng A    tầng B    được/mất
====================  ========  ========  =========
0 → 137 ký tự (P3)    +0,022    −0,008    **2,56**
137 → 246 (P4)        +0,011    −0,023    0,48
246 → 328 (P1)        +0,026    −0,028    0,93
====================  ========  ========  =========

**Cơ chế, vì nó quyết định chỗ dừng.** Ngữ cảnh làm hai việc ngược chiều: bù
dữ kiện thiếu (chỉ có lợi với điều khoản ngắn) và pha loãng mật độ liên quan
của chuỗi (luôn xảy ra, tỉ lệ với số ký tự thêm vào). Phần bù bão hoà nhanh vì
khoản đầu thường đã mang chủ thể; pha loãng thì tăng tuyến tính. Nên phát ngữ
cảnh cho MỌI chunk là nhánh tệ nhất cho tầng B (+14/−40 ở k=1) — gold dài tự
bị pha loãng. Điều kiện ``< 200 ký tự`` không phải tối ưu hoá, nó là điều kiện
để phương pháp còn đúng dấu.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from vnlegalagent.contracts.agents import DocumentChunk

#: Số khoản anh em lấy làm ngữ cảnh.
PARENT_SIBLINGS = 1

#: Trần ký tự cho phần ngữ cảnh. Nới 250 lên 350 chỉ thêm trung bình 16 ký
#: tự — trần không phải thứ đang ràng buộc, nên không có gì để chỉnh ở đây.
PARENT_CHARS = 250

#: Chỉ phát ngữ cảnh cho điều khoản NGẮN HƠN con số này. Xem docstring.
PARENT_MAX_LEN = 200

#: Các tầng có thể nằm trên Điều trong ``hierarchy_path``.
LEVELS_ABOVE_DIEU: tuple[str, ...] = ("chương", "mục", "tiểu_mục")

DIEU_KEY = "điều"
LABEL_KEY = "nhãn"
TITLE_KEY = "tiêu_đề"

#: Ngăn các khoản anh em với nhau. Giống hệt chuỗi của thí nghiệm.
CLAUSE_JOIN = " · "


def _dieu_node(hierarchy_path: Any) -> dict[str, Any] | None:
    node = hierarchy_path or {}
    for level in LEVELS_ABOVE_DIEU:
        if isinstance(node, dict) and level in node:
            node = node[level]
    if not isinstance(node, dict):
        return None
    dieu = node.get(DIEU_KEY)
    return dieu if isinstance(dieu, dict) else None


def dieu_label(hierarchy_path: Any) -> str:
    """``"Điều 4"`` — khoá gom nhóm. Rỗng nghĩa là chunk không thuộc Điều nào."""
    dieu = _dieu_node(hierarchy_path)
    if dieu is None:
        return ""
    label = dieu.get(LABEL_KEY)
    return label.strip() if isinstance(label, str) else ""


def dieu_heading(hierarchy_path: Any) -> str:
    """``"Điều 4. Trách nhiệm quản lý"`` — nhãn phân biệt được các điều."""
    dieu = _dieu_node(hierarchy_path)
    if dieu is None:
        return ""
    label = (dieu.get(LABEL_KEY) or "").strip()
    title = (dieu.get(TITLE_KEY) or "").strip()
    return f"{label}. {title}" if label and title else label


def needs_context(chunk: DocumentChunk, *, max_len: int = PARENT_MAX_LEN) -> bool:
    """Chunk này có đủ ngắn để được phát ngữ cảnh không."""
    if max_len <= 0:
        return True
    return len(chunk.content_text or "") < max_len


@runtime_checkable
class ClauseReader(Protocol):
    """Chỉ phần kho văn bản mà khâu này cần.

    Để ở đây dưới dạng Protocol thay vì thêm vào ``ports/DocumentStore``: đây
    không phải một ``DocumentRetrievalAction``, và nhét nó vào port sẽ buộc
    mọi bản cài đặt khác phải hiện thực một thứ chỉ cross-encoder dùng.
    """

    async def get_first_clauses_of_dieu(
        self, keys: list[tuple[str, str]], *, limit: int
    ) -> list[list[tuple[str, str]]]: ...


async def parent_contexts(
    chunks: Sequence[DocumentChunk],
    reader: ClauseReader,
    *,
    siblings: int = PARENT_SIBLINGS,
    budget: int = PARENT_CHARS,
    max_len: int = PARENT_MAX_LEN,
) -> dict[str, str]:
    """``chunk_id`` -> ngữ cảnh, chỉ cho những chunk đủ điều kiện.

    Một lượt hỏi kho cho cả lô. Chunk nào không đủ ngắn, không thuộc Điều
    nào, hoặc là khoản duy nhất của Điều thì **không có mặt trong kết quả** —
    không có mục rỗng, nên người gọi chỉ cần kiểm tra sự tồn tại.
    """
    if siblings <= 0 or not chunks:
        return {}

    wanted: list[tuple[DocumentChunk, str]] = []
    for chunk in chunks:
        if not needs_context(chunk, max_len=max_len):
            continue
        label = dieu_label(chunk.hierarchy_path)
        if label:
            wanted.append((chunk, label))
    if not wanted:
        return {}

    # Gom khoá trùng lại: nhiều ứng viên thường cùng thuộc một Điều, và hỏi
    # lại cùng một điều là trả tiền hai lần cho một câu trả lời.
    order: dict[tuple[str, str], int] = {}
    for chunk, label in wanted:
        order.setdefault((chunk.doc_id, label), len(order))
    keys = sorted(order, key=order.get)  # type: ignore[arg-type]

    # ``siblings + 1`` chứ không phải ``siblings``: chính chunk đang xét
    # thường là một trong những khoản đầu, và nó sẽ bị loại ngay dưới đây.
    buckets = await reader.get_first_clauses_of_dieu(keys, limit=siblings + 1)

    contexts: dict[str, str] = {}
    for chunk, label in wanted:
        rows = buckets[order[(chunk.doc_id, label)]]
        parts = [
            text.strip()
            for other, text in rows
            if other != chunk.chunk_id and (text or "").strip()
        ][:siblings]
        if parts:
            contexts[chunk.chunk_id] = CLAUSE_JOIN.join(parts)[:budget]
    return contexts


__all__ = [
    "CLAUSE_JOIN",
    "PARENT_CHARS",
    "PARENT_MAX_LEN",
    "PARENT_SIBLINGS",
    "ClauseReader",
    "dieu_heading",
    "dieu_label",
    "needs_context",
    "parent_contexts",
]
