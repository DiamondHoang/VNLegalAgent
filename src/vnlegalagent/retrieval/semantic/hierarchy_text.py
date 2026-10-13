"""Dựng text được đưa vào mô hình nhúng, kèm vị trí phân cấp của chunk.

Đây là ĐỊNH NGHĨA DUY NHẤT về "text của một chunk" trong pipeline. Nếu chỗ nào
khác dựng lại logic này thì index và thí nghiệm sẽ lệch nhau mà không ai biết,
nên mọi nơi cần nó đều phải import từ đây.

Vấn đề nó giải quyết, lấy nguyên từ dữ liệu thật::

    hierarchy_path = {"chương": {"nhãn": "Chương I", ...,
                      "điều": {"nhãn": "Điều 2",
                               "tiêu_đề": "Đối tượng bị xử phạt",
                               "khoản": {"nhãn": "Khoản 2",
                                         "điểm": {"nhãn": "Điểm b"}}}}}
    content_text   = "Đơn vị sự nghiệp công lập;"

Chuỗi "Đơn vị sự nghiệp công lập;" xuất hiện ở 18 chunk thuộc 16 văn bản khác
nhau (bỏ dấu chấm phẩy thì thêm 6 chunk nữa). Nhúng riêng content thì những
vector đó trùng nhau tới 4 chữ số thập phân và không thể phân biệt. Đo trên
toàn kho: 135.533/672.614 chunk (20,2%) có nội dung trùng khít một chunk khác.
Thứ định danh được chunk này là Điều mà nó nằm dưới.

Ba biến thể, không phải hai, vì "nhãn" và "tiêu đề" là hai giả thuyết khác
nhau; gộp lại thì kết quả không dùng được để quyết định::

    V0  chỉ content_text — tái lập đúng index ngày 2026-09-24.
    V1  chỉ nhãn (``Điều 2 › Khoản 2``). Kiểm tra: vị trí trần có giúp không.
    V2  nhãn kèm ``tiêu_đề`` của từng tầng. Kiểm tra: phần chữ trong tiêu đề
        mới là thứ mang nghĩa.

Chỉ dùng thư viện chuẩn, nên chạy được cả trong venv của dự án lẫn Python trần.

NƠI DÙNG: ngoài pipeline nhúng, bản V2 còn được dựng LẠI LÚC TRUY VẤN để đưa cho
reranker (``retrieval/semantic/rerank.py``). Đó chính là arm ``R0_prefixed``:
index vẫn là V0, nhưng text đưa cho cross-encoder có tiền tố phân cấp — nên
lợi ích của tiêu đề có được mà **không phải nhúng lại** 672.614 chunk.

LỆCH MỘT KÝ TỰ Ở ĐÂY LÀ MẤT KẾT QUẢ ĐO. Con số +4.792 của R0_prefixed đo
trên đúng chuỗi mà ``experiments/hierarchy_prefix/variants.py`` sinh ra; một
test đơn vị ghim hai bản này bằng nhau để chúng không trôi ra xa nhau.
"""


from __future__ import annotations

from typing import Any, Iterable

#: Nesting order inside ``hierarchy_path``. Mirrors ``LEVEL_KEYS`` in
#: ``infrastructure/postgres/hierarchy.py``; kept as a local copy so the
#: experiment has no import dependency on the application package.
LEVEL_KEYS: tuple[str, ...] = ("chương", "mục", "tiểu_mục", "điều", "khoản", "điểm")

LABEL_KEY = "nhãn"
TITLE_KEY = "tiêu_đề"

#: Separates levels inside the prefix. A character that does not occur in the
#: corpus, so the prefix can be stripped back off unambiguously when checking.
LEVEL_SEPARATOR = " › "

#: Separates the whole prefix from the provision text.
PREFIX_SEPARATOR = "\n"

VARIANTS: tuple[str, ...] = ("V0", "V1", "V2")


def walk_levels(hierarchy_path: Any) -> list[tuple[str, str | None]]:
    """Return ``(label, title)`` from outermost level inward.

    The real data is rooted inconsistently — 369.588 chunks start at ``chương``
    and 239.265 start at ``điều`` with no chapter above them — so this follows
    whichever keys are present instead of assuming a fixed depth.
    """
    levels: list[tuple[str, str | None]] = []
    node = hierarchy_path
    while isinstance(node, dict):
        label = node.get(LABEL_KEY)
        title = node.get(TITLE_KEY)
        if isinstance(label, str) and label.strip():
            title_text = title.strip() if isinstance(title, str) and title.strip() else None
            levels.append((label.strip(), title_text))
        next_node = None
        for key in LEVEL_KEYS:
            candidate = node.get(key)
            if isinstance(candidate, dict):
                next_node = candidate
                break
        if next_node is None:
            break
        node = next_node
    return levels


def _join(parts: Iterable[str], content: str) -> str:
    prefix = LEVEL_SEPARATOR.join(p for p in parts if p)
    if not prefix:
        return content
    return f"{prefix}{PREFIX_SEPARATOR}{content}"


def render(variant: str, hierarchy_path: Any, content_text: str) -> str:
    """Render one chunk as the text that would be sent to the embedder.

    A chunk whose ``hierarchy_path`` is empty renders identically under all
    three variants. That is not a defect: 62.982 chunks (9,4%) genuinely have
    no position, and the evaluation reports them separately so they cannot
    silently dilute the measured difference.
    """
    # Validated first, before any early return. A mistyped variant name must
    # never fall through to "same as V0" — that failure would show up in the
    # results table as a perfectly plausible "no difference" row.
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; expected one of {VARIANTS}")

    content = content_text or ""
    if variant == "V0":
        return content

    levels = walk_levels(hierarchy_path)
    if not levels:
        return content

    if variant == "V1":
        return _join((label for label, _ in levels), content)

    return _join(
        (f"{label}. {title}" if title else label for label, title in levels),
        content,
    )


def has_hierarchy(hierarchy_path: Any) -> bool:
    """True when the chunk carries at least one labelled level."""
    return bool(walk_levels(hierarchy_path))


def has_heading_text(hierarchy_path: Any) -> bool:
    """True when at least one level carries a ``tiêu_đề``.

    Only these chunks can possibly show a V2-over-V1 difference, so the
    evaluation uses this to carve out the subset where the hypothesis is even
    testable.
    """
    return any(title for _, title in walk_levels(hierarchy_path))


__all__ = [
    "LABEL_KEY",
    "LEVEL_KEYS",
    "LEVEL_SEPARATOR",
    "PREFIX_SEPARATOR",
    "TITLE_KEY",
    "VARIANTS",
    "has_heading_text",
    "has_hierarchy",
    "render",
    "walk_levels",
]
