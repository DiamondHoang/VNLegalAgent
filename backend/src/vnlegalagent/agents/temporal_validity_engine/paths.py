"""Chuẩn hóa vị trí pháp lý: so theo chuỗi nhãn từ gốc, không chỉ nhãn lá (design.tex)."""

from __future__ import annotations

from typing import Any

_LEVELS = ("chương", "mục", "tiểu_mục", "điều", "khoản", "điểm", "tiết")


def canonical_path(hierarchy: dict[str, Any] | None) -> tuple[str, ...]:
    """Chuỗi nhãn từ cấp cao xuống thấp, ví dụ ("Điều 5", "Khoản 1"); () nghĩa là toàn văn bản.

    "Khoản 1" lặp ở nhiều điều nên không bao giờ so riêng nhãn lá: so cả chuỗi tổ tiên.
    """
    labels: list[str] = []
    node: Any = hierarchy
    while isinstance(node, dict):
        label = node.get("nhãn")
        if isinstance(label, str) and label.strip():
            labels.append(label.strip())
        node = next((node[k] for k in _LEVELS if isinstance(node.get(k), dict)), None)
    return tuple(labels)


def overlaps(a: tuple[str, ...], b: tuple[str, ...]) -> bool:
    """Hai phạm vi chồng nhau khi một phạm vi là tổ tiên (hoặc bằng) của phạm vi kia."""
    n = min(len(a), len(b))
    return a[:n] == b[:n]


def is_ancestor(a: tuple[str, ...], b: tuple[str, ...]) -> bool:
    """a là tổ tiên thực sự của b."""
    return len(a) < len(b) and b[: len(a)] == a
