"""Lỗi của kho văn bản. Thông điệp được đưa lại cho LLM qua kết quả tool nên không chứa DSN hay SQL."""

from __future__ import annotations


class DocumentStoreError(Exception):
    """Gốc của mọi lỗi do model có thể gây ra khi gọi kho văn bản."""


class UnknownMetadataField(DocumentStoreError, ValueError):
    """Bộ lọc metadata dùng cột ngoài danh sách cho phép. Model chọn khoá lọc nên đây là chuyện thường."""

    def __init__(self, field: str, allowed: frozenset[str]) -> None:
        self.field = field
        self.allowed = allowed
        super().__init__(
            f"Unknown metadata filter {field!r}. Allowed fields: {', '.join(sorted(allowed))}."
        )
