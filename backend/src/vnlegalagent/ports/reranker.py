"""Cross-encoder xếp hạng lại đoạn văn theo câu hỏi."""

from typing import Protocol, runtime_checkable


@runtime_checkable
class Reranker(Protocol):
    async def rerank(self, query: str, passages: list[str]) -> list[float]:
        """Trả điểm cho từng đoạn, cùng thứ tự đầu vào."""
        ...
