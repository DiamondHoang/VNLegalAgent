"""Kho vector (Qdrant): chỉ trả con trỏ ứng viên, không phải bằng chứng."""

from typing import Protocol, runtime_checkable

from vnlegalagent.contracts.agents import SemanticCandidate


@runtime_checkable
class SemanticStore(Protocol):
    async def dense_search(
        self, vector: list[float], *, doc_ids: list[str] | None, limit: int
    ) -> list[SemanticCandidate]: ...
