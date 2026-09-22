"""Port for vector similarity search."""

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from vnlegalagent.contracts import SemanticCandidates


@runtime_checkable
class SemanticStore(Protocol):
    """Search chunk identifiers by vector similarity without returning evidence text."""

    async def search(
        self,
        query_vector: Sequence[float],
        *,
        doc_ids: list[str] | None = None,
        top_k: int = 10,
        min_score: float | None = None,
    ) -> SemanticCandidates: ...
