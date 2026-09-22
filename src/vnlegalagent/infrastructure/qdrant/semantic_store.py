"""Qdrant implementation of the SemanticStore port (member A)."""

from collections.abc import Sequence

from vnlegalagent.contracts import SemanticCandidates


class QdrantSemanticStore:
    def __init__(self, client: object, collection_name: str = "document_chunks") -> None:
        self._client = client
        self._collection_name = collection_name

    async def search(
        self,
        query_vector: Sequence[float],
        *,
        doc_ids: list[str] | None = None,
        top_k: int = 10,
        min_score: float | None = None,
    ) -> SemanticCandidates:
        raise NotImplementedError
