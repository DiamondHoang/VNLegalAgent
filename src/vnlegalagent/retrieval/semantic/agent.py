"""Semantic Retrieval Agent entry point (member A)."""

from vnlegalagent.contracts import SemanticCandidates, SemanticRetrievalRequest
from vnlegalagent.ports import EmbeddingProvider, SemanticStore


class SemanticRetrievalAgent:
    def __init__(self, embedder: EmbeddingProvider, store: SemanticStore) -> None:
        self._embedder = embedder
        self._store = store

    async def run(self, request: SemanticRetrievalRequest) -> SemanticCandidates:
        raise NotImplementedError("Member A: embed and search semantic candidates")
