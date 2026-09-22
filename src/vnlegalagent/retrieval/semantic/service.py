"""Semantic query embedding and candidate retrieval use cases (member A)."""

from vnlegalagent.contracts import SemanticCandidates, SemanticRetrievalRequest
from vnlegalagent.ports import EmbeddingProvider, SemanticStore


async def retrieve_semantic_candidates(
    request: SemanticRetrievalRequest,
    embedder: EmbeddingProvider,
    store: SemanticStore,
) -> SemanticCandidates:
    raise NotImplementedError("Member A: implement semantic retrieval use cases")
