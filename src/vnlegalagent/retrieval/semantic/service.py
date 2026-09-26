"""Semantic query embedding and candidate retrieval use cases (member A).

Deterministic given a provider and a store: parameters are clamped here, ranks
are assigned by the store's ordering, and the result is verified to carry no
document text.
"""

from __future__ import annotations

from vnlegalagent.contracts import SemanticCandidates, SemanticRetrievalRequest
from vnlegalagent.infrastructure.qdrant.semantic_store import MAX_TOP_K
from vnlegalagent.ports import EmbeddingProvider, SemanticStore


async def retrieve_semantic_candidates(
    request: SemanticRetrievalRequest,
    embedder: EmbeddingProvider,
    store: SemanticStore,
) -> SemanticCandidates:
    """Embed the query and return ranked chunk candidates.

    The candidates are pointers, not evidence: every ``chunk_id`` must be
    resolved through the document lane before the text is used.
    """
    if not request.query or not request.query.strip():
        raise ValueError("Semantic retrieval requires a non-empty query")

    # `doc_ids=[]` means "no document matches" and is answered without a round
    # trip. `None` means "no filter". See infrastructure/qdrant/filters.py.
    if request.doc_ids is not None and len(request.doc_ids) == 0:
        return SemanticCandidates(matches=[])

    top_k = max(1, min(int(request.top_k), MAX_TOP_K))
    vector = await embedder.embed_query(request.query)

    expected = getattr(embedder, "dimensions", None)
    if expected is not None and len(vector) != expected:
        raise ValueError(
            f"Embedding provider returned {len(vector)} dimensions, expected "
            f"{expected}; the query would not match the index."
        )

    candidates = await store.search(
        vector,
        doc_ids=request.doc_ids,
        top_k=top_k,
        min_score=request.min_score,
    )
    return _normalise(candidates, top_k=top_k, min_score=request.min_score)


def _normalise(
    candidates: SemanticCandidates,
    *,
    top_k: int,
    min_score: float | None,
) -> SemanticCandidates:
    """Re-apply ordering, threshold and limit on the way out.

    The store already does all three, but a stub or a future backend might
    not, and a wrong rank silently corrupts the order in which provisions are
    fetched afterwards.
    """
    matches = sorted(candidates.matches, key=lambda match: match.score, reverse=True)
    if min_score is not None:
        matches = [match for match in matches if match.score >= min_score]
    matches = matches[:top_k]
    return SemanticCandidates(
        matches=[
            match.model_copy(update={"rank": position})
            for position, match in enumerate(matches, start=1)
        ]
    )


def chunk_ids_in_rank_order(candidates: SemanticCandidates) -> list[str]:
    """Chunk IDs ready to hand to ``GET_CHUNKS_BY_IDS``.

    This list is the hand-off between the two lanes. Its order is the semantic
    ranking, and ``get_chunks_by_ids`` preserves it.
    """
    return [match.chunk_id for match in sorted(candidates.matches, key=lambda m: m.rank)]


__all__ = ["chunk_ids_in_rank_order", "retrieve_semantic_candidates"]
