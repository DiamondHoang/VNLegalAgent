"""Semantic query embedding and candidate retrieval use cases (member A).

Deterministic given a provider and a store: parameters are clamped here, ranks
are assigned by the store's ordering, and the result is verified to carry no
document text.
"""

from __future__ import annotations

from collections.abc import Sequence

from vnlegalagent.contracts import SemanticCandidates, SemanticRetrievalRequest
from vnlegalagent.infrastructure.qdrant.semantic_store import (
    MAX_CANDIDATE_DEPTH,
    MAX_TOP_K,
)
from vnlegalagent.ports import EmbeddingProvider, LexicalStore, SemanticStore

from .fusion import DEFAULT_FUSION_LIMIT, DEFAULT_RRF_K, DEFAULT_WEIGHTS, fuse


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


async def retrieve_hybrid_candidates(
    request: SemanticRetrievalRequest,
    embedder: EmbeddingProvider,
    store: SemanticStore,
    lexical: LexicalStore,
    *,
    depth: int = DEFAULT_FUSION_LIMIT,
    weights: Sequence[float] = DEFAULT_WEIGHTS,
    rrf_k: int = DEFAULT_RRF_K,
) -> SemanticCandidates:
    """Hai kênh — vector và BM25 — hợp nhất bằng RRF.

    Trả về tối đa ``depth`` ứng viên, **không** cắt xuống ``request.top_k``.
    Đây là GÓI ỨNG VIÊN cho cross-encoder, không phải kết quả cuối; cắt ở
    đây là vứt đi đúng những điều khoản mà khâu chấm lại sinh ra để cứu.

    Độ sâu và số trả về là hai con số khác nhau, và việc chúng từng là một
    là lý do cấu hình đã đo (200 ứng viên, trả 20) không đặt được.

    Đo trên 1.000 câu: trần lấy được@200 đi từ 0,775 (một kênh) lên 0,904.
    """
    if not request.query or not request.query.strip():
        raise ValueError("Semantic retrieval requires a non-empty query")
    if request.doc_ids is not None and len(request.doc_ids) == 0:
        return SemanticCandidates(matches=[])

    prefetch = max(1, min(int(depth), MAX_CANDIDATE_DEPTH))
    vector = await embedder.embed_query(request.query)

    expected = getattr(embedder, "dimensions", None)
    if expected is not None and len(vector) != expected:
        raise ValueError(
            f"Embedding provider returned {len(vector)} dimensions, expected "
            f"{expected}; the query would not match the index."
        )

    # ``min_score`` chỉ áp cho kênh vector, nơi nó còn có nghĩa: điểm BM25 và
    # điểm RRF nằm ở hai thang đo khác hẳn cosine.
    dense = await store.search(
        vector,
        doc_ids=request.doc_ids,
        top_k=prefetch,
        min_score=request.min_score,
    )
    words = await lexical.search(
        request.query, doc_ids=request.doc_ids, top_k=prefetch
    )
    return fuse(dense, words, weights=weights, k=rrf_k, limit=prefetch)


#: Số điều khoản giao cho khâu tổng hợp câu trả lời. KHÁC với độ sâu ứng
#: viên (200): ở độ sâu 20 thì 15,3% số câu không có đáp án trong gói, và đó
#: là con số mà khâu tổng hợp phải học cách nói "không tìm thấy căn cứ".
FINAL_TOP_K = 20


def take_top(candidates: SemanticCandidates, k: int) -> SemanticCandidates:
    """Cắt xuống ``k`` ứng viên đầu và đánh số lại hạng.

    Dùng SAU khi chấm lại, không phải trước: gói 200 ứng viên tồn tại để
    cross-encoder có gì mà cứu, nên cắt sớm là vứt đi đúng phần nó sẽ kéo lên.
    """
    kept = sorted(candidates.matches, key=lambda match: match.rank)[: max(0, int(k))]
    return SemanticCandidates(
        matches=[
            match.model_copy(update={"rank": position})
            for position, match in enumerate(kept, start=1)
        ]
    )


def chunk_ids_in_rank_order(candidates: SemanticCandidates) -> list[str]:
    """Chunk IDs ready to hand to ``GET_CHUNKS_BY_IDS``.

    This list is the hand-off between the two lanes. Its order is the semantic
    ranking, and ``get_chunks_by_ids`` preserves it.
    """
    return [match.chunk_id for match in sorted(candidates.matches, key=lambda m: m.rank)]


__all__ = [
    "FINAL_TOP_K",
    "chunk_ids_in_rank_order",
    "retrieve_hybrid_candidates",
    "take_top",
    "retrieve_semantic_candidates",
]
