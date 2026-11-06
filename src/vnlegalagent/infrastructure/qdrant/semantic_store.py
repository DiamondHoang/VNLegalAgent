"""Qdrant implementation of the :class:`SemanticStore` port (member A).

Qdrant produces *candidates*, never evidence. The payload deliberately holds
only ``chunk_id`` and ``doc_id``, so the invariant "authoritative text comes
from PostgreSQL" is enforced by the storage layout itself rather than by
convention. The store never reads or returns ``content_text``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from vnlegalagent.contracts import SemanticCandidate, SemanticCandidates

from .client import DEFAULT_COLLECTION
from .filters import build_doc_id_filter, should_short_circuit

#: Tên vector dense trong collection. Job import đặt tên cho nó để sparse có
#: chỗ nằm cạnh; vector không tên và vector tên "dense" là hai thứ khác nhau
#: với Qdrant, nên bỏ ``using`` đi thì mọi truy vấn báo không tìm thấy vector.
DEFAULT_VECTOR_NAME = "dense"

#: Trần số kết quả TRẢ VỀ cho người gọi.
MAX_TOP_K = 50

#: Trần ĐỘ SÂU lấy ứng viên từ kho. Hai con số này từng là một, nên không
#: đặt được cấu hình đã đo (200 ứng viên cho reranker, 20 kết quả trả ra).
MAX_CANDIDATE_DEPTH = 200

DEFAULT_TOP_K = 10

#: The only payload keys ever requested. Anything else would risk pulling
#: text out of the vector store and into the evidence path.
PAYLOAD_FIELDS = ["chunk_id", "doc_id"]


class QdrantSemanticStore:
    """Search the chunk embedding collection."""

    def __init__(
        self,
        client: Any,
        collection_name: str = DEFAULT_COLLECTION,
        vector_name: str = DEFAULT_VECTOR_NAME,
    ) -> None:
        self._client = client
        self._collection_name = collection_name
        self._vector_name = vector_name

    async def search(
        self,
        query_vector: Sequence[float],
        *,
        doc_ids: list[str] | None = None,
        top_k: int = DEFAULT_TOP_K,
        min_score: float | None = None,
    ) -> SemanticCandidates:
        """Return ranked candidates for a query vector.

        ``min_score`` is pushed down to Qdrant as ``score_threshold`` rather
        than filtered afterwards, so HNSW can stop early. The result is
        identical, the query is cheaper.
        """
        if should_short_circuit(doc_ids):
            return SemanticCandidates(matches=[])

        effective_top_k = max(1, min(int(top_k), MAX_CANDIDATE_DEPTH))
        response = await self._client.query_points(
            collection_name=self._collection_name,
            query=list(query_vector),
            using=self._vector_name,
            limit=effective_top_k,
            score_threshold=min_score,
            query_filter=build_doc_id_filter(doc_ids),
            with_payload=PAYLOAD_FIELDS,
            with_vectors=False,
        )
        return SemanticCandidates(matches=_to_candidates(_points(response)))


def _points(response: Any) -> list[Any]:
    """Accept both ``QueryResponse`` and a bare list of points."""
    points = getattr(response, "points", None)
    return list(points) if points is not None else list(response)


def _to_candidates(points: list[Any]) -> list[SemanticCandidate]:
    """Assign ranks from Qdrant's ordering, starting at 1.

    Rank is computed here and never taken from a model: the store's ordering
    is the ground truth for relevance.
    """
    candidates: list[SemanticCandidate] = []
    for position, point in enumerate(points, start=1):
        payload = getattr(point, "payload", None) or {}
        candidates.append(
            SemanticCandidate(
                rank=position,
                qdrant_id=str(getattr(point, "id", "")),
                chunk_id=str(payload.get("chunk_id", "")),
                doc_id=str(payload.get("doc_id", "")),
                score=float(getattr(point, "score", 0.0)),
            )
        )
    return candidates


__all__ = [
    "DEFAULT_TOP_K",
    "DEFAULT_VECTOR_NAME",
    "MAX_CANDIDATE_DEPTH",
    "MAX_TOP_K",
    "PAYLOAD_FIELDS",
    "QdrantSemanticStore",
]
