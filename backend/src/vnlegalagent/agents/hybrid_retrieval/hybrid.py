from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel, Field

from vnlegalagent.contracts.agents import (
    SemanticCandidate,
    SemanticCandidates,
    SemanticRetrievalRequest,
)
from vnlegalagent.ports.document_store import DocumentStore
from vnlegalagent.ports.embedding import Embedder
from vnlegalagent.ports.reranker import Reranker
from vnlegalagent.ports.semantic_store import SemanticStore


@dataclass(frozen=True)
class HybridConfig:
    """Phương án truy xuất; các giá trị thử nghiệm nằm trong `config/options.yaml` (T066)."""

    candidate_depth: int = 50
    rrf_k: int = 60
    dense_weight: float = 1.0
    sparse_weight: float = 0.25  # BM25 thật; 0,25 cho MRR@10 cao nhất trong bảng so sánh
    use_rerank: bool = True
    rerank_pool: int = (
        10  # số ứng viên đầu sau RRF được cross-encoder chấm lại (10 cho MRR@10 cao nhất)
    )


class HybridResult(BaseModel):
    candidates: SemanticCandidates
    missing_chunk_ids: list[str] = Field(default_factory=list)  # con trỏ không hydrate được


def _rrf(
    lists: list[tuple[float, list[SemanticCandidate]]], k0: int
) -> list[tuple[SemanticCandidate, float]]:
    """Weighted RRF: sum_j w_j / (k0 + rank_j). Không cộng trực tiếp cosine với BM25."""
    scores: dict[str, float] = {}
    first: dict[str, SemanticCandidate] = {}
    for weight, items in lists:
        for position, c in enumerate(items, start=1):
            scores[c.chunk_id] = scores.get(c.chunk_id, 0.0) + weight / (k0 + position)
            first.setdefault(c.chunk_id, c)
    order = sorted(scores, key=lambda cid: -scores[cid])  # sort ổn định: hòa giữ thứ tự gặp đầu
    return [(first[cid], scores[cid]) for cid in order]


def _renumber(rows: list[tuple[SemanticCandidate, float]]) -> list[SemanticCandidate]:
    return [
        SemanticCandidate(
            rank=i, qdrant_id=c.qdrant_id, chunk_id=c.chunk_id, doc_id=c.doc_id, score=s
        )
        for i, (c, s) in enumerate(rows, start=1)
    ]


async def hybrid_search(
    request: SemanticRetrievalRequest,
    *,
    embedder: Embedder,
    store: SemanticStore,
    documents: DocumentStore,
    reranker: Reranker | None,
    config: HybridConfig,
) -> HybridResult:
    if request.doc_ids is not None and not request.doc_ids:
        return HybridResult(
            candidates=SemanticCandidates(matches=[])
        )  # [] = không văn bản nào khớp

    (vector,) = await embedder.embed([request.query])
    dense = await store.dense_search(vector, doc_ids=request.doc_ids, limit=config.candidate_depth)
    if request.min_score is not None:  # ngưỡng cosine chỉ áp cho nhánh dense, không áp vào RRF
        dense = [c for c in dense if c.score >= request.min_score]
    sparse = await store.sparse_search(
        request.query, doc_ids=request.doc_ids, limit=config.candidate_depth
    )
    fused = _rrf([(config.dense_weight, dense), (config.sparse_weight, sparse)], config.rrf_k)

    missing: list[str] = []
    if config.use_rerank and reranker is not None and fused:
        pool = fused[: config.rerank_pool]
        chunks = {
            c.chunk_id: c for c in await documents.get_chunks_by_ids([c.chunk_id for c, _ in pool])
        }
        missing = [c.chunk_id for c, _ in pool if c.chunk_id not in chunks]
        pool = [(c, s) for c, s in pool if c.chunk_id in chunks]
        if pool:
            scores = await reranker.rerank(
                request.query, [chunks[c.chunk_id].content_text for c, _ in pool]
            )
            head = sorted(
                ((c, sc) for (c, _), sc in zip(pool, scores, strict=True)), key=lambda r: -r[1]
            )
            in_head = {c.chunk_id for c, _ in head}
            tail = [(c, s) for c, s in fused[config.rerank_pool :] if c.chunk_id not in in_head]
            fused = head + tail  # phần sau pool giữ thứ tự RRF, không bị bỏ
    return HybridResult(
        candidates=SemanticCandidates(matches=_renumber(fused[: request.top_k])),
        missing_chunk_ids=missing,
    )
