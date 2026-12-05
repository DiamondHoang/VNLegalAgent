from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel, Field

from vnlegalagent.agents.hybrid_retrieval.parent_context import ClauseReader, parent_contexts
from vnlegalagent.agents.hybrid_retrieval.rerank import build_rerank_text
from vnlegalagent.contracts.agents import (
    SemanticCandidate,
    SemanticCandidates,
    SemanticRetrievalRequest,
)
from vnlegalagent.ports.document_store import DocumentStore
from vnlegalagent.ports.embedding import Embedder
from vnlegalagent.ports.reranker import Reranker
from vnlegalagent.ports.semantic_store import SemanticStore


class LexicalSearch(Protocol):
    """Phần của `Bm25LexicalStore` mà `hybrid_search` cần."""

    def available(self) -> bool: ...

    async def search(
        self, query: str, *, doc_ids: list[str] | None = ..., top_k: int = ...
    ) -> SemanticCandidates: ...


@dataclass(frozen=True)
class HybridConfig:
    """Phương án truy xuất; giá trị mặc định là cấu hình đã chốt."""

    # Cấu hình đã chốt: dense(200) + BM25(200) -> RRF 1:1, k=20 -> cross-encoder 200.
    # Quét 1000 câu gold, MRR@10, kênh BM25 store có tên văn bản:
    # 1:1 k=20 đạt 0,378; 1:0,25 k=60 đạt 0,333.
    candidate_depth: int = 200  # số ứng viên mỗi kênh trước khi hợp nhất (không phải top_k)
    rrf_k: int = 20  # hằng số làm trơn của RRF (không phải số chunk)
    dense_weight: float = 1.0
    lexical_weight: float = 1.0  # trọng số kênh từ khóa (BM25 store)
    use_rerank: bool = True
    rerank_pool: int = 200  # số ứng viên đầu sau RRF được cross-encoder chấm lại


class HybridResult(BaseModel):
    candidates: SemanticCandidates
    missing_chunk_ids: list[str] = Field(default_factory=list)  # con trỏ không hydrate được
    # Hạng sau RRF, TRƯỚC rerank (cùng độ dài `top_k`): để test tách lỗi truy hồi khỏi lỗi rerank.
    # `exclude=True`: không đưa vào payload trả cho agent/LLM.
    pre_rerank: SemanticCandidates | None = Field(default=None, exclude=True)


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
    lexical: LexicalSearch | None = None,
) -> HybridResult:
    """`lexical` là kênh BM25 (`Bm25LexicalStore`, có tên văn bản). `None` chỉ dùng trong test: chạy dense một kênh."""
    if request.doc_ids is not None and not request.doc_ids:
        return HybridResult(
            candidates=SemanticCandidates(matches=[])
        )  # [] = không văn bản nào khớp

    (vector,) = await embedder.embed([request.query])
    dense = await store.dense_search(vector, doc_ids=request.doc_ids, limit=config.candidate_depth)
    if request.min_score is not None:  # ngưỡng cosine chỉ áp cho nhánh dense, không áp vào RRF
        dense = [c for c in dense if c.score >= request.min_score]
    keyword: list[SemanticCandidate] = []
    if lexical is not None:
        if not lexical.available():  # thiếu chỉ mục thì báo lỗi, không lặng lẽ chạy một kênh
            raise RuntimeError("Chưa có chỉ mục BM25: chạy `python scripts/load_all.py`")
        keyword = (
            await lexical.search(
                request.query, doc_ids=request.doc_ids, top_k=config.candidate_depth
            )
        ).matches
    fused = _rrf([(config.dense_weight, dense), (config.lexical_weight, keyword)], config.rrf_k)

    rrf_order = fused
    missing: list[str] = []
    if config.use_rerank and reranker is not None and fused:
        pool = fused[: config.rerank_pool]
        chunks = {
            c.chunk_id: c for c in await documents.get_chunks_by_ids([c.chunk_id for c, _ in pool])
        }
        missing = [c.chunk_id for c, _ in pool if c.chunk_id not in chunks]
        pool = [(c, s) for c, s in pool if c.chunk_id in chunks]
        if pool:
            found = [chunks[c.chunk_id] for c, _ in pool]
            titles = {
                d.id: d.title
                for d in await documents.get_documents_by_ids(sorted({c.doc_id for c in found}))
                if d.title
            }
            contexts = (
                await parent_contexts(found, documents)
                if isinstance(documents, ClauseReader)
                else {}
            )
            # Chuỗi đã đo: <tên văn bản> › <nguyên văn>⟦điều: …⟧ (xem rerank.py).
            scores = await reranker.rerank(
                request.query,
                [
                    build_rerank_text(
                        chunks[c.chunk_id],
                        doc_title=titles.get(c.doc_id),
                        parent_context=contexts.get(c.chunk_id),
                    )
                    for c, _ in pool
                ],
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
        pre_rerank=SemanticCandidates(matches=_renumber(rrf_order[: request.top_k])),
    )
