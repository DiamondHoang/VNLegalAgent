"""Đường truy hồi đã chốt: dense(200) + BM25(200) -> RRF 1:1 k=20 -> PostgreSQL -> cross-encoder 200 cặp.

Trả cả hạng TRƯỚC (`pre`, sau RRF) và SAU (`post`, sau rerank) để biết lỗi nằm ở khâu truy hồi hay rerank.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from vnlegalagent.contracts.agents import SemanticCandidates
from vnlegalagent.ports.embedding import Embedder
from vnlegalagent.ports.reranker import Reranker
from vnlegalagent.ports.semantic_store import SemanticStore
from vnlegalagent.agents.hybrid_retrieval.fusion import (
    DEFAULT_FUSION_LIMIT,
    DEFAULT_RRF_K,
    DEFAULT_WEIGHTS,
    fuse,
)
from vnlegalagent.agents.hybrid_retrieval.parent_context import parent_contexts
from vnlegalagent.agents.hybrid_retrieval.rerank import DEFAULT_RERANK_TOP_K, rerank_candidates

FINAL_TOP_K = 20


@dataclass
class ReferenceResult:
    pre: SemanticCandidates  # sau RRF, trước rerank
    post: SemanticCandidates  # sau rerank (hoặc = pre nếu không rerank)
    missing_chunk_ids: list[str]


async def retrieve_reference(
    query: str,
    *,
    embedder: Embedder,
    semantic_store: SemanticStore,
    lexical_store: Any,
    document_store: Any,
    reranker: Reranker | None,
    depth: int = DEFAULT_FUSION_LIMIT,
    rerank_top_k: int = DEFAULT_RERANK_TOP_K,
    weights: tuple[float, float] = DEFAULT_WEIGHTS,
    rrf_k: int = DEFAULT_RRF_K,
) -> ReferenceResult:
    if not query.strip():
        raise ValueError("query rỗng")
    (vector,) = await embedder.embed([query])
    dense_hits = await semantic_store.dense_search(vector, doc_ids=None, limit=depth)
    dense = SemanticCandidates(matches=dense_hits)
    lexical = await lexical_store.search(query, top_k=depth)
    pre = fuse(dense, lexical, weights=weights, k=rrf_k, limit=depth)
    if reranker is None or not pre.matches:
        return ReferenceResult(pre=pre, post=pre, missing_chunk_ids=[])

    ids = [m.chunk_id for m in pre.matches]
    chunks = await document_store.get_chunks_by_ids(ids)
    found = {c.chunk_id for c in chunks}
    docs = await document_store.get_documents_by_ids(sorted({c.doc_id for c in chunks}))
    titles = {d.id: d.title for d in docs if d.title}
    contexts = await parent_contexts(chunks, document_store)
    post = await rerank_candidates(
        query, pre, chunks, reranker, titles=titles, contexts=contexts, top_k=rerank_top_k
    )
    return ReferenceResult(pre=pre, post=post, missing_chunk_ids=[i for i in ids if i not in found])
