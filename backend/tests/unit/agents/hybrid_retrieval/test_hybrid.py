"""Hybrid retrieval: dense + BM25 -> RRF có trọng số -> rerank - T023."""

from fakes import (
    FakeDocumentStore,
    FakeEmbedder,
    FakeReranker,
    FakeSemanticStore,
    cand,
    make_chunk,
    make_doc,
)
from vnlegalagent.agents.hybrid_retrieval import HybridConfig, hybrid_search
from vnlegalagent.contracts.agents import SemanticRetrievalRequest


def _stores(dense: list, sparse: list, *, texts: dict[str, str] | None = None):  # type: ignore[type-arg]
    chunks = [make_chunk(cid, did, (texts or {}).get(cid, f"nội dung {cid}")) for cid, did in
              {c.chunk_id: c.doc_id for c in dense + sparse}.items()]  # fmt: skip
    docs = [make_doc(d) for d in {c.doc_id for c in dense + sparse}]
    return FakeSemanticStore(dense, sparse), FakeDocumentStore(docs, chunks), FakeEmbedder()


def _ids(result) -> list[str]:  # type: ignore[no-untyped-def]
    return [c.chunk_id for c in result.candidates.matches]


DENSE = [cand("c1", "d1", 1, 0.9), cand("c2", "d1", 2, 0.8), cand("c3", "d2", 3, 0.2)]
SPARSE = [cand("c2", "d1", 1, 7.0), cand("c4", "d2", 2, 5.0)]


async def test_rrf_prefers_chunk_found_by_both_and_dedupes() -> None:
    store, docs, emb = _stores(DENSE, SPARSE)
    res = await hybrid_search(
        SemanticRetrievalRequest(query="q", top_k=10), embedder=emb, store=store, documents=docs,
        reranker=None, config=HybridConfig(use_rerank=False, sparse_weight=1.0),
    )  # fmt: skip
    assert _ids(res) == ["c2", "c1", "c4", "c3"]
    assert [c.rank for c in res.candidates.matches] == [1, 2, 3, 4]
    assert res.candidates.matches[0].score > res.candidates.matches[1].score


async def test_weights_change_order() -> None:
    store, docs, emb = _stores(DENSE, SPARSE)
    res = await hybrid_search(
        SemanticRetrievalRequest(query="q", top_k=10), embedder=emb, store=store, documents=docs,
        reranker=None, config=HybridConfig(use_rerank=False, dense_weight=2.0, sparse_weight=1.0),
    )  # fmt: skip
    assert _ids(res) == ["c2", "c1", "c3", "c4"]


async def test_top_k_and_candidate_depth_are_applied() -> None:
    store, docs, emb = _stores(DENSE, SPARSE)
    res = await hybrid_search(
        SemanticRetrievalRequest(query="q", top_k=2), embedder=emb, store=store, documents=docs,
        reranker=None, config=HybridConfig(use_rerank=False, candidate_depth=7),
    )  # fmt: skip
    assert len(_ids(res)) == 2
    assert store.limits == [7, 7]


async def test_rerank_reorders_and_scores_replace_rrf() -> None:
    store, docs, emb = _stores(DENSE, SPARSE, texts={"c3": "ĐÁP ÁN đúng đây"})
    rr = FakeReranker(lambda text: 10.0 if "ĐÁP ÁN" in text else 0.0)
    res = await hybrid_search(
        SemanticRetrievalRequest(query="q", top_k=2), embedder=emb, store=store, documents=docs,
        reranker=rr, config=HybridConfig(use_rerank=True),
    )  # fmt: skip
    assert _ids(res)[0] == "c3" and res.candidates.matches[0].score == 10.0
    assert rr.calls == 1


async def test_min_score_applies_to_dense_cosine_only_not_rrf() -> None:
    store, docs, emb = _stores(DENSE, SPARSE)
    res = await hybrid_search(
        SemanticRetrievalRequest(query="q", top_k=10, min_score=0.5), embedder=emb, store=store,
        documents=docs, reranker=None, config=HybridConfig(use_rerank=False),
    )  # fmt: skip
    assert "c3" not in _ids(res)  # cosine 0.2 < 0.5 bị loại khỏi nhánh dense
    assert "c4" in _ids(res)  # nhánh BM25 không bị lọc bằng ngưỡng cosine


async def test_empty_doc_ids_means_no_match_and_never_searches_whole_corpus() -> None:
    store, docs, emb = _stores(DENSE, SPARSE)
    res = await hybrid_search(
        SemanticRetrievalRequest(query="q", doc_ids=[]), embedder=emb, store=store, documents=docs,
        reranker=None, config=HybridConfig(use_rerank=False),
    )  # fmt: skip
    assert _ids(res) == [] and emb.calls == 0 and store.limits == []


async def test_doc_ids_scope_is_respected() -> None:
    store, docs, emb = _stores(DENSE, SPARSE)
    res = await hybrid_search(
        SemanticRetrievalRequest(query="q", doc_ids=["d2"], top_k=10), embedder=emb, store=store,
        documents=docs, reranker=None, config=HybridConfig(use_rerank=False),
    )  # fmt: skip
    assert {c.doc_id for c in res.candidates.matches} == {"d2"}


async def test_unhydratable_candidates_are_dropped_and_reported_when_reranking() -> None:
    store, docs, emb = _stores(DENSE, SPARSE)
    del docs.chunks["c1"]
    rr = FakeReranker(lambda text: 1.0)
    res = await hybrid_search(
        SemanticRetrievalRequest(query="q", top_k=10), embedder=emb, store=store, documents=docs,
        reranker=rr, config=HybridConfig(use_rerank=True),
    )  # fmt: skip
    assert "c1" not in _ids(res) and res.missing_chunk_ids == ["c1"]
