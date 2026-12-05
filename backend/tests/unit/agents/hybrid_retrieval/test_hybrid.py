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
from vnlegalagent.contracts.agents import (
    SemanticCandidate,
    SemanticCandidates,
    SemanticRetrievalRequest,
)


class FakeLexical:
    """Thay `Bm25LexicalStore`: trả sẵn một danh sách (lọc theo doc_ids), ghi lại tham số gọi."""

    def __init__(self, matches: list[SemanticCandidate], available: bool = True) -> None:
        self._matches = matches
        self._available = available
        self.calls: list[tuple[str, list[str] | None, int]] = []

    def available(self) -> bool:
        return self._available

    async def search(
        self, query: str, *, doc_ids: list[str] | None = None, top_k: int = 200
    ) -> SemanticCandidates:
        self.calls.append((query, doc_ids, top_k))
        rows = [c for c in self._matches if doc_ids is None or c.doc_id in doc_ids]
        return SemanticCandidates(matches=rows[:top_k])


def _stores(dense: list, lexical: list, *, texts: dict[str, str] | None = None):  # type: ignore[type-arg]
    chunks = [make_chunk(cid, did, (texts or {}).get(cid, f"nội dung {cid}")) for cid, did in
              {c.chunk_id: c.doc_id for c in dense + lexical}.items()]  # fmt: skip
    docs = [make_doc(d) for d in {c.doc_id for c in dense + lexical}]
    return (
        FakeSemanticStore(dense),
        FakeDocumentStore(docs, chunks),
        FakeEmbedder(),
        FakeLexical(lexical),
    )


def _ids(result) -> list[str]:  # type: ignore[no-untyped-def]
    return [c.chunk_id for c in result.candidates.matches]


DENSE = [cand("c1", "d1", 1, 0.9), cand("c2", "d1", 2, 0.8), cand("c3", "d2", 3, 0.2)]
LEXICAL = [cand("c2", "d1", 1, 7.0), cand("c4", "d2", 2, 5.0)]


async def test_rrf_prefers_chunk_found_by_both_and_dedupes() -> None:
    store, docs, emb, lex = _stores(DENSE, LEXICAL)
    res = await hybrid_search(
        SemanticRetrievalRequest(query="q", top_k=10), embedder=emb, store=store, documents=docs,
        reranker=None, config=HybridConfig(use_rerank=False), lexical=lex,
    )  # fmt: skip
    assert _ids(res) == ["c2", "c1", "c4", "c3"]
    assert [c.rank for c in res.candidates.matches] == [1, 2, 3, 4]
    assert res.candidates.matches[0].score > res.candidates.matches[1].score


async def test_weights_change_order() -> None:
    store, docs, emb, lex = _stores(DENSE, LEXICAL)
    res = await hybrid_search(
        SemanticRetrievalRequest(query="q", top_k=10), embedder=emb, store=store, documents=docs,
        reranker=None, config=HybridConfig(use_rerank=False, dense_weight=2.0), lexical=lex,
    )  # fmt: skip
    assert _ids(res) == ["c2", "c1", "c3", "c4"]


async def test_top_k_and_candidate_depth_are_applied() -> None:
    store, docs, emb, lex = _stores(DENSE, LEXICAL)
    res = await hybrid_search(
        SemanticRetrievalRequest(query="q", top_k=2), embedder=emb, store=store, documents=docs,
        reranker=None, config=HybridConfig(use_rerank=False, candidate_depth=7), lexical=lex,
    )  # fmt: skip
    assert len(_ids(res)) == 2
    assert store.limits == [7]
    assert lex.calls == [("q", None, 7)]


async def test_default_config_is_the_measured_config() -> None:
    cfg = HybridConfig()
    assert (cfg.dense_weight, cfg.lexical_weight, cfg.rrf_k) == (1.0, 1.0, 20)
    assert (cfg.candidate_depth, cfg.rerank_pool) == (200, 200)


async def test_without_lexical_channel_only_dense_is_used() -> None:
    store, docs, emb, _ = _stores(DENSE, LEXICAL)
    res = await hybrid_search(
        SemanticRetrievalRequest(query="q", top_k=10), embedder=emb, store=store, documents=docs,
        reranker=None, config=HybridConfig(use_rerank=False),
    )  # fmt: skip
    assert _ids(res) == ["c1", "c2", "c3"]


async def test_missing_bm25_index_raises_instead_of_silently_using_one_channel() -> None:
    store, docs, emb, _ = _stores(DENSE, LEXICAL)
    try:
        await hybrid_search(
            SemanticRetrievalRequest(query="q", top_k=10), embedder=emb, store=store,
            documents=docs, reranker=None, config=HybridConfig(use_rerank=False),
            lexical=FakeLexical(LEXICAL, available=False),
        )  # fmt: skip
    except RuntimeError as exc:
        assert "BM25" in str(exc)
    else:
        raise AssertionError("phải báo lỗi khi thiếu chỉ mục BM25")


async def test_rerank_reorders_and_scores_replace_rrf() -> None:
    store, docs, emb, lex = _stores(DENSE, LEXICAL, texts={"c3": "ĐÁP ÁN đúng đây"})
    rr = FakeReranker(lambda text: 10.0 if "ĐÁP ÁN" in text else 0.0)
    res = await hybrid_search(
        SemanticRetrievalRequest(query="q", top_k=2), embedder=emb, store=store, documents=docs,
        reranker=rr, config=HybridConfig(use_rerank=True), lexical=lex,
    )  # fmt: skip
    assert _ids(res)[0] == "c3" and res.candidates.matches[0].score == 10.0
    assert rr.calls == 1


async def test_rerank_passage_carries_document_title() -> None:
    store, docs, emb, lex = _stores(DENSE, LEXICAL, texts={"c3": "nội dung riêng"})
    seen: list[str] = []

    def scorer(text: str) -> float:
        seen.append(text)
        return 0.0

    await hybrid_search(
        SemanticRetrievalRequest(query="q", top_k=2), embedder=emb, store=store, documents=docs,
        reranker=FakeReranker(scorer), config=HybridConfig(use_rerank=True), lexical=lex,
    )  # fmt: skip
    assert "Văn bản d2 › nội dung riêng" in seen  # <tên văn bản> › <nguyên văn>


async def test_pre_rerank_keeps_rrf_order_and_is_not_serialized() -> None:
    store, docs, emb, lex = _stores(DENSE, LEXICAL, texts={"c3": "ĐÁP ÁN đúng đây"})
    rr = FakeReranker(lambda text: 10.0 if "ĐÁP ÁN" in text else 0.0)
    res = await hybrid_search(
        SemanticRetrievalRequest(query="q", top_k=10), embedder=emb, store=store, documents=docs,
        reranker=rr, config=HybridConfig(use_rerank=True), lexical=lex,
    )  # fmt: skip
    assert res.pre_rerank is not None
    assert [c.chunk_id for c in res.pre_rerank.matches][0] != "c3"  # trước rerank c3 chưa đứng đầu
    assert _ids(res)[0] == "c3"
    assert "pre_rerank" not in res.model_dump(mode="json")  # không đưa vào payload cho agent/LLM


async def test_min_score_applies_to_dense_cosine_only_not_rrf() -> None:
    store, docs, emb, lex = _stores(DENSE, LEXICAL)
    res = await hybrid_search(
        SemanticRetrievalRequest(query="q", top_k=10, min_score=0.5), embedder=emb, store=store,
        documents=docs, reranker=None, config=HybridConfig(use_rerank=False), lexical=lex,
    )  # fmt: skip
    assert "c3" not in _ids(res)  # cosine 0.2 < 0.5 bị loại khỏi nhánh dense
    assert "c4" in _ids(res)  # nhánh BM25 không bị lọc bằng ngưỡng cosine


async def test_empty_doc_ids_means_no_match_and_never_searches_whole_corpus() -> None:
    store, docs, emb, lex = _stores(DENSE, LEXICAL)
    res = await hybrid_search(
        SemanticRetrievalRequest(query="q", doc_ids=[]), embedder=emb, store=store, documents=docs,
        reranker=None, config=HybridConfig(use_rerank=False), lexical=lex,
    )  # fmt: skip
    assert _ids(res) == [] and emb.calls == 0 and store.limits == [] and lex.calls == []


async def test_doc_ids_scope_is_respected() -> None:
    store, docs, emb, lex = _stores(DENSE, LEXICAL)
    res = await hybrid_search(
        SemanticRetrievalRequest(query="q", doc_ids=["d2"], top_k=10), embedder=emb, store=store,
        documents=docs, reranker=None, config=HybridConfig(use_rerank=False), lexical=lex,
    )  # fmt: skip
    assert {c.doc_id for c in res.candidates.matches} == {"d2"}
    assert lex.calls[0][1] == ["d2"]


async def test_unhydratable_candidates_are_dropped_and_reported_when_reranking() -> None:
    store, docs, emb, lex = _stores(DENSE, LEXICAL)
    del docs.chunks["c1"]
    rr = FakeReranker(lambda text: 1.0)
    res = await hybrid_search(
        SemanticRetrievalRequest(query="q", top_k=10), embedder=emb, store=store, documents=docs,
        reranker=rr, config=HybridConfig(use_rerank=True), lexical=lex,
    )  # fmt: skip
    assert "c1" not in _ids(res) and res.missing_chunk_ids == ["c1"]
