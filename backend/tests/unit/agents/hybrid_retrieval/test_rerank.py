"""Ghim chuỗi đưa cho cross-encoder và các quy tắc rerank (phải khớp lúc đo ở nhánh gốc)."""

from __future__ import annotations

import asyncio

from vnlegalagent.agents.hybrid_retrieval.rerank import build_rerank_text, rerank_candidates
from vnlegalagent.contracts.agents import DocumentChunk, SemanticCandidate, SemanticCandidates


def chunk(cid: str, text: str, doc: str = "d1", path: dict | None = None) -> DocumentChunk:
    return DocumentChunk(
        id=0,
        qdrant_id="q",
        chunk_id=cid,
        doc_id=doc,
        chunk_type=None,
        hierarchy_path=path or {},
        content_text=text,
    )


def cands(*ids: str) -> SemanticCandidates:
    return SemanticCandidates(
        matches=[
            SemanticCandidate(rank=i, qdrant_id="", chunk_id=c, doc_id="d1", score=1.0 / i)
            for i, c in enumerate(ids, 1)
        ]
    )


class ByLength:
    async def rerank(self, query: str, passages: list[str]) -> list[float]:
        return [float(len(p)) for p in passages]


def test_title_prefix_exact_format() -> None:
    assert build_rerank_text(chunk("a", "nội dung"), doc_title="Luật A") == "Luật A › nội dung"
    assert (
        build_rerank_text(chunk("a", "nội dung")) == "nội dung"
    )  # không tiêu đề: không chèn chuỗi giữ chỗ


def test_content_truncated_before_prefix() -> None:
    assert (
        build_rerank_text(chunk("a", "x" * 5000), doc_title="T", max_content_chars=10)
        == "T › " + "x" * 10
    )


def test_parent_context_only_for_short_chunks() -> None:
    path = {"điều": {"nhãn": "Điều 4", "tiêu_đề": "Quản lý"}}
    short = build_rerank_text(chunk("a", "ngắn", path=path), parent_context="khoản đầu")
    assert short == "ngắn  ⟦điều: Điều 4. Quản lý · khoản đầu⟧"
    long = build_rerank_text(chunk("a", "d" * 300, path=path), parent_context="khoản đầu")
    assert "⟦" not in long


def test_rerank_reorders_head_keeps_tail_and_overwrites_score() -> None:
    chunks = [chunk("a", "x"), chunk("b", "xxxx"), chunk("c", "xx"), chunk("d", "x" * 9)]
    out = asyncio.run(
        rerank_candidates("q", cands("a", "b", "c", "d"), chunks, ByLength(), top_k=3)
    )
    assert [m.chunk_id for m in out.matches] == [
        "b",
        "c",
        "a",
        "d",
    ]  # d ngoài top_k giữ nguyên chỗ đuôi
    assert [m.rank for m in out.matches] == [1, 2, 3, 4]
    assert out.matches[0].score == 4.0


def test_rerank_missing_chunk_keeps_rank_after_scored() -> None:
    out = asyncio.run(rerank_candidates("q", cands("a", "b"), [chunk("b", "xx")], ByLength()))
    assert [m.chunk_id for m in out.matches] == ["b", "a"]
