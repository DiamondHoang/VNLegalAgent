"""Xếp lại 200 ứng viên bằng cross-encoder; text = `<tên văn bản> › <nguyên văn>` (+ ngữ cảnh điều cha).

Cấu hình đã chốt ở nhánh feature/document-semantic-retrieval (docs/retrieval-config.md):
tên văn bản là thứ có tác dụng (R@1 0,303 -> 0,440), tiền tố phân cấp hòa trong ±3 điểm nên BỎ.
Các hằng chuỗi dưới đây phải GIỐNG HỆT lúc đo: lệch một dấu cách là cross-encoder đọc chuỗi khác.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from vnlegalagent.contracts.agents import DocumentChunk, SemanticCandidates
from vnlegalagent.ports.reranker import Reranker
from vnlegalagent.agents.hybrid_retrieval.parent_context import (
    PARENT_MAX_LEN,
    dieu_heading,
    needs_context,
)

DEFAULT_RERANK_TOP_K = 200
DEFAULT_MAX_CONTENT_CHARS = 4000
TITLE_SEPARATOR = " › "
CONTEXT_OPEN = "  ⟦điều: "
CONTEXT_CLOSE = "⟧"


def build_rerank_text(
    chunk: DocumentChunk,
    *,
    doc_title: str | None = None,
    parent_context: str | None = None,
    max_content_chars: int = DEFAULT_MAX_CONTENT_CHARS,
) -> str:
    text = (chunk.content_text or "")[:max_content_chars]
    # Nguyên văn đặt trước, ngữ cảnh đặt sau: chạm trần token thì bị cắt là ngữ cảnh.
    if parent_context and needs_context(chunk, max_len=PARENT_MAX_LEN):
        heading = dieu_heading(chunk.hierarchy_path)
        inner = f"{heading} · {parent_context}" if heading else parent_context
        text = f"{text}{CONTEXT_OPEN}{inner}{CONTEXT_CLOSE}"
    title = (doc_title or "").strip()
    return f"{title}{TITLE_SEPARATOR}{text}" if title else text


async def rerank_candidates(
    question: str,
    candidates: SemanticCandidates,
    chunks: Sequence[DocumentChunk],
    reranker: Reranker,
    *,
    titles: Mapping[str, str] | None = None,
    contexts: Mapping[str, str] | None = None,
    top_k: int = DEFAULT_RERANK_TOP_K,
    max_content_chars: int = DEFAULT_MAX_CONTENT_CHARS,
) -> SemanticCandidates:
    """Chấm lại `top_k` đầu, đuôi giữ hạng truy xuất; hòa điểm phá bằng hạng truy xuất."""
    matches = list(candidates.matches)
    if not matches or not question.strip():
        return candidates
    by_id = {c.chunk_id: c for c in chunks}
    head, tail = matches[:top_k], matches[top_k:]
    scorable = [m for m in head if m.chunk_id in by_id]
    unscorable = [m for m in head if m.chunk_id not in by_id]
    if not scorable:
        return candidates
    titles, contexts = titles or {}, contexts or {}
    passages = [
        build_rerank_text(
            by_id[m.chunk_id],
            doc_title=titles.get(by_id[m.chunk_id].doc_id),
            parent_context=contexts.get(m.chunk_id),
            max_content_chars=max_content_chars,
        )
        for m in scorable
    ]
    scores = await reranker.rerank(question, passages)
    if len(scores) != len(scorable):
        raise ValueError(f"Reranker trả {len(scores)} điểm cho {len(scorable)} cặp")
    order = sorted(range(len(scorable)), key=lambda i: (-scores[i], scorable[i].rank))
    final = [scorable[i].model_copy(update={"score": scores[i]}) for i in order] + unscorable + tail
    return SemanticCandidates(
        matches=[m.model_copy(update={"rank": p}) for p, m in enumerate(final, start=1)]
    )
