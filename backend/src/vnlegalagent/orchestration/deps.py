"""Phụ thuộc của một lượt chạy, truyền qua ports nên test thay bằng fake được."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime

from vnlegalagent.agents.hybrid_retrieval import HybridConfig
from vnlegalagent.agents.hybrid_retrieval.hybrid import LexicalSearch
from vnlegalagent.agents.query_planning.planner import Clock
from vnlegalagent.config import Limits
from vnlegalagent.ports import (
    DocumentStore,
    Embedder,
    LlmClient,
    RelationshipStore,
    Reranker,
    RunStore,
    SemanticStore,
)


@dataclass
class Deps:
    documents: DocumentStore
    semantic: SemanticStore
    relationships: RelationshipStore
    embedder: Embedder
    reranker: Reranker | None
    llm: LlmClient  # một thể hiện cho mỗi lượt: đếm request/token của lượt đó
    runs: RunStore
    limits: Limits
    hybrid: HybridConfig
    clock: Clock
    now: Callable[[], datetime]
    sleep: Callable[[float], Awaitable[None]] = field(default=asyncio.sleep)
    corpus_snapshot: str | None = None
    # Kênh BM25 (Bm25LexicalStore, chỉ mục có tên văn bản); None thì hybrid_search chỉ chạy kênh dense (chỉ dùng trong test).
    lexical: LexicalSearch | None = None
    # Biến thể prompt theo agent; app đặt "planner" từ QUERY_PLANNING_PROMPT, thiếu khóa là "zero_shot_description".
    prompt_variants: Mapping[str, str] = field(default_factory=dict)
