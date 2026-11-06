"""Semantic Retrieval Agent and its use cases (member A)."""

from .agent import SemanticRetrievalAgent
from .handoff import doc_titles, parent_context_map
from .hierarchy_text import render
from .parent_context import (
    PARENT_CHARS,
    PARENT_MAX_LEN,
    PARENT_SIBLINGS,
    ClauseReader,
    parent_contexts,
)
from .rerank import (
    DEFAULT_RERANK_TOP_K,
    RERANK_VARIANT,
    TITLE_SEPARATOR,
    Reranker,
    build_rerank_text,
    rerank_candidates,
)
from .service import (
    FINAL_TOP_K,
    chunk_ids_in_rank_order,
    retrieve_hybrid_candidates,
    retrieve_semantic_candidates,
    take_top,
)
from .tools import SEMANTIC_TOOL_NAMES, semantic_retrieval_tools

__all__ = [
    "ClauseReader",
    "FINAL_TOP_K",
    "DEFAULT_RERANK_TOP_K",
    "PARENT_CHARS",
    "PARENT_MAX_LEN",
    "PARENT_SIBLINGS",
    "RERANK_VARIANT",
    "SEMANTIC_TOOL_NAMES",
    "TITLE_SEPARATOR",
    "Reranker",
    "SemanticRetrievalAgent",
    "build_rerank_text",
    "chunk_ids_in_rank_order",
    "doc_titles",
    "parent_context_map",
    "parent_contexts",
    "render",
    "rerank_candidates",
    "retrieve_hybrid_candidates",
    "retrieve_semantic_candidates",
    "semantic_retrieval_tools",
    "take_top",
]
