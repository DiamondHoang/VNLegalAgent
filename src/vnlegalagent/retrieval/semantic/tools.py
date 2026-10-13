"""Tool allow-list for the Semantic Retrieval Agent (member A).

One tool. The semantic agent can reach the embedding provider and Qdrant and
nothing else — no PostgreSQL, no Neo4j. That is enforced by this factory being
separate from the document one, not by a runtime check.
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.tools import BaseTool, tool

from vnlegalagent.contracts import SemanticCandidates
from vnlegalagent.ports import EmbeddingProvider, SemanticStore


def _json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, default=str)


def semantic_retrieval_tools(
    embedder: EmbeddingProvider,
    store: SemanticStore,
    recorder: list[SemanticCandidates] | None = None,
) -> list[BaseTool]:
    """Build the semantic agent's complete tool allow-list.

    ``recorder`` receives every result exactly as the store returned it. The
    agent builds its output from these, not from the model's structured
    response, so a model cannot invent a chunk ID or change a score — and a
    model that never produces a structured response (Ollama ignores the
    forced ``tool_choice``) still yields the candidates it searched for.
    """

    @tool
    async def semantic_search(
        query: str,
        doc_ids: list[str] | None = None,
        top_k: int = 20,
        min_score: float | None = None,
    ) -> str:
        """Find provisions semantically similar to a Vietnamese legal query.

        Write `query` as natural Vietnamese legal language — the wording you
        would expect to find in a provision, not keywords. The index was built
        from raw provision text, so plain phrasing works best.

        Pass `doc_ids` to search inside specific documents only. An empty list
        means "no document qualifies" and returns nothing; omit the argument
        entirely to search everything.

        `min_score` is a cosine threshold. Returns pointers only — chunk IDs
        and scores, never the text. Fetch the wording through the document
        retrieval step afterwards.
        """
        vector = await embedder.embed_query(query)
        candidates = await store.search(
            vector, doc_ids=doc_ids, top_k=top_k, min_score=min_score
        )
        if recorder is not None:
            recorder.append(candidates)
        return _json(
            {
                "count": len(candidates.matches),
                "matches": [
                    {
                        "rank": match.rank,
                        "chunk_id": match.chunk_id,
                        "doc_id": match.doc_id,
                        "score": round(match.score, 6),
                    }
                    for match in candidates.matches
                ],
            }
        )

    return [semantic_search]


#: Used by tests to assert nothing from the document lane leaked in.
SEMANTIC_TOOL_NAMES: frozenset[str] = frozenset({"semantic_search"})

__all__ = ["SEMANTIC_TOOL_NAMES", "semantic_retrieval_tools"]
