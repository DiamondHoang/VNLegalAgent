"""Semantic Retrieval Agent entry point (member A).

Unlike the document lane, ``SemanticCandidates`` is small and carries no
verbatim text, so using it directly as ``response_format`` is safe. The one
thing not trusted from the model is ``rank``: the service reassigns it from
the store's ordering, because a model that reorders candidates silently
reorders the provisions fetched afterwards.
"""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from vnlegalagent.contracts import SemanticCandidates, SemanticRetrievalRequest
from vnlegalagent.orchestration.tool_agent import ToolCallingAgent
from vnlegalagent.ports import EmbeddingProvider, SemanticStore

from .service import _normalise
from .tools import semantic_retrieval_tools

SYSTEM_PROMPT = """\
You find candidate provisions in a Vietnamese legal corpus using only the \
semantic search tool.

Your job is to turn the request into a good semantic query: phrase it the way \
a provision would be worded, not as keywords. Choose `top_k` and `min_score` \
deliberately — every candidate you return is fetched in full afterwards, so a \
large `top_k` is not free.

Restrict the search with `doc_ids` when the request is already scoped to known \
documents.

Return the matches exactly as the tool reported them. Never invent a chunk id, \
never reorder results, and never include provision text — you are not given \
any.\
"""


class SemanticRetrievalAgent:
    """Turn a :class:`SemanticRetrievalRequest` into :class:`SemanticCandidates`."""

    def __init__(
        self,
        llm: BaseChatModel,
        embedder: EmbeddingProvider,
        store: SemanticStore,
    ) -> None:
        self._agent = ToolCallingAgent(llm, system_prompt=SYSTEM_PROMPT)
        self._tools = semantic_retrieval_tools(embedder, store)

    async def run(self, request: SemanticRetrievalRequest) -> SemanticCandidates:
        candidates = await self._agent.run(
            request.model_dump_json(),
            tools=self._tools,
            output_model=SemanticCandidates,
        )
        # Rank is recomputed, not trusted.
        return _normalise(
            candidates,
            top_k=request.top_k,
            min_score=request.min_score,
        )


__all__ = ["SYSTEM_PROMPT", "SemanticRetrievalAgent"]
