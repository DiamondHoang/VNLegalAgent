"""Semantic Retrieval Agent entry point (member A).

The model's job is to phrase a good query and choose filters. Its structured
output is treated as a *selection hint only*: every candidate returned by this
agent comes from what the ``semantic_search`` tool actually received from the
store. Two reasons:

* ``create_agent`` forces the structured output tool with
  ``tool_choice="any"``, but ``ChatOllama`` ignores ``tool_choice``. A model
  can therefore finish with plain text and ``structured_response = None``.
  That used to crash here with ``'NoneType' object has no attribute
  'matches'``.
* A model that does answer can still retype a ``chunk_id`` wrongly or change a
  score, and a wrong score silently reorders the provisions fetched afterwards.

Rank is always recomputed from the store's scores, and the request's
``doc_ids``, ``top_k`` and ``min_score`` are re-applied on the way out, so the
model can narrow a search but never widen it.
"""

from __future__ import annotations

import logging

from langchain_core.language_models import BaseChatModel

from vnlegalagent.contracts import (
    SemanticCandidate,
    SemanticCandidates,
    SemanticRetrievalRequest,
)
from vnlegalagent.infrastructure.qdrant.semantic_store import MAX_TOP_K
from vnlegalagent.orchestration.tool_agent import ToolCallingAgent
from vnlegalagent.ports import EmbeddingProvider, SemanticStore

from .service import _normalise, retrieve_semantic_candidates
from .tools import semantic_retrieval_tools

logger = logging.getLogger(__name__)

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
        self._embedder = embedder
        self._store = store

    async def run(self, request: SemanticRetrievalRequest) -> SemanticCandidates:
        # `doc_ids=[]` means "no document qualifies": nothing to ask the model.
        if request.doc_ids is not None and len(request.doc_ids) == 0:
            return SemanticCandidates(matches=[])

        recorded: list[SemanticCandidates] = []
        tools = semantic_retrieval_tools(self._embedder, self._store, recorder=recorded)
        selection = await self._agent.run(
            request.model_dump_json(),
            tools=tools,
            output_model=SemanticCandidates,
        )

        if not recorded:
            logger.warning(
                "Semantic agent finished without calling semantic_search; "
                "falling back to a deterministic search on the original query."
            )
            return await retrieve_semantic_candidates(
                request, self._embedder, self._store
            )

        observed = _best_per_chunk(recorded)
        chosen = _apply_selection(observed, selection)
        if request.doc_ids is not None:
            scope = set(request.doc_ids)
            chosen = [match for match in chosen if match.doc_id in scope]

        return _normalise(
            SemanticCandidates(matches=chosen),
            top_k=max(1, min(int(request.top_k), MAX_TOP_K)),
            min_score=request.min_score,
        )


def _best_per_chunk(results: list[SemanticCandidates]) -> dict[str, SemanticCandidate]:
    """Merge every search the model ran, keeping the highest score per chunk."""
    best: dict[str, SemanticCandidate] = {}
    for result in results:
        for match in result.matches:
            current = best.get(match.chunk_id)
            if current is None or match.score > current.score:
                best[match.chunk_id] = match
    return best


def _apply_selection(
    observed: dict[str, SemanticCandidate],
    selection: SemanticCandidates | None,
) -> list[SemanticCandidate]:
    """Restrict to the model's picks, using the store's rows for each pick.

    No structured output, an empty selection, or a selection made only of IDs
    no tool returned all mean the same thing: keep everything observed.
    """
    if selection is None:
        logger.warning(
            "Semantic agent returned no structured output (the model answered "
            "without calling the output tool); using the search results as-is."
        )
        return list(observed.values())

    picked = [observed[m.chunk_id] for m in selection.matches if m.chunk_id in observed]
    unknown = [m.chunk_id for m in selection.matches if m.chunk_id not in observed]
    if unknown:
        logger.warning(
            "Model selected chunk IDs that no search returned; dropping them: %s",
            unknown,
        )
    if not picked:
        return list(observed.values())
    # A chunk named twice by the model is kept once.
    return list({match.chunk_id: match for match in picked}.values())


__all__ = ["SYSTEM_PROMPT", "SemanticRetrievalAgent"]
