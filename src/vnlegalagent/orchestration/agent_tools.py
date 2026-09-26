"""Suggested per-agent LangChain tool skeletons.

These factories are reference implementations, not a frozen tool contract. The
member owning an agent may merge, split, rename, add, or remove its tools while
preserving the agent boundary, shared Pydantic contracts, and safety invariants.
At runtime, each factory returns the complete allow-list visible to one agent;
keeping factories separate prevents an LLM from calling another agent's
infrastructure.
"""

import json
from collections.abc import Sequence
from datetime import date
from typing import TYPE_CHECKING, Any

from langchain_core.tools import BaseTool, tool

from vnlegalagent.contracts import (
    EvidenceFusionRequest,
    RelationshipType,
    TemporalValidityRequest,
)
from vnlegalagent.ports import (
    DocumentStore,
    EmbeddingProvider,
    RelationshipStore,
    SemanticStore,
)
from vnlegalagent.reasoning.fusion.service import fuse_evidence
from vnlegalagent.reasoning.temporal.service import evaluate_temporal_validity

if TYPE_CHECKING:  # pragma: no cover
    from vnlegalagent.retrieval.document.collector import EvidenceCollector


def _json(value: Any) -> str:
    if hasattr(value, "model_dump_json"):
        return value.model_dump_json()
    if isinstance(value, list):
        return json.dumps(
            [item.model_dump(mode="json") if hasattr(item, "model_dump") else item for item in value],
            ensure_ascii=False,
        )
    return json.dumps(value, ensure_ascii=False, default=str)


def query_planning_tools(capability_catalog: Sequence[Any]) -> list[BaseTool]:
    @tool
    def list_retrieval_capabilities() -> str:
        """List the retrieval agents, accepted inputs, outputs, and constraints."""
        return _json(list(capability_catalog))

    return [list_retrieval_capabilities]


# ---------------------------------------------------------------------------
# Member A's retrieval lanes own their tool definitions.
#
# These two factories now live next to the services they call, in
# ``retrieval/document/tools.py`` and ``retrieval/semantic/tools.py``. They are
# re-exported here so existing orchestration imports keep working, and so that
# edits to member A's tools no longer collide with edits to this file.
# ---------------------------------------------------------------------------


def document_retrieval_tools(
    store: DocumentStore,
    collector: "EvidenceCollector | None" = None,
) -> list[BaseTool]:
    """Return the Legal Document Retrieval Agent's complete allow-list.

    ``collector`` keeps verbatim provision text out of the model's structured
    output. When omitted a throwaway collector is created, which is fine for
    callers that only need the tool schemas.
    """
    from vnlegalagent.retrieval.document.collector import EvidenceCollector as _Collector
    from vnlegalagent.retrieval.document.tools import (
        document_retrieval_tools as _document_retrieval_tools,
    )

    return _document_retrieval_tools(store, collector or _Collector())


def semantic_retrieval_tools(
    embedder: EmbeddingProvider, store: SemanticStore
) -> list[BaseTool]:
    """Return the Semantic Retrieval Agent's complete allow-list."""
    from vnlegalagent.retrieval.semantic.tools import (
        semantic_retrieval_tools as _semantic_retrieval_tools,
    )

    return _semantic_retrieval_tools(embedder, store)




def relationship_retrieval_tools(store: RelationshipStore) -> list[BaseTool]:
    @tool
    async def get_incoming_legal_relationships(
        document_ids: list[str],
        relationship_types: list[RelationshipType],
        max_depth: int = 5,
    ) -> str:
        """Traverse selected incoming relationships for known documents."""
        return _json(await store.get_incoming_trees(
            document_ids,
            relationship_types=relationship_types,
            max_depth=max_depth,
        ))

    return [get_incoming_legal_relationships]


def evidence_fusion_tools() -> list[BaseTool]:
    @tool
    def merge_and_deduplicate_evidence(request: EvidenceFusionRequest) -> str:
        """Deterministically merge retrieval outputs and deduplicate evidence."""
        return _json(fuse_evidence(request))

    return [merge_and_deduplicate_evidence]


def change_extraction_tools(retrieval_context: Any) -> list[BaseTool]:
    @tool
    def inspect_change_source_evidence() -> str:
        """Read the bounded relationship trees and official chunks allowed for extraction."""
        return _json(retrieval_context)

    return [inspect_change_source_evidence]


def temporal_validity_tools() -> list[BaseTool]:
    @tool
    def run_temporal_rule_engine(request: TemporalValidityRequest) -> str:
        """Compute legal validity as of a date using the deterministic rule engine."""
        return _json(evaluate_temporal_validity(request))

    return [run_temporal_rule_engine]


def grounded_answer_tools(
    retrieval_context: Any,
    document_changes: Any,
    validity_decision: Any,
    *,
    as_of_date: date | None,
) -> list[BaseTool]:
    @tool
    def inspect_answer_evidence() -> str:
        """Read relationships, extracted changes, and the locked temporal decision."""
        return _json({
            "as_of_date": as_of_date,
            "retrieval_context": retrieval_context,
            "document_changes": document_changes,
            "validity_decision": validity_decision,
        })

    return [inspect_answer_evidence]
