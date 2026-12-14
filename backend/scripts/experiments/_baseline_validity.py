"""Score retrieved documents without consulting dataset labels or changing LLM answers."""

from datetime import date
from pathlib import Path
from time import perf_counter

from _baseline_common import write

from vnlegalagent.agents.temporal_validity_engine import run_temporal_rule_engine
from vnlegalagent.contracts.agents import (
    DocumentChangeResult,
    DocumentMetadata,
    RelationshipTree,
    RetrievalContext,
    TemporalValidityRequest,
)


def evaluate_validity(
    directory: Path,
    as_of: str | date,
    documents: list[DocumentMetadata],
    trees: list[RelationshipTree],
) -> dict[str, str]:
    start = perf_counter()
    request = TemporalValidityRequest(
        as_of_date=as_of,
        retrieval_context=RetrievalContext(
            documents=documents, document_chunks=[], relationship_trees=trees
        ),
        # Baselines do not extract provision-level changes. Never borrow E2E evidence.
        document_changes=DocumentChangeResult(document_change_trees=[]),
    )
    decision = run_temporal_rule_engine(request)
    write(
        directory / "temporal_validity_engine.json",
        {
            "stage": "temporal_validity_engine",
            "duration_ms": round((perf_counter() - start) * 1000, 3),
            "input": request.model_dump(mode="json"),
            "output": decision.model_dump(mode="json"),
        },
    )
    return {d.doc_id: d.status.value for d in decision.document_results}
