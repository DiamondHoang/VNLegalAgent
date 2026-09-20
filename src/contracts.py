"""JSON contracts shared by all VNLegalAgent agents.

The constructors intentionally return plain dictionaries so CLI output stays
serializable and does not require a validation framework.
"""

from __future__ import annotations

from typing import Any

JsonObject = dict[str, Any]


def retrieval_plan(query: str | None = None, steps: list[JsonObject] | None = None) -> JsonObject:
    return {"query": query, "steps": steps or []}


def document_evidence() -> JsonObject:
    return {"documents": [], "document_chunks": []}


def semantic_candidates() -> JsonObject:
    return {"matches": []}


def legal_relationships() -> JsonObject:
    return {"documents": []}


def retrieval_context() -> JsonObject:
    return {"documents": [], "document_chunks": [], "relationship_trees": []}


def document_change_result() -> JsonObject:
    return {"document_change_trees": []}


def validity_decision(as_of_date: str | None = None) -> JsonObject:
    return {
        "as_of_date": as_of_date,
        "document_results": [],
        "hierarchy_results": [],
        "conflicts": [],
        "missing_effective_dates": [],
    }


def grounded_legal_answer(as_of_date: str | None = None) -> JsonObject:
    return {
        "answer": None,
        "as_of_date": as_of_date,
        "supported_claims": [],
        "citations": [],
        "rejected_claims": [],
    }

