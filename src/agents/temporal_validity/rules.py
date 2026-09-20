"""Deterministic temporal rules belong here; an LLM must not override them."""

from src.contracts import JsonObject, validity_decision


def evaluate(payload: JsonObject) -> JsonObject:
    # Safe skeleton: unknown data produces no inferred legal conclusions.
    return validity_decision(payload.get("as_of_date"))
