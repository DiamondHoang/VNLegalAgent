"""Retrieval capability catalog supplied to the query planner (member C)."""

from vnlegalagent.contracts import RetrievalCapability


def build_retrieval_capability_catalog() -> list[RetrievalCapability]:
    raise NotImplementedError(
        "Member C: describe the document and semantic entry capabilities"
    )
