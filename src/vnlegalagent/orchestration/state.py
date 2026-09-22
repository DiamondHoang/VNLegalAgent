"""Typed workflow state shared by orchestration steps (member C)."""

from dataclasses import dataclass, field
from datetime import date
from typing import Any


@dataclass(slots=True)
class WorkflowState:
    query: str
    as_of_date: date | None = None
    retrieval_outputs: list[dict[str, Any]] = field(default_factory=list)
