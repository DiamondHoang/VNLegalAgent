"""Query Planning Agent and initial retrieval-plan validation (member C)."""

from vnlegalagent.contracts import QueryPlanningRequest, RetrievalPlan
from vnlegalagent.ports import LLMProvider


class QueryPlanningAgent:
    def __init__(self, llm: LLMProvider) -> None:
        self._llm = llm

    async def run(self, request: QueryPlanningRequest) -> RetrievalPlan:
        raise NotImplementedError("Member C: create and validate the initial plan")
