"""Deterministic retrieval executor with dynamic workflow expansion (member C)."""

from vnlegalagent.contracts import RetrievalPlan

from .state import WorkflowState


class RetrievalPlanExecutor:
    async def run(self, plan: RetrievalPlan, state: WorkflowState) -> WorkflowState:
        raise NotImplementedError(
            "Member C: execute selected_agent and dynamically expand retrieval"
        )
