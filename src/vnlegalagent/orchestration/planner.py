"""Query Planning Agent and initial entry-agent selection (member C)."""

from vnlegalagent.contracts import QueryPlanningRequest, RetrievalPlan
from langchain_core.language_models import BaseChatModel

from .agent_tools import query_planning_tools
from .tool_agent import ToolCallingAgent


class QueryPlanningAgent:
    def __init__(self, llm: BaseChatModel) -> None:
        self._agent = ToolCallingAgent(
            llm,
            system_prompt=(
                "Inspect the retrieval capability catalog, then select exactly one "
                "entry agent: LEGAL_DOCUMENT_RETRIEVAL or SEMANTIC_RETRIEVAL. "
                "Return only the original query and selected_agent."
            ),
        )

    async def run(self, request: QueryPlanningRequest) -> RetrievalPlan:
        return await self._agent.run(request.model_dump_json(), tools=query_planning_tools(request.capability_catalog), output_model=RetrievalPlan)
