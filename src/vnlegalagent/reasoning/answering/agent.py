"""Grounded Answer Agent entry point (member C)."""

from langchain_core.language_models import BaseChatModel

from vnlegalagent.contracts import GroundedAnswerRequest, GroundedLegalAnswer
from vnlegalagent.orchestration.agent_tools import grounded_answer_tools
from vnlegalagent.orchestration.tool_agent import ToolCallingAgent
from .prompts import SYSTEM_PROMPT


class GroundedAnswerAgent:
    def __init__(self, llm: BaseChatModel) -> None:
        self._agent = ToolCallingAgent(llm, system_prompt=SYSTEM_PROMPT)

    async def run(self, request: GroundedAnswerRequest) -> GroundedLegalAnswer:
        return await self._agent.run(
            request.model_dump_json(),
            tools=grounded_answer_tools(
                request.retrieval_context,
                request.document_changes,
                request.validity_decision,
                as_of_date=request.as_of_date,
            ),
            output_model=GroundedLegalAnswer,
        )
