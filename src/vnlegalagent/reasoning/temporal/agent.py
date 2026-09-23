"""Temporal Validity Agent entry point (member B)."""

from langchain_core.language_models import BaseChatModel

from vnlegalagent.contracts import TemporalValidityRequest, ValidityDecision
from vnlegalagent.orchestration.agent_tools import temporal_validity_tools
from vnlegalagent.orchestration.tool_agent import ToolCallingAgent


class TemporalValidityAgent:
    def __init__(self, llm: BaseChatModel) -> None:
        self._agent = ToolCallingAgent(
            llm,
            system_prompt=(
                "Always call the temporal rule engine for every retrieved document, "
                "including documents whose relationship nodes have no extracted "
                "changes. Never change its validity decision."
            ),
        )

    async def run(self, request: TemporalValidityRequest) -> ValidityDecision:
        return await self._agent.run(
            request.model_dump_json(),
            tools=temporal_validity_tools(),
            output_model=ValidityDecision,
        )
