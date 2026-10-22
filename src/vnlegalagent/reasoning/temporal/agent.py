"""Temporal Validity Agent entry point (member B)."""

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import tool

from vnlegalagent.contracts import TemporalValidityRequest, ValidityDecision

from vnlegalagent.orchestration.tool_agent import ToolCallingAgent

from .service import evaluate_temporal_validity


class TemporalValidityAgent:
    def __init__(self, llm: BaseChatModel) -> None:
        self._agent = ToolCallingAgent(
            llm,
            system_prompt=(
                "Always call run_temporal_rule_engine."
                "Return its validity decision unchanged."
            ),
        )

    async def run(self, request: TemporalValidityRequest) -> ValidityDecision:
        bound_request = request.model_copy(deep=True)
        tool_result: ValidityDecision | None = None

        @tool
        def run_temporal_rule_engine() -> str:
            """Evaluate the original request using deterministic validity rules."""
            nonlocal tool_result
            tool_result = evaluate_temporal_validity(bound_request)
            return tool_result.model_dump_json()

        result = await self._agent.run(
            bound_request.model_dump_json(),
            tools=[run_temporal_rule_engine],
            output_model=ValidityDecision,
        )

        if tool_result is None:
            raise ValueError("Temporal rule engine tool was not called")

        if result != tool_result:
            raise ValueError("Temporal agent changed the rule engine result")
        
        return tool_result
