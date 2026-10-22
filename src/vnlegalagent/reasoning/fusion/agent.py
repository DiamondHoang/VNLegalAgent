"""Evidence Fusion Agent entry point"""

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import tool

from vnlegalagent.contracts import EvidenceFusionRequest, RetrievalContext
from vnlegalagent.orchestration.tool_agent import ToolCallingAgent

from .service import fuse_evidence

class EvidenceFusionAgent:
    def __init__(self, llm: BaseChatModel) -> None:
        self._agent = ToolCallingAgent(
            llm, 
            system_prompt=(
                "Always call merge_and_deduplicate_evidence "
                "Return its result unchanged."
            ),
        )

    async def run(self, request: EvidenceFusionRequest) -> RetrievalContext:
        bound_request = request.model_copy(deep=True)
        tool_result: RetrievalContext | None = None

        @tool
        def merge_and_deduplicate_evidence() -> str:
            """Merge teh original retrieval evidence using deterministic rules"""
            nonlocal tool_result
            tool_result = fuse_evidence(bound_request)
            return tool_result.model_dump_json()

        result = await self._agent.run(
            bound_request.model_dump_json(),
            tools=[merge_and_deduplicate_evidence],
            output_model=RetrievalContext,
        )

        if tool_result is None:
            raise ValueError("Evidence fusion tool was not called")

        if result != tool_result:
            raise ValueError("Evidence fusion agent changed the tool result")

        return result
