"""Evidence Fusion Agent entry point (member B)."""

from langchain_core.language_models import BaseChatModel

from vnlegalagent.contracts import EvidenceFusionRequest, RetrievalContext
from vnlegalagent.orchestration.agent_tools import evidence_fusion_tools
from vnlegalagent.orchestration.tool_agent import ToolCallingAgent


class EvidenceFusionAgent:
    def __init__(self, llm: BaseChatModel) -> None:
        self._agent = ToolCallingAgent(llm, system_prompt="Always call the deterministic fusion tool and return its result without invention.")

    async def run(self, request: EvidenceFusionRequest) -> RetrievalContext:
        return await self._agent.run(request.model_dump_json(), tools=evidence_fusion_tools(), output_model=RetrievalContext)
