"""Legal Change Extraction Agent entry point (member C)."""

from langchain_core.language_models import BaseChatModel

from vnlegalagent.contracts import ChangeExtractionRequest, DocumentChangeResult
from vnlegalagent.orchestration.agent_tools import change_extraction_tools
from vnlegalagent.orchestration.tool_agent import ToolCallingAgent
from .prompts import SYSTEM_PROMPT


class LegalChangeExtractionAgent:
    def __init__(self, llm: BaseChatModel) -> None:
        self._agent = ToolCallingAgent(llm, system_prompt=SYSTEM_PROMPT)

    async def run(self, request: ChangeExtractionRequest) -> DocumentChangeResult:
        return await self._agent.run(
            request.model_dump_json(),
            tools=change_extraction_tools(request.retrieval_context),
            output_model=DocumentChangeResult,
        )
