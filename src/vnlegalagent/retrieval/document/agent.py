"""Legal Document Retrieval Agent entry point (member A)."""

from langchain_core.language_models import BaseChatModel

from vnlegalagent.contracts import DocumentEvidence, DocumentRetrievalRequest
from vnlegalagent.orchestration.agent_tools import document_retrieval_tools
from vnlegalagent.orchestration.tool_agent import ToolCallingAgent
from vnlegalagent.ports import DocumentStore


class LegalDocumentRetrievalAgent:
    def __init__(self, llm: BaseChatModel, store: DocumentStore) -> None:
        self._agent = ToolCallingAgent(llm, system_prompt="Retrieve official legal evidence using only the provided tools.")
        self._tools = document_retrieval_tools(store)

    async def run(self, request: DocumentRetrievalRequest) -> DocumentEvidence:
        return await self._agent.run(request.model_dump_json(), tools=self._tools, output_model=DocumentEvidence)
