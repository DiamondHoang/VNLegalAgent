"""Semantic Retrieval Agent entry point (member A)."""

from langchain_core.language_models import BaseChatModel

from vnlegalagent.contracts import SemanticCandidates, SemanticRetrievalRequest
from vnlegalagent.orchestration.agent_tools import semantic_retrieval_tools
from vnlegalagent.orchestration.tool_agent import ToolCallingAgent
from vnlegalagent.ports import EmbeddingProvider, SemanticStore


class SemanticRetrievalAgent:
    def __init__(self, llm: BaseChatModel, embedder: EmbeddingProvider, store: SemanticStore) -> None:
        self._agent = ToolCallingAgent(llm, system_prompt="Find candidates using only the semantic-search tool.")
        self._tools = semantic_retrieval_tools(embedder, store)

    async def run(self, request: SemanticRetrievalRequest) -> SemanticCandidates:
        return await self._agent.run(request.model_dump_json(), tools=self._tools, output_model=SemanticCandidates)
