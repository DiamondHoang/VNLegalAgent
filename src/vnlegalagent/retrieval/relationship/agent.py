"""Legal Relationship Agent entry point (member B)."""

from langchain_core.language_models import BaseChatModel

from vnlegalagent.contracts import LegalRelationships, RelationshipRetrievalRequest
from vnlegalagent.orchestration.agent_tools import relationship_retrieval_tools
from vnlegalagent.orchestration.tool_agent import ToolCallingAgent
from vnlegalagent.ports import RelationshipStore


class LegalRelationshipAgent:
    def __init__(self, llm: BaseChatModel, store: RelationshipStore) -> None:
        self._agent = ToolCallingAgent(
            llm,
            system_prompt=(
                "Retrieve selected incoming document relationships using only the "
                "graph tool. Preserve relationship type, name, category, and "
                "changes_document exactly as stored; do not infer legal changes."
            ),
        )
        self._tools = relationship_retrieval_tools(store)

    async def run(self, request: RelationshipRetrievalRequest) -> LegalRelationships:
        return await self._agent.run(
            request.model_dump_json(),
            tools=self._tools,
            output_model=LegalRelationships,
        )
