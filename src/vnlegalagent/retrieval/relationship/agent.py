"""Legal Relationship Agent entry point (member B)."""

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import tool

from vnlegalagent.contracts import (
    LegalRelationships, 
    RelationshipRetrievalRequest,
    RelationshipType,
)

from vnlegalagent.orchestration.tool_agent import ToolCallingAgent
from vnlegalagent.ports import RelationshipStore
from .service import retrieve_relationships


class LegalRelationshipAgent:
    def __init__(self, llm: BaseChatModel, store: RelationshipStore) -> None:
        self._store = store
        self._agent = ToolCallingAgent(
            llm,
            system_prompt=(
                "Retrieve selected incoming document relationships using only the "
                "graph tool. Preserve relationship type, name, category, and "
                "changes_document exactly as stored; do not infer legal changes."
                " Return all tool results unchanged. If you call the tool "
                "multiple times, concatenate their document lists in tool "
                "completion order without deduplicating"
            ),
        )

    async def run(self, request: RelationshipRetrievalRequest) -> LegalRelationships:
        tool_results: list[LegalRelationships] = []

        @tool
        async def get_incoming_legal_relationships(
            document_ids: list[str],
            relationship_types: list[RelationshipType],
            max_depth: int = 5,
        ) -> str:
            """Traverse selected incoming relationships for known documents."""

            relationships = await retrieve_relationships(
                RelationshipRetrievalRequest(
                    document_ids=document_ids,
                    relationship_types=relationship_types,
                    max_depth=max_depth,
                ),
                self._store,
            )
            tool_results.append(relationships.model_copy(deep=True))
            return relationships.model_dump_json()

        result = await self._agent.run(
            request.model_dump_json(),
            tools=[get_incoming_legal_relationships],
            output_model=LegalRelationships,
        )

        if not tool_results:
            raise ValueError("Relationship retrieval tool was not called")

        expected = LegalRelationships(
            documents=[
                root 
                for relationships in tool_results
                for root in relationships.documents
            ]
        )

        if result != expected:
            raise ValueError("Relationship agent changed the tool result")

        return expected
