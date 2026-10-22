#test_agent
import json
from pathlib import Path
import unittest
from unittest.mock import AsyncMock, patch

from vnlegalagent.contracts import (
    LegalRelationships,
    RelationshipRetrievalRequest,
    RelationshipType,
)
from vnlegalagent.ports import RelationshipStore
from vnlegalagent.retrieval.relationship.agent import LegalRelationshipAgent


class RelationshipAgentTests(unittest.IsolatedAsyncioTestCase):
    async def test_exposes_graph_tool_and_forwards_arguments(self):
        fixtures = Path(__file__).resolve().parents[3] / "fixtures"
        metadata = json.loads(
            (fixtures / "member_b_metadata.json").read_text(encoding="utf-8")
        )
        root = next(row for row in metadata if row["id"] == "179420")

        # BAN_DICH is absent from our selected fixture subgraph.
        expected = LegalRelationships.model_validate({
            "documents": [{
                "document_id": root["id"],
                "metadata": {
                    key: value for key, value in root.items() if key != "id"
                },
                "affected_by": [],
            }]
        })
        request = RelationshipRetrievalRequest(
            document_ids=[root["id"]],
            relationship_types=[RelationshipType.BAN_DICH],
            max_depth=2,
        )

        store = AsyncMock(spec=RelationshipStore)
        store.get_incoming_trees.return_value = expected

        async def fake_run(message, *, tools, output_model):
            received = RelationshipRetrievalRequest.model_validate_json(message)
            self.assertEqual(received, request)
            self.assertEqual(
                [item.name for item in tools],
                ["get_incoming_legal_relationships"],
            )

            serialized = await tools[0].ainvoke(
                received.model_dump(mode="json")
            )
            return output_model.model_validate_json(serialized)

        runtime = AsyncMock()
        runtime.run.side_effect = fake_run

        with patch(
            "vnlegalagent.retrieval.relationship.agent.ToolCallingAgent",
            return_value=runtime,
        ):
            agent = LegalRelationshipAgent(object(), store)
            result = await agent.run(request)

        self.assertEqual(result, expected)
        store.get_incoming_trees.assert_awaited_once_with(
            request.document_ids,
            relationship_types=request.relationship_types,
            max_depth=request.max_depth,
        )

    async def test_rejects_response_when_graph_tool_was_not_called(self):
        request = RelationshipRetrievalRequest(
            document_ids=["179420"],
            relationship_types=[RelationshipType.CAN_CU],
            max_depth=2,
        )
        store = AsyncMock(spec=RelationshipStore)

        # Simulate the model returning without retrieving evidence.
        runtime = AsyncMock()
        runtime.run.return_value = LegalRelationships(documents=[])

        with patch(
            "vnlegalagent.retrieval.relationship.agent.ToolCallingAgent",
            return_value=runtime,
        ):
            agent = LegalRelationshipAgent(object(), store)

            with self.assertRaisesRegex(
                ValueError, "Relationship retrieval tool was not called"
            ):
                await agent.run(request)

        store.get_incoming_trees.assert_not_awaited()

    async def test_rejects_response_that_discards_graph_results(self):
        fixtures = Path(__file__).resolve().parents[3] / "fixtures"
        metadata = json.loads(
            (fixtures / "member_b_metadata.json").read_text(encoding="utf-8")
        )
        root = next(row for row in metadata if row["id"] == "179420")

        expected = LegalRelationships.model_validate({
            "documents": [{
                "document_id": root["id"],
                "metadata": {
                    key: value for key, value in root.items() if key != "id"
                },
                "affected_by": [],
            }]
        })
        request = RelationshipRetrievalRequest(
            document_ids=[root["id"]],
            relationship_types=[RelationshipType.BAN_DICH],
            max_depth=2,
        )
        store = AsyncMock(spec=RelationshipStore)
        store.get_incoming_trees.return_value = expected

        async def fake_run(message, *, tools, output_model):
            await tools[0].ainvoke(request.model_dump(mode="json"))
            # Deliberately discard the retrieved root: invalid model behavior.
            return LegalRelationships(documents=[])

        runtime = AsyncMock()
        runtime.run.side_effect = fake_run

        with patch(
            "vnlegalagent.retrieval.relationship.agent.ToolCallingAgent",
            return_value=runtime,
        ):
            agent = LegalRelationshipAgent(object(), store)

            with self.assertRaisesRegex(
                ValueError, "Relationship agent changed the tool result"
            ):
                await agent.run(request)