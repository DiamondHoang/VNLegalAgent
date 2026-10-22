#test_service.py

import json
from pathlib import Path
import unittest
from unittest.mock import AsyncMock

from vnlegalagent.contracts import (
    LegalRelationships,
    RelationshipRetrievalRequest,
    RelationshipType,
)
from vnlegalagent.ports import RelationshipStore
from vnlegalagent.retrieval.relationship.service import retrieve_relationships


class RelationshipServiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_forwards_request_and_preserves_store_result(self):
        fixtures = Path(__file__).resolve().parents[3] / "fixtures"
        metadata = json.loads(
            (fixtures / "member_b_metadata.json").read_text(encoding="utf-8")
        )
        root = next(row for row in metadata if row["id"] == "179420")

        # An isolated store response, not a claim about the complete live graph.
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
            relationship_types=[RelationshipType.CAN_CU],
            max_depth=1,
        )
        store = AsyncMock(spec=RelationshipStore)
        store.get_incoming_trees.return_value = expected

        result = await retrieve_relationships(request, store)

        store.get_incoming_trees.assert_awaited_once_with(
            request.document_ids,
            relationship_types=request.relationship_types,
            max_depth=request.max_depth,
        )
        self.assertEqual(result, expected)