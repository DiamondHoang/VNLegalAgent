"""Qdrant is never a source of official content.

Three layers enforce this and each is asserted here: the contract has no text
field, the adapter requests only two payload keys, and the tool serialises only
pointers.
"""

from __future__ import annotations

import json
import unittest

from pydantic import ValidationError

from vnlegalagent.contracts import SemanticCandidate, SemanticCandidates
from vnlegalagent.infrastructure.qdrant.semantic_store import (
    PAYLOAD_FIELDS,
    QdrantSemanticStore,
)
from vnlegalagent.retrieval.semantic.tools import semantic_retrieval_tools

from tests.unit.retrieval.fakes import (
    FakeEmbeddingProvider,
    FakeSemanticStore,
    load_chunks,
)


class RecordingClient:
    """Capture the query_points arguments without a Qdrant server."""

    def __init__(self) -> None:
        self.kwargs: dict = {}

    async def query_points(self, **kwargs):
        self.kwargs = kwargs
        return []


class NoContentLeakTests(unittest.IsolatedAsyncioTestCase):
    def test_contract_has_no_text_field(self) -> None:
        self.assertEqual(
            set(SemanticCandidate.model_fields),
            {"rank", "qdrant_id", "chunk_id", "doc_id", "score"},
        )

    def test_contract_rejects_a_text_field(self) -> None:
        with self.assertRaises(ValidationError):
            SemanticCandidate(
                rank=1,
                qdrant_id="q",
                chunk_id="c",
                doc_id="d",
                score=0.5,
                content_text="đây là nội dung không được phép",
            )

    def test_serialised_candidates_carry_no_content(self) -> None:
        chunk = load_chunks()[0]
        payload = SemanticCandidates(
            matches=[
                SemanticCandidate(
                    rank=1,
                    qdrant_id=chunk.qdrant_id,
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    score=0.87,
                )
            ]
        ).model_dump_json()
        self.assertNotIn("content", payload)
        self.assertNotIn(chunk.content_text[:40], payload)

    async def test_adapter_requests_only_two_payload_keys(self) -> None:
        client = RecordingClient()
        store = QdrantSemanticStore(client)
        await store.search([0.0] * 1024, top_k=5)

        self.assertEqual(client.kwargs["with_payload"], PAYLOAD_FIELDS)
        self.assertEqual(sorted(PAYLOAD_FIELDS), ["chunk_id", "doc_id"])
        self.assertFalse(client.kwargs["with_vectors"])

    async def test_adapter_uses_the_current_query_api(self) -> None:
        client = RecordingClient()
        await QdrantSemanticStore(client).search([0.0] * 1024)
        # query_points, not the deprecated search().
        self.assertIn("query", client.kwargs)
        self.assertIn("score_threshold", client.kwargs)

    async def test_tool_output_contains_only_pointers(self) -> None:
        chunk = load_chunks()[0]
        store = FakeSemanticStore(
            candidates=[
                SemanticCandidate(
                    rank=1,
                    qdrant_id=chunk.qdrant_id,
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    score=0.9,
                )
            ]
        )
        tool = semantic_retrieval_tools(FakeEmbeddingProvider(), store)[0]
        raw = await tool.ainvoke({"query": "quy định về xử phạt"})
        payload = json.loads(raw)

        self.assertNotIn("content", raw)
        self.assertEqual(
            set(payload["matches"][0]), {"rank", "chunk_id", "doc_id", "score"}
        )


if __name__ == "__main__":
    unittest.main()
