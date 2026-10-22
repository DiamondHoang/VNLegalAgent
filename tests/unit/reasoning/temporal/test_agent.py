#test_agent.py

from datetime import date
from pathlib import Path
import unittest
from unittest.mock import AsyncMock, patch

from vnlegalagent.contracts import (
    DocumentChangeResult,
    DocumentEvidence,
    RetrievalContext,
    TemporalValidityRequest,
    ValidityStatus,
)
from vnlegalagent.reasoning.temporal.agent import TemporalValidityAgent
from vnlegalagent.reasoning.temporal.service import evaluate_temporal_validity


class TemporalAgentTests(unittest.IsolatedAsyncioTestCase):
    async def test_rejects_response_when_rule_engine_tool_was_not_called(self):
        fixtures = Path(__file__).resolve().parents[3] / "fixtures"
        evidence = DocumentEvidence.model_validate_json(
            (fixtures / "member_b_document_evidence.json").read_text(
                encoding="utf-8"
            )
        )
        request = TemporalValidityRequest(
            as_of_date=date(2025, 6, 30),
            retrieval_context=RetrievalContext(
                documents=evidence.documents,
                document_chunks=[],
                relationship_trees=[],
            ),
            document_changes=DocumentChangeResult(
                document_change_trees=[]
            ),
        )
        expected = evaluate_temporal_validity(request)

        # Simulate a runtime returning an answer without executing any tool.
        runtime = AsyncMock()
        runtime.run.return_value = expected

        with patch(
            "vnlegalagent.reasoning.temporal.agent.ToolCallingAgent",
            return_value=runtime,
        ):
            agent = TemporalValidityAgent(object())

            with self.assertRaisesRegex(
                ValueError, "Temporal rule engine tool was not called"
            ):
                await agent.run(request)

    async def test_accepts_tool_result_and_rejects_rewritten_response(self):
        fixtures = Path(__file__).resolve().parents[3] / "fixtures"
        evidence = DocumentEvidence.model_validate_json(
            (fixtures / "member_b_document_evidence.json").read_text(
                encoding="utf-8"
            )
        )
        request = TemporalValidityRequest(
            as_of_date=date(2025, 6, 30),
            retrieval_context=RetrievalContext(
                documents=evidence.documents,
                document_chunks=[],
                relationship_trees=[],
            ),
            document_changes=DocumentChangeResult(
                document_change_trees=[]
            ),
        )
        expected = evaluate_temporal_validity(request)
        original_request = request.model_dump()

        for rewrite in (False, True):
            with self.subTest(rewrite=rewrite):
                async def fake_run(message, *, tools, output_model):
                    self.assertEqual(
                        [item.name for item in tools],
                        ["run_temporal_rule_engine"],
                    )
                    self.assertEqual(tools[0].args, {})

                    # Execute the actual exposed tool without using an LLM.
                    serialized = await tools[0].ainvoke({})
                    response = output_model.model_validate_json(serialized)

                    if rewrite:
                        # Derived invalid model output: alter a tool decision.
                        response.document_results[0].status = (
                            ValidityStatus.KHONG_XAC_DINH
                        )

                    return response

                runtime = AsyncMock()
                runtime.run.side_effect = fake_run

                with patch(
                    "vnlegalagent.reasoning.temporal.agent.ToolCallingAgent",
                    return_value=runtime,
                ):
                    agent = TemporalValidityAgent(object())

                    if rewrite:
                        with self.assertRaisesRegex(
                            ValueError,
                            "Temporal agent changed the rule engine result",
                        ):
                            await agent.run(request)
                    else:
                        result = await agent.run(request)
                        self.assertEqual(result, expected)

                self.assertEqual(request.model_dump(), original_request)