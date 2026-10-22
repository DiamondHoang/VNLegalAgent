#test_agent
from pathlib import Path
import unittest
from unittest.mock import AsyncMock, patch

from vnlegalagent.contracts import DocumentEvidence, EvidenceFusionRequest
from vnlegalagent.reasoning.fusion.agent import EvidenceFusionAgent
from vnlegalagent.reasoning.fusion.service import fuse_evidence


class EvidenceFusionAgentTests(unittest.IsolatedAsyncioTestCase):
    async def test_rejects_response_when_fusion_tool_was_not_called(self):
        fixtures = Path(__file__).resolve().parents[3] / "fixtures"
        evidence = DocumentEvidence.model_validate_json(
            (fixtures / "member_b_document_evidence.json").read_text(
                encoding="utf-8"
            )
        )
        request = EvidenceFusionRequest(document_evidence=[evidence])
        expected = fuse_evidence(request)

        # Return a valid answer while skipping the mandatory tool.
        runtime = AsyncMock()
        runtime.run.return_value = expected

        with patch(
            "vnlegalagent.reasoning.fusion.agent.ToolCallingAgent",
            return_value=runtime,
        ):
            agent = EvidenceFusionAgent(object())

            with self.assertRaisesRegex(
                ValueError, "Evidence fusion tool was not called"
            ):
                await agent.run(request)

    async def test_accepts_tool_result_and_rejects_rewritten_response(self):
        fixtures = Path(__file__).resolve().parents[3] / "fixtures"
        evidence = DocumentEvidence.model_validate_json(
            (fixtures / "member_b_document_evidence.json").read_text(
                encoding="utf-8"
            )
        )
        request = EvidenceFusionRequest(document_evidence=[evidence])
        expected = fuse_evidence(request)
        original_request = request.model_dump()

        for rewrite in (False, True):
            with self.subTest(rewrite=rewrite):
                async def fake_run(message, *, tools, output_model):
                    self.assertEqual(
                        [item.name for item in tools],
                        ["merge_and_deduplicate_evidence"],
                    )
                    self.assertEqual(tools[0].args, {})

                    serialized = await tools[0].ainvoke({})
                    response = output_model.model_validate_json(serialized)

                    if rewrite:
                        # Derived invalid model output: drop official evidence.
                        response.document_chunks = []

                    return response

                runtime = AsyncMock()
                runtime.run.side_effect = fake_run

                with patch(
                    "vnlegalagent.reasoning.fusion.agent.ToolCallingAgent",
                    return_value=runtime,
                ):
                    agent = EvidenceFusionAgent(object())

                    if rewrite:
                        with self.assertRaisesRegex(
                            ValueError,
                            "Evidence fusion agent changed the tool result",
                        ):
                            await agent.run(request)
                    else:
                        result = await agent.run(request)
                        self.assertEqual(result, expected)

                self.assertEqual(request.model_dump(), original_request)