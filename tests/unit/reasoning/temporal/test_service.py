#test_service.py

from datetime import date
from pathlib import Path
import unittest
from unittest.mock import patch

from vnlegalagent.contracts import (
    DocumentChangeResult,
    DocumentEvidence,
    RetrievalContext,
    TemporalValidityRequest,
)
from vnlegalagent.reasoning.temporal.rules import evaluate_validity_rules
from vnlegalagent.reasoning.temporal.service import evaluate_temporal_validity


class TemporalServiceTests(unittest.TestCase):
    def test_returns_rule_engine_result_unchanged(self):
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
        original_request = request.model_dump()

        # Use the already-tested engine to obtain a real baseline decision.
        expected = evaluate_validity_rules(request)

        with patch(
            "vnlegalagent.reasoning.temporal.rules.evaluate_validity_rules",
            return_value=expected,
        ) as engine:
            result = evaluate_temporal_validity(request)

        engine.assert_called_once_with(request)
        self.assertIs(result, expected)
        self.assertEqual(request.model_dump(), original_request)