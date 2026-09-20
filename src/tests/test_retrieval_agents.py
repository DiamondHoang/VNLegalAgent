"""Chạy Query Planning và các Retrieval Agent từ query của người dùng."""

from __future__ import annotations

import argparse
import json
import unittest
from copy import deepcopy
from pathlib import Path
from typing import Any

from src.agents.legal_document_retrieval import LegalDocumentRetrievalAgent
from src.agents.legal_relationship import LegalRelationshipAgent
from src.agents.query_planning import QueryPlanningAgent
from src.agents.semantic_retrieval import SemanticRetrievalAgent


def execute_retrieval_agents(query: str, *, use_llm: bool = False) -> list[tuple[str, dict[str, Any]]]:
    """Thực thi các agent theo plan và trả output riêng của từng lần gọi."""
    planner = QueryPlanningAgent()
    document_agent = LegalDocumentRetrievalAgent()
    semantic_agent = SemanticRetrievalAgent()
    relationship_agent = LegalRelationshipAgent()
    request = {"query": query, "use_llm": use_llm}

    plan = planner.run(request)
    outputs: list[tuple[str, dict[str, Any]]] = [("query_planning", deepcopy(plan))]
    document_outputs: list[dict[str, Any]] = []
    semantic_outputs: list[dict[str, Any]] = []

    for step in plan["steps"]:
        if step["agent"] == "legal_document_retrieval":
            result = document_agent.run(request)
            document_outputs.append(result)
            outputs.append(("legal_document_retrieval", result))
        elif step["agent"] == "semantic_retrieval":
            result = semantic_agent.run(request)
            semantic_outputs.append(result)
            outputs.append(("semantic_retrieval", result))

    for semantic_output in semantic_outputs:
        chunk_ids = [match["chunk_id"] for match in semantic_output["matches"]]
        if chunk_ids:
            result = document_agent.run({"chunk_ids": chunk_ids})
            document_outputs.append(result)
            outputs.append(("legal_document_retrieval", result))

    relationship_doc_ids = list(
        dict.fromkeys(
            document["id"]
            for result in document_outputs
            for document in result["documents"]
            if document.get("has_relationship") is True
        )
    )
    if relationship_doc_ids:
        relationships = relationship_agent.run(
            {"document_ids": relationship_doc_ids, "max_depth": 10}
        )
        outputs.append(("legal_relationship", relationships))
        related_doc_ids = _collect_related_document_ids(relationships)
        if related_doc_ids:
            result = document_agent.run({"document_ids": related_doc_ids})
            outputs.append(("legal_document_retrieval", result))

    return outputs


def _collect_related_document_ids(relationships: dict[str, Any]) -> list[str]:
    found: list[str] = []

    def visit(node: dict[str, Any]) -> None:
        document_id = node.get("document_id")
        if document_id is not None:
            found.append(str(document_id))
        for child in node.get("affected_by", []):
            visit(child)

    for root in relationships.get("documents", []):
        for child in root.get("affected_by", []):
            visit(child)
    return list(dict.fromkeys(found))


def export_retrieval_outputs(
    query: str, output_dir: Path, *, use_llm: bool = False
) -> list[Path]:
    """Ghi output của mỗi lần gọi agent vào một file JSON riêng."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for index, (agent_name, result) in enumerate(
        execute_retrieval_agents(query, use_llm=use_llm), start=1
    ):
        path = output_dir / f"{index:02d}_{agent_name}.json"
        path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        written.append(path)
    return written


class RetrievalAgentFlowTests(unittest.TestCase):
    def test_outputs_follow_plan_and_are_json_serializable(self) -> None:
        outputs = execute_retrieval_agents("Văn bản này còn hiệu lực không?")

        self.assertEqual(outputs[0][0], "query_planning")
        self.assertEqual(
            [name for name, _ in outputs],
            ["query_planning", "legal_document_retrieval", "semantic_retrieval"],
        )
        for _, output in outputs:
            json.dumps(output, ensure_ascii=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Xuất riêng JSON của Plan Agent và từng Retrieval Agent được gọi."
    )
    parser.add_argument("--query", required=True, help="Câu hỏi pháp lý đầu vào")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("src/tests/outputs/retrieval"),
        help="Thư mục chứa các JSON output",
    )
    parser.add_argument(
        "--use-llm",
        action="store_true",
        help="Dùng Ollama cho Query Planning Agent",
    )
    arguments = parser.parse_args()
    for output_path in export_retrieval_outputs(
        arguments.query,
        arguments.output_dir,
        use_llm=arguments.use_llm,
    ):
        print(output_path)
