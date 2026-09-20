"""Build the initial retrieval plan from explicit request hints."""

from src.contracts import JsonObject, retrieval_plan
from src.llm import OllamaClient
from .prompts import SYSTEM_PROMPT


class QueryPlanningAgent:
    def __init__(self, llm: OllamaClient | None = None) -> None:
        self.llm = llm or OllamaClient()

    def run(self, payload: JsonObject) -> JsonObject:
        query = payload.get("query")
        if payload.get("use_llm", False):
            result = self.llm.chat_json(SYSTEM_PROMPT, payload)
            allowed = {"legal_document_retrieval", "semantic_retrieval"}
            steps = [
                {"agent": step["agent"], "output": {}}
                for step in result.get("steps", [])
                if step.get("agent") in allowed
            ]
            return retrieval_plan(query=query, steps=steps)
        requested = payload.get("agents") or ["legal_document_retrieval", "semantic_retrieval"]
        allowed = {"legal_document_retrieval", "semantic_retrieval"}
        steps = [{"agent": name, "output": {}} for name in requested if name in allowed]
        return retrieval_plan(query=query, steps=steps)
