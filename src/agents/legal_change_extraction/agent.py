from src.contracts import JsonObject, document_change_result
from src.llm import OllamaClient
from .prompts import SYSTEM_PROMPT


class LegalChangeExtractionAgent:
    def __init__(self, llm: OllamaClient | None = None) -> None:
        self.llm = llm or OllamaClient()

    def run(self, payload: JsonObject) -> JsonObject:
        if not payload.get("use_llm", False):
            return document_change_result()
        result = self.llm.chat_json(SYSTEM_PROMPT, payload)
        return {"document_change_trees": result.get("document_change_trees", [])}
