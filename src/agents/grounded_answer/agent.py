from src.contracts import JsonObject, grounded_legal_answer
from src.llm import OllamaClient
from .prompts import SYSTEM_PROMPT


class GroundedAnswerAgent:
    def __init__(self, llm: OllamaClient | None = None) -> None:
        self.llm = llm or OllamaClient()

    def run(self, payload: JsonObject) -> JsonObject:
        if not payload.get("use_llm", False):
            return grounded_legal_answer(payload.get("as_of_date"))
        result = self.llm.chat_json(SYSTEM_PROMPT, payload)
        fallback = grounded_legal_answer(payload.get("as_of_date"))
        return {key: result.get(key, value) for key, value in fallback.items()}
