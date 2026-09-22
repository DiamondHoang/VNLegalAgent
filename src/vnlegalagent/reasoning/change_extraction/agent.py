"""Legal Change Extraction Agent entry point (member C)."""

from vnlegalagent.contracts import ChangeExtractionRequest, DocumentChangeResult
from vnlegalagent.ports import LLMProvider


class LegalChangeExtractionAgent:
    def __init__(self, llm: LLMProvider) -> None:
        self._llm = llm

    async def run(self, request: ChangeExtractionRequest) -> DocumentChangeResult:
        raise NotImplementedError("Member C: extract grounded changes from source chunks")
