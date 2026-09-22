"""Legal change extraction and output validation use cases (member C)."""

from vnlegalagent.contracts import ChangeExtractionRequest, DocumentChangeResult
from vnlegalagent.ports import LLMProvider


async def extract_legal_changes(
    request: ChangeExtractionRequest,
    llm: LLMProvider,
) -> DocumentChangeResult:
    raise NotImplementedError("Member C: implement structured change extraction")
