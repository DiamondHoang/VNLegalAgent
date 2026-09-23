"""Legal change extraction and output validation use cases (member C).

The output preserves the complete relationship tree. Legal-effect nodes may gain
``changes``; all other nodes pass through unchanged with an empty list.
"""

from vnlegalagent.contracts import ChangeExtractionRequest, DocumentChangeResult
from vnlegalagent.ports import LLMProvider


async def extract_legal_changes(
    request: ChangeExtractionRequest,
    llm: LLMProvider,
) -> DocumentChangeResult:
    raise NotImplementedError("Member C: implement structured change extraction")
