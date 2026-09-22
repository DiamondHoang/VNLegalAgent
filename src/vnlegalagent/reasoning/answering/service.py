"""Claim verification, citation, and answer synthesis use cases (member C)."""

from vnlegalagent.contracts import GroundedAnswerRequest, GroundedLegalAnswer
from vnlegalagent.ports import LLMProvider


async def build_grounded_answer(
    request: GroundedAnswerRequest,
    llm: LLMProvider,
) -> GroundedLegalAnswer:
    raise NotImplementedError("Member C: implement claim verification and citations")
