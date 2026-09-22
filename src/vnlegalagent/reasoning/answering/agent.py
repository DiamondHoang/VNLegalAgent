"""Grounded Answer Agent entry point (member C)."""

from vnlegalagent.contracts import GroundedAnswerRequest, GroundedLegalAnswer
from vnlegalagent.ports import LLMProvider


class GroundedAnswerAgent:
    def __init__(self, llm: LLMProvider) -> None:
        self._llm = llm

    async def run(self, request: GroundedAnswerRequest) -> GroundedLegalAnswer:
        raise NotImplementedError("Member C: verify claims and synthesize the answer")
