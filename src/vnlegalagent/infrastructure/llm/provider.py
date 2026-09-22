"""Structured LLMProvider implementation (member C)."""

from pydantic import BaseModel

from vnlegalagent.config import LLMSettings
from vnlegalagent.ports import LLMMessage


class StructuredLLMProvider:
    def __init__(self, client: object, settings: LLMSettings) -> None:
        self._client = client
        self._settings = settings

    async def generate_structured(
        self,
        messages: list[LLMMessage],
        *,
        output_model: type[BaseModel],
    ) -> BaseModel:
        raise NotImplementedError("Member C: call the LLM with structured output")
