"""Port for structured LLM generation."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel


class LLMRole(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


@dataclass(frozen=True, slots=True)
class LLMMessage:
    role: LLMRole
    content: str


StructuredOutputT = TypeVar("StructuredOutputT", bound=BaseModel)


@runtime_checkable
class LLMProvider(Protocol):
    """Generate an output that validates against a requested Pydantic model."""

    async def generate_structured(
        self,
        messages: list[LLMMessage],
        *,
        output_model: type[StructuredOutputT],
    ) -> StructuredOutputT: ...
