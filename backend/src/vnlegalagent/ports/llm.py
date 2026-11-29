"""LLM sinh đầu ra có cấu trúc. Hạn mức và đếm token do bên cài đặt đảm nhiệm."""

from typing import Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel

from vnlegalagent.contracts.budget import BudgetSnapshot

T = TypeVar("T", bound=BaseModel)


class LlmOutputError(ValueError):
    """Đầu ra LLM không dùng được (sai schema, JSON cụt); hỏi lại có thể ra kết quả khác."""


@runtime_checkable
class LlmClient(Protocol):
    async def generate_structured(self, prompt: str, schema: type[T]) -> T:
        """Sinh một đối tượng `schema`; ném `BudgetExceeded` khi vượt ngân sách."""
        ...

    def usage(self) -> BudgetSnapshot: ...
