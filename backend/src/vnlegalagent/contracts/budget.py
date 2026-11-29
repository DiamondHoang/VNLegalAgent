"""Số liệu ngân sách LLM dùng chung giữa hạ tầng và điều phối (không import lẫn nhau)."""

from pydantic import BaseModel, Field


class BudgetSnapshot(BaseModel):
    """Số liệu đã dùng của một nhà cung cấp LLM tại một thời điểm. None nghĩa là không biết."""

    requests_made: int = Field(ge=0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    thinking_tokens: int | None = Field(default=None, ge=0)


class BudgetExceeded(Exception):
    """Vượt ngân sách (số request, token hoặc hạn mức); lượt chạy dừng và ghi diagnostic."""

    def __init__(self, resource: str, detail: str) -> None:
        super().__init__(f"{resource}: {detail}")
        self.resource = resource
        self.detail = detail
