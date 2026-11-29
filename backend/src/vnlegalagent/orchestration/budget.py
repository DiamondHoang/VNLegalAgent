"""Ngân sách mỗi câu hỏi do điều phối đếm (số lần gọi tool); hạn mức LLM ở infrastructure."""

from vnlegalagent.contracts.budget import BudgetExceeded


class ToolBudget:
    def __init__(self, max_calls: int) -> None:
        self._max = max_calls
        self.used = 0

    def use(self) -> None:
        if self.used >= self._max:
            raise BudgetExceeded("tool_calls", f"đã dùng {self.used}/{self._max} lần gọi tool")
        self.used += 1
