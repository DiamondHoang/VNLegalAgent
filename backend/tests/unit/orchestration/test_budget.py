"""Ngân sách số lần gọi tool mỗi câu hỏi (FR-011)."""

import pytest

from vnlegalagent.contracts.budget import BudgetExceeded
from vnlegalagent.orchestration.budget import ToolBudget


def test_budget_allows_up_to_limit_then_raises() -> None:
    budget = ToolBudget(max_calls=2)
    budget.use()
    budget.use()
    with pytest.raises(BudgetExceeded) as err:
        budget.use()
    assert err.value.resource == "tool_calls"
    assert budget.used == 2
