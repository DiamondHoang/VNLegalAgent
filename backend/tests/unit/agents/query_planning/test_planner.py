"""Query Planning: cố định ngày áp dụng và chọn đúng một điểm vào truy xuất (FR-001, FR-003) - T021."""

from datetime import date

import pytest

from fakes import FixedClock, ScriptedLlm
from vnlegalagent.contracts.agents import RetrievalPlan
from vnlegalagent.agents.query_planning.planner import plan_query

TODAY = date(2026, 11, 18)
CLOCK = FixedClock(TODAY)


def _llm(agent: str = "HYBRID_RETRIEVAL", query: str = "bị sửa lại") -> ScriptedLlm:
    return ScriptedLlm(RetrievalPlan(query=query, selected_agent=agent))  # type: ignore[arg-type]


async def test_no_date_defaults_to_today_and_selects_exactly_one_entry_point() -> None:
    llm = _llm("LEGAL_DOCUMENT_RETRIEVAL")
    out = await plan_query(
        "Nghị định 145/2020/NĐ-CP quy định gì về nghỉ phép?", llm=llm, clock=CLOCK
    )
    assert out.as_of_date == TODAY and out.date_source == "default_today"
    assert out.plan.selected_agent == "LEGAL_DOCUMENT_RETRIEVAL"
    assert len(llm.prompts) == 1


async def test_plan_keeps_original_query_even_if_llm_rewrites_it() -> None:
    query = "Thời gian thử việc tối đa là bao lâu?"
    out = await plan_query(query, llm=_llm(query="viết lại khác hẳn"), clock=CLOCK)
    assert out.plan.query == query


async def test_explicit_date_wins_and_is_marked_user() -> None:
    out = await plan_query("hỏi", llm=_llm(), clock=CLOCK, as_of_date=date(2023, 5, 1))
    assert out.as_of_date == date(2023, 5, 1) and out.date_source == "user"


@pytest.mark.parametrize(
    "text",
    [
        "Vào ngày 05/03/2024 mức phạt là bao nhiêu?",
        "Ngày 5 tháng 3 năm 2024 mức phạt là bao nhiêu?",
    ],
)
async def test_single_full_date_in_text_is_used(text: str) -> None:
    out = await plan_query(text, llm=_llm(), clock=CLOCK)
    assert out.as_of_date == date(2024, 3, 5) and out.date_source == "user"


@pytest.mark.parametrize(
    "text",
    [
        "Hồi tháng 3 năm 2024 mức phạt là bao nhiêu?",
        "Từ tháng 7 người lao động được nghỉ mấy ngày?",
        "Ngày 31/02/2024 có hiệu lực không?",
    ],
)
async def test_incomplete_or_impossible_date_is_ignored_and_defaults_to_today(text: str) -> None:
    llm = _llm()
    out = await plan_query(text, llm=llm, clock=CLOCK)
    assert out.as_of_date == TODAY and out.date_source == "default_today"
    assert len(llm.prompts) == 1  # vẫn lập kế hoạch, không dừng để hỏi lại


async def test_several_dates_use_the_latest_one() -> None:
    out = await plan_query(
        "Xảy ra ngày 01/02/2023, nay là 10/10/2025, áp dụng quy định nào?", llm=_llm(), clock=CLOCK
    )
    assert out.as_of_date == date(2025, 10, 10) and out.date_source == "user"


async def test_explicit_date_overrides_dates_in_the_question() -> None:
    """Có ngày áp dụng rõ ràng từ người dùng thì ngày trong câu chỉ là nội dung câu hỏi."""
    out = await plan_query(
        "Ngày 01/02/2023 và 10/10/2025", llm=_llm(), clock=CLOCK, as_of_date=TODAY
    )
    assert out.as_of_date == TODAY and out.date_source == "user"
