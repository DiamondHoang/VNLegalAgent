"""Query Planning: cố định ngày áp dụng, chọn đúng một điểm vào truy xuất.

Cố định ngày (FR-001) là mã xác định; LLM chỉ chọn điểm vào (FR-003, FR-006).
"""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import Protocol
from zoneinfo import ZoneInfo

from pydantic import BaseModel

from vnlegalagent.contracts.agents import RetrievalPlan
from vnlegalagent.contracts.runs import DateSource
from vnlegalagent.ports.llm import LlmClient

VN_TZ = ZoneInfo("Asia/Ho_Chi_Minh")

_NUMERIC_DATE = re.compile(r"(?<!\d)(\d{1,2})/(\d{1,2})/(\d{4})(?!\d)")
_TEXT_DATE = re.compile(r"ngày\s+(\d{1,2})\s+tháng\s+(\d{1,2})\s+năm\s+(\d{4})", re.IGNORECASE)

_PROMPT = """Bạn là bộ lập kế hoạch truy vấn cho hệ thống hỏi đáp pháp luật Việt Nam.
Chọn ĐÚNG MỘT điểm vào truy xuất cho câu hỏi dưới đây:
- LEGAL_DOCUMENT_RETRIEVAL: câu hỏi nêu rõ một văn bản xác định (số hiệu, tên, cơ quan).
- HYBRID_RETRIEVAL: câu hỏi tìm theo nội dung, tình huống, chưa nêu rõ văn bản nào.
Trả về JSON gồm `query` (chép nguyên văn câu hỏi, không sửa) và `selected_agent`.

Câu hỏi: {query}
"""

# Biến thể zero_shot_rules: nêu rõ quy tắc chọn nhánh thay vì chỉ liệt kê.
_PROMPT_V2 = """Nhiệm vụ: định tuyến câu hỏi pháp luật Việt Nam tới đúng MỘT nhánh truy xuất.
Quy tắc:
1. Chọn LEGAL_DOCUMENT_RETRIEVAL khi câu hỏi có số hiệu văn bản (ví dụ 145/2020/NĐ-CP) hoặc gọi
   đích danh tên văn bản (Bộ luật Lao động, Nghị định...) hoặc cơ quan ban hành kèm loại văn bản.
2. Chọn HYBRID_RETRIEVAL khi câu hỏi mô tả tình huống hoặc nội dung và không chỉ rõ văn bản nào.
3. Nếu phân vân, chọn HYBRID_RETRIEVAL.
Trả về JSON gồm `query` (chép nguyên văn câu hỏi, không sửa) và `selected_agent`.

Câu hỏi: {query}
"""
# Biến thể few_shot: few-shot với ví dụ tự soạn (không lấy từ dataset đánh giá).
_PROMPT_V3 = """Nhiệm vụ: định tuyến câu hỏi pháp luật Việt Nam tới đúng MỘT nhánh truy xuất:
LEGAL_DOCUMENT_RETRIEVAL (câu hỏi nêu rõ văn bản: số hiệu, tên văn bản, cơ quan ban hành kèm loại văn bản)
hoặc HYBRID_RETRIEVAL (câu hỏi theo nội dung hay tình huống, chưa chỉ rõ văn bản).

Ví dụ:
- "Nghị định 12/2022/NĐ-CP có hiệu lực từ ngày nào?" -> LEGAL_DOCUMENT_RETRIEVAL
- "Quyết định 08/2024/QĐ-UBND của Hà Nội quy định gì về mức thu phí?" -> LEGAL_DOCUMENT_RETRIEVAL
- "Bộ luật Lao động quy định thời gian thử việc tối đa là bao lâu?" -> LEGAL_DOCUMENT_RETRIEVAL
- "Tôi bị chậm trả lương 20 ngày thì công ty bị xử phạt thế nào?" -> HYBRID_RETRIEVAL
- "Hộ kinh doanh bán lẻ có phải nộp thuế môn bài không?" -> HYBRID_RETRIEVAL
- "Đất đang tranh chấp có được chuyển nhượng không?" -> HYBRID_RETRIEVAL
- "Thông tư 05/2023/TT-BTC đã bị văn bản nào sửa đổi, bãi bỏ tính đến ngày 01/03/2025?" -> LEGAL_DOCUMENT_RETRIEVAL
- "Nghị định 30/2021/NĐ-CP thay thế văn bản nào và có hiệu lực từ khi nào?" -> LEGAL_DOCUMENT_RETRIEVAL
- "Tỉnh tôi vừa ban hành quy định mới về phí rác thải, quy định cũ năm 2021 còn áp dụng cho hồ sơ nộp trước đó không?" -> HYBRID_RETRIEVAL
- "Hồ sơ xin cấp phép của công ty tôi nộp cuối năm ngoái, nay có quy định mới thì xử lý theo quy định nào?" -> HYBRID_RETRIEVAL

Trả về JSON gồm `query` (chép nguyên văn câu hỏi, không sửa) và `selected_agent`.

Câu hỏi: {query}
"""
PLANNER_PROMPTS = {
    "zero_shot_description": _PROMPT,
    "zero_shot_rules": _PROMPT_V2,
    "few_shot": _PROMPT_V3,
}


class Clock(Protocol):
    def today(self) -> date: ...


class SystemClock:
    """Ngày hiện tại theo múi giờ Việt Nam (không phụ thuộc múi giờ máy)."""

    def today(self) -> date:
        return datetime.now(VN_TZ).date()


class PlanResult(BaseModel):
    as_of_date: date
    date_source: DateSource
    plan: RetrievalPlan


def _scan_dates(query: str) -> set[date]:
    """Các ngày đầy đủ và hợp lệ nêu trong câu hỏi (ngày sai hoặc thiếu thành phần bị bỏ qua)."""
    valid: set[date] = set()
    rest = query
    for pattern in (_TEXT_DATE, _NUMERIC_DATE):
        for m in pattern.finditer(rest):
            day, month, year = (int(g) for g in m.groups())
            try:
                valid.add(date(year, month, day))
            except ValueError:
                pass
        rest = pattern.sub(" ", rest)
    return valid


class DateResolution(BaseModel):
    """Ngày áp dụng được cố định một lần (FR-001)."""

    as_of_date: date
    date_source: DateSource


def resolve_as_of(query: str, clock: Clock, as_of_date: date | None = None) -> DateResolution:
    """Ưu tiên ngày người dùng chọn; không có thì lấy ngày mới nhất nêu trong câu hỏi; không có
    nữa thì lấy ngày hiện tại."""
    if as_of_date is not None:  # ngày người dùng chọn: ngày trong câu hỏi chỉ là nội dung
        return DateResolution(as_of_date=as_of_date, date_source="user")
    valid = _scan_dates(query)
    if valid:
        return DateResolution(as_of_date=max(valid), date_source="user")
    return DateResolution(as_of_date=clock.today(), date_source="default_today")


async def plan_query(
    query: str,
    *,
    llm: LlmClient,
    clock: Clock,
    as_of_date: date | None = None,
    prompt_variant: str = "zero_shot_description",
) -> PlanResult:
    resolution = resolve_as_of(query, clock, as_of_date)
    chosen = await llm.generate_structured(
        PLANNER_PROMPTS[prompt_variant].format(query=query), RetrievalPlan
    )
    plan = RetrievalPlan(query=query, selected_agent=chosen.selected_agent)  # giữ nguyên câu hỏi
    return PlanResult(
        as_of_date=resolution.as_of_date, date_source=resolution.date_source, plan=plan
    )
