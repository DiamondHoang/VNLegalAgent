"""Runtime LangChain/LangGraph dùng chung cho các agent gọi công cụ.

Khác bản của nhánh gốc ở MỘT điểm, có chủ ý. Nhánh gốc truyền ``response_format`` cho ``create_agent``,
mà ``create_agent`` ép công cụ đầu ra bằng ``tool_choice="any"``. ChatOllama bỏ qua ``tool_choice`` nên
model vẫn gọi tool tra cứu trước; còn model khác thì tuân theo, nên model gọi luôn công cụ đầu ra với danh
sách id rỗng và không tra cứu gì (đo được: ``tìm 76/2025/TT-BNNMT`` -> 0 lần gọi tool). Ở đây vòng gọi
tool chạy tự do không có ép buộc, rồi một lượt ``with_structured_output`` riêng đọc lại cuộc hội thoại để
lấy phần chọn id. Hai pha cho cùng một kết quả mà không phụ thuộc cách từng nhà cung cấp hiểu ``tool_choice``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any, TypeVar

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from pydantic import BaseModel

OutputT = TypeVar("OutputT", bound=BaseModel)

_FINAL_INSTRUCTION = (
    "Bây giờ hãy chốt kết quả. Chỉ nêu những id đã xuất hiện trong kết quả tool ở trên, "
    "xếp theo mức liên quan giảm dần, kèm một câu ngắn trong `reasoning`."
)


def _final_text(message: Any) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, list):  # một số model trả list khối (thinking + text)
        content = "".join(
            b.get("text", "")
            if isinstance(b, dict) and b.get("type") == "text"
            else (b if isinstance(b, str) else "")
            for b in content
        )
    return content if isinstance(content, str) else ""


def parse_final_json[OutputT: BaseModel](
    message: Any, output_model: type[OutputT]
) -> OutputT | None:
    """JSON ở lượt trả lời cuối của vòng gọi tool (nếu model tuân theo chỉ dẫn); None nếu không parse được."""
    text = _final_text(message).strip()
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return output_model.model_validate(json.loads(m.group(0)))
    except Exception:
        return None


class ToolCallingAgent:
    """Chạy một agent bị ràng buộc, chỉ thấy đúng các tool được đưa vào."""

    def __init__(
        self, model: BaseChatModel, *, system_prompt: str, merge_final: bool = False
    ) -> None:
        self._model = model
        self._merge_final = merge_final  # True: nếu lượt cuối của vòng lặp đã là JSON hợp lệ thì dùng luôn (bớt 1 lần gọi LLM)
        self._system_prompt = system_prompt

    async def run(
        self,
        user_message: str,
        *,
        tools: Sequence[BaseTool],
        output_model: type[OutputT],
        max_model_calls: int | None = None,
    ) -> OutputT | None:
        middleware = (
            [ModelCallLimitMiddleware(run_limit=max_model_calls)]
            if max_model_calls is not None
            else []
        )
        graph = create_agent(
            model=self._model,
            tools=list(tools),
            system_prompt=self._system_prompt,
            middleware=middleware,
        )
        state = await graph.ainvoke({"messages": [{"role": "user", "content": user_message}]})
        if self._merge_final:  # lượt cuối của vòng lặp đã là JSON: khỏi gọi LLM thêm lần nữa
            direct = parse_final_json(state["messages"][-1], output_model)
            if direct is not None:
                return direct
        messages = [*state["messages"], {"role": "user", "content": _FINAL_INSTRUCTION}]
        structured = self._model.with_structured_output(output_model)
        result = await structured.ainvoke(
            [{"role": "system", "content": self._system_prompt}, *messages]
        )
        return result if isinstance(result, output_model) else None
