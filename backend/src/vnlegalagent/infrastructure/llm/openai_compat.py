"""Mô hình trò chuyện qua API tương thích OpenAI (NVIDIA), dùng httpx, không thêm phụ thuộc.

Chỉ cài phần `RetryingLlmClient` cần từ một mô hình LangChain: `with_structured_output(schema,
include_raw=True).ainvoke(prompt)` trả `{"raw", "parsed", "parsing_error"}`. `parsed` luôn
là None; `RetryingLlmClient` tự vớt JSON từ `raw.content` (đầu ra thường bọc ```json).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import httpx
from pydantic import BaseModel


class OpenAICompatHttpError(Exception):
    """Lỗi HTTP từ nhà cung cấp; `status_code` để `_is_transient` nhận ra 429/5xx."""

    def __init__(self, status_code: int, body: str) -> None:
        super().__init__(f"HTTP {status_code}: {body[:300]}")
        self.status_code = status_code


@dataclass
class _Raw:
    content: str
    usage_metadata: dict[str, Any] = field(default_factory=dict)
    response_metadata: dict[str, Any] = field(default_factory=dict)


class _StructuredRunnable:
    def __init__(self, chat: OpenAICompatChat, schema: type[BaseModel]) -> None:
        self._chat = chat
        self._schema = schema

    async def ainvoke(self, prompt: str) -> dict[str, Any]:
        raw = await self._chat.complete(prompt, self._schema)
        return {"raw": raw, "parsed": None, "parsing_error": None}


class OpenAICompatChat:
    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str,
        max_output_tokens: int | None,  # None = không gửi max_tokens (để máy chủ tự quyết)
        timeout: float = 120.0,
        reasoning_effort: str | None = None,
        max_output_tokens_cap: int = 16_384,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._reasoning_effort = reasoning_effort
        self._model = model
        self._max_output_tokens = max_output_tokens
        self._max_output_tokens_cap = max(max_output_tokens or 0, max_output_tokens_cap)
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._client = client or httpx.AsyncClient(timeout=timeout)

    def with_structured_output(self, schema: Any, *, include_raw: bool) -> _StructuredRunnable:
        assert include_raw, "RetryingLlmClient luôn cần bản thô để đếm token"
        return _StructuredRunnable(self, schema)

    async def complete(self, prompt: str, schema: type[BaseModel]) -> _Raw:
        """Gọi một lần; nếu đầu ra bị cắt (`finish_reason=length`) thì gọi lại ngay với trần token gấp đôi
        (tới `max_output_tokens_cap`) để JSON không bị cụt, thay vì để tầng trên retry với cùng trần."""
        limit = self._max_output_tokens
        if limit is None:
            return await self._complete_once(prompt, schema, None)
        while True:
            raw = await self._complete_once(prompt, schema, limit)
            if (
                raw.response_metadata.get("finish_reason") != "length"
                or limit >= self._max_output_tokens_cap
            ):
                return raw
            limit = min(limit * 2, self._max_output_tokens_cap)

    async def _complete_once(
        self, prompt: str, schema: type[BaseModel], max_tokens: int | None
    ) -> _Raw:
        schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False)
        body = {
            "model": self._model,
            "temperature": 0,
            "messages": [
                {
                    "role": "system",
                    "content": "Chỉ trả về MỘT đối tượng JSON hợp lệ theo JSON Schema sau, "
                    f"viết gọn trên một dòng (không thụt lề), không kèm lời dẫn:\n{schema_json}",
                },
                {"role": "user", "content": prompt},
            ],
            "response_format": {"type": "json_object"},
        }
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        if (
            self._reasoning_effort == "off"
        ):  # model reasoning (nemotron...): tắt thinking để JSON không bị ăn hết token
            body["chat_template_kwargs"] = {"enable_thinking": False}
        elif self._reasoning_effort:
            body["reasoning_effort"] = self._reasoning_effort
        try:
            resp = await self._client.post(self._url, headers=self._headers, json=body)
        except httpx.TransportError as exc:  # mạng/timeout -> coi là lỗi tạm
            raise ConnectionError(f"{type(exc).__name__}: {exc}".rstrip(": ")) from exc
        if resp.status_code != 200:
            raise OpenAICompatHttpError(resp.status_code, resp.text)
        data = resp.json()
        if "error" in data and not data.get("choices"):  # một số nhà cung cấp báo lỗi kèm HTTP 200
            code = data["error"].get("code")
            raise OpenAICompatHttpError(code if isinstance(code, int) else 502, str(data["error"]))
        choice = data["choices"][0]
        message = choice.get("message") or {}
        usage = data.get("usage") or {}
        reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        return _Raw(
            content=message.get("content") or "",
            usage_metadata={
                "input_tokens": usage.get("prompt_tokens"),
                "output_tokens": usage.get("completion_tokens"),
                "output_token_details": {"reasoning": reasoning} if reasoning else {},
            },
            response_metadata={"finish_reason": choice.get("finish_reason")},
        )
