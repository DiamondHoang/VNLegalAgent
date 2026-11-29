import asyncio

import httpx
from pydantic import BaseModel

from vnlegalagent.infrastructure.llm.openai_compat import OpenAICompatChat, OpenAICompatHttpError


class Out(BaseModel):
    x: int


def _chat(handler: httpx.MockTransport) -> OpenAICompatChat:
    return OpenAICompatChat(
        api_key="k",
        model="nvidia/nemotron-3.5-lightning-30b-a3b",
        base_url="https://example.test/v1",
        max_output_tokens=64,
        client=httpx.AsyncClient(transport=handler),
    )


def test_returns_raw_with_usage() -> None:
    def ok(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer k"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": '```json\n{"x": 1}\n```'}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 4},
            },
        )

    runnable = _chat(httpx.MockTransport(ok)).with_structured_output(Out, include_raw=True)
    result = asyncio.run(runnable.ainvoke("hi"))
    assert result["parsed"] is None
    assert result["raw"].usage_metadata["input_tokens"] == 10
    assert "```json" in result["raw"].content


def test_http_429_exposes_status_code() -> None:
    chat = _chat(httpx.MockTransport(lambda r: httpx.Response(429, text="slow down")))
    try:
        asyncio.run(chat.with_structured_output(Out, include_raw=True).ainvoke("hi"))
    except OpenAICompatHttpError as exc:
        assert exc.status_code == 429
    else:
        raise AssertionError("phải ném OpenAICompatHttpError")


def test_truncated_output_is_retried_with_larger_cap() -> None:
    seen: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        limit = json.loads(request.content)["max_tokens"]
        seen.append(limit)
        done = limit >= 256
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": '{"x": 1}' if done else '{"x": '},
                        "finish_reason": "stop" if done else "length",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": limit},
            },
        )

    runnable = _chat(httpx.MockTransport(handler)).with_structured_output(Out, include_raw=True)
    result = asyncio.run(runnable.ainvoke("hi"))
    assert seen == [64, 128, 256]
    assert result["raw"].content == '{"x": 1}'
