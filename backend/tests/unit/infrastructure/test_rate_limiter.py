"""Bộ giới hạn tốc độ + đếm token của LLM, dùng đồng hồ giả (T016)."""

import pytest

from vnlegalagent.contracts.budget import BudgetExceeded
from vnlegalagent.infrastructure.llm.rate_limiter import RateLimiter


class FakeTime:
    def __init__(self) -> None:
        self.now = 0.0
        self.slept: list[float] = []

    def clock(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def _limiter(ft: FakeTime, rpm: int = 3, tpm: int = 1000) -> RateLimiter:
    return RateLimiter(
        requests_per_minute=rpm, tokens_per_minute=tpm, clock=ft.clock, sleep=ft.sleep
    )


async def test_under_limit_does_not_wait() -> None:
    ft = FakeTime()
    lim = _limiter(ft)
    for _ in range(3):
        await lim.acquire(10)
    assert ft.slept == []
    assert lim.usage().requests_made == 3
    assert lim.usage().input_tokens == 30


async def test_smoothed_requests_are_spaced_even_with_concurrent_callers() -> None:
    import asyncio

    ft = FakeTime()
    lim = RateLimiter(
        requests_per_minute=20,
        tokens_per_minute=None,
        smooth_requests=True,
        clock=ft.clock,
        sleep=ft.sleep,
    )
    starts: list[float] = []

    async def acquire() -> None:
        await lim.acquire(1)
        starts.append(ft.now)

    await asyncio.gather(*(acquire() for _ in range(22)))
    assert starts == pytest.approx([i * 3 for i in range(22)])
    ft.now += 100
    await lim.acquire(1)
    assert ft.now == 163  # no accumulated burst credit after an idle period


async def test_request_limit_waits_until_oldest_leaves_window() -> None:
    ft = FakeTime()
    lim = _limiter(ft)
    for _ in range(3):
        await lim.acquire(1)
        ft.now += 10  # t = 10, 20, 30
    await lim.acquire(1)  # request thứ 4 phải chờ tới khi request ở t=0 ra khỏi cửa sổ 60s
    assert ft.now >= 60
    assert sum(ft.slept) == pytest.approx(30, abs=1e-6)


async def test_token_limit_waits() -> None:
    ft = FakeTime()
    lim = _limiter(ft, rpm=100, tpm=1000)
    await lim.acquire(800)
    ft.now += 5
    await lim.acquire(300)  # 1100 > 1000 -> chờ tới khi 800 token đầu ra khỏi cửa sổ
    assert ft.now >= 60


async def test_single_request_larger_than_token_budget_is_rejected() -> None:
    lim = _limiter(FakeTime(), tpm=1000)
    with pytest.raises(BudgetExceeded) as err:
        await lim.acquire(1001)
    assert err.value.resource == "input_tokens_per_minute"


async def test_record_output_updates_usage_and_unknown_stays_none() -> None:
    lim = _limiter(FakeTime())
    assert lim.usage().input_tokens is None or lim.usage().input_tokens == 0
    await lim.acquire(10)
    lim.record(input_tokens=12, output_tokens=None, thinking_tokens=None)
    snap = lim.usage()
    assert snap.input_tokens == 12  # số liệu thật thay ước lượng
    assert snap.output_tokens is None
