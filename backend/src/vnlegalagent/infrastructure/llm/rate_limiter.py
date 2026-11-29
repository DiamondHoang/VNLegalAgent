"""Giới hạn tốc độ (request/phút, token vào/phút) và đếm token cho một nhà cung cấp LLM.

Cửa sổ trượt 60 giây. Hạn mức lấy từ `config.Limits`, không hằng số riêng ở đây.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from vnlegalagent.contracts.budget import BudgetExceeded, BudgetSnapshot

WINDOW_SECONDS = 60.0


@dataclass
class _Entry:
    ticket: int
    ts: float
    tokens: int


class RateLimiter:
    def __init__(
        self,
        *,
        requests_per_minute: int,
        tokens_per_minute: int | None,  # None = không giới hạn token/phút (nhánh NVIDIA)
        smooth_requests: bool = False,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._rpm = requests_per_minute
        self._tpm = tokens_per_minute
        self._interval = WINDOW_SECONDS / requests_per_minute if smooth_requests else 0.0
        self._last_request: float | None = None
        self._clock = clock
        self._sleep = sleep
        self._window: list[_Entry] = []
        self._lock = asyncio.Lock()
        self._next_ticket = 0
        self._requests = 0
        self._input_total = 0
        self._output_total: int | None = None
        self._thinking_total: int | None = None

    def _purge(self, now: float) -> None:
        self._window = [e for e in self._window if e.ts > now - WINDOW_SECONDS]

    async def acquire(self, estimated_tokens: int) -> int:
        """Chờ tới khi còn hạn mức rồi giữ chỗ; trả về vé để `record` số liệu thật."""
        if self._tpm is not None and estimated_tokens > self._tpm:
            raise BudgetExceeded(
                "input_tokens_per_minute",
                f"một request cần ~{estimated_tokens} token, vượt hạn mức {self._tpm}/phút",
            )
        async with self._lock:
            while True:
                now = self._clock()
                self._purge(now)
                if self._last_request is not None:
                    spacing_wait = self._last_request + self._interval - now
                    if spacing_wait > 0:
                        await self._sleep(spacing_wait)
                        continue
                used = sum(e.tokens for e in self._window)
                if len(self._window) < self._rpm and (
                    self._tpm is None or used + estimated_tokens <= self._tpm
                ):
                    break
                wait = self._window[0].ts + WINDOW_SECONDS - now
                await self._sleep(max(wait, 0.0))
            self._next_ticket += 1
            self._last_request = now
            self._window.append(_Entry(self._next_ticket, now, estimated_tokens))
            self._requests += 1
            self._input_total += estimated_tokens
            return self._next_ticket

    def record(
        self,
        *,
        input_tokens: int | None,
        output_tokens: int | None,
        thinking_tokens: int | None,
        ticket: int | None = None,
    ) -> None:
        """Ghi số liệu thật của nhà cung cấp; None nghĩa là không biết (giữ ước lượng/None)."""
        ticket = ticket if ticket is not None else self._next_ticket
        if input_tokens is not None:
            for entry in self._window:
                if entry.ticket == ticket:
                    self._input_total += input_tokens - entry.tokens
                    entry.tokens = input_tokens
                    break
        if output_tokens is not None:
            self._output_total = (self._output_total or 0) + output_tokens
        if thinking_tokens is not None:
            self._thinking_total = (self._thinking_total or 0) + thinking_tokens

    def usage(self) -> BudgetSnapshot:
        return BudgetSnapshot(
            requests_made=self._requests,
            input_tokens=self._input_total if self._requests else None,
            output_tokens=self._output_total,
            thinking_tokens=self._thinking_total,
        )
