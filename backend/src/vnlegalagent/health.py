"""Kiểm tra sức khỏe từng thành phần hạ tầng (không import hạ tầng cụ thể)."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Literal, Protocol

from pydantic import BaseModel

Status = Literal["ok", "degraded"]


class HealthProbe(Protocol):
    async def ping(self) -> None: ...


class ComponentHealth(BaseModel):
    status: Status
    detail: str | None = None


class HealthReport(BaseModel):
    status: Status
    components: dict[str, ComponentHealth]


async def _check_one(probe: HealthProbe, timeout_seconds: float) -> ComponentHealth:
    try:
        await asyncio.wait_for(probe.ping(), timeout=timeout_seconds)
    except TimeoutError:
        return ComponentHealth(status="degraded", detail=f"timeout sau {timeout_seconds}s")
    except Exception as exc:
        return ComponentHealth(status="degraded", detail=f"{type(exc).__name__}: {exc}")
    return ComponentHealth(status="ok")


async def check_health(
    probes: Mapping[str, HealthProbe], *, timeout_seconds: float = 3.0
) -> HealthReport:
    names = list(probes)
    results = await asyncio.gather(*(_check_one(probes[n], timeout_seconds) for n in names))
    components = dict(zip(names, results, strict=True))
    overall: Status = "ok" if all(c.status == "ok" for c in components.values()) else "degraded"
    return HealthReport(status=overall, components=components)
