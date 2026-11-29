"""`vnla health` trả ok/degraded theo từng thành phần (T017a)."""

from vnlegalagent.health import HealthReport, check_health


class _Probe:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error

    async def ping(self) -> None:
        if self.error is not None:
            raise self.error


async def test_all_components_ok() -> None:
    report = await check_health({"postgres": _Probe(), "qdrant": _Probe(), "neo4j": _Probe()})
    assert isinstance(report, HealthReport)
    assert report.status == "ok"
    assert {name: c.status for name, c in report.components.items()} == {
        "postgres": "ok",
        "qdrant": "ok",
        "neo4j": "ok",
    }


async def test_one_failing_component_degrades_overall() -> None:
    report = await check_health(
        {"postgres": _Probe(), "qdrant": _Probe(ConnectionError("refused")), "neo4j": _Probe()}
    )
    assert report.status == "degraded"
    assert report.components["qdrant"].status == "degraded"
    assert "refused" in (report.components["qdrant"].detail or "")
    assert report.components["postgres"].status == "ok"


async def test_probe_timeout_is_degraded_not_raised() -> None:
    import asyncio

    class _Slow:
        async def ping(self) -> None:
            await asyncio.sleep(5)

    report = await check_health({"postgres": _Slow()}, timeout_seconds=0.05)
    assert report.status == "degraded"
    assert "timeout" in (report.components["postgres"].detail or "").lower()
