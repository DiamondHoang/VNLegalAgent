"""Hạ tầng thật qua Testcontainers, dùng chung cho cả phiên test tích hợp."""

from __future__ import annotations

import time
from collections.abc import Iterator

import httpx
import pytest
from testcontainers.core.container import DockerContainer
from testcontainers.core.waiting_utils import wait_for_logs
from testcontainers.postgres import PostgresContainer


@pytest.fixture(scope="session")
def postgres_dsn() -> Iterator[str]:
    with PostgresContainer("postgres:16", driver=None) as pg:
        yield pg.get_connection_url()


@pytest.fixture(scope="session")
def qdrant_url() -> Iterator[str]:
    with DockerContainer("qdrant/qdrant:v1.12.4").with_exposed_ports(6333) as c:
        url = f"http://{c.get_container_host_ip()}:{c.get_exposed_port(6333)}"
        for _ in range(60):
            try:
                if httpx.get(f"{url}/readyz", timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(0.5)
        yield url


@pytest.fixture(scope="session")
def neo4j_conn() -> Iterator[tuple[str, str, str]]:
    c = (
        DockerContainer("neo4j:5.26")
        .with_env("NEO4J_AUTH", "neo4j/testpassword")
        .with_exposed_ports(7687)
    )
    with c:
        wait_for_logs(c, "Started.", timeout=180)
        yield (
            f"bolt://{c.get_container_host_ip()}:{c.get_exposed_port(7687)}",
            "neo4j",
            "testpassword",
        )
