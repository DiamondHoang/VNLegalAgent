#test_neo4j_client.py

import unittest

from neo4j import AsyncDriver

from vnlegalagent.infrastructure.neo4j.client import (
    Neo4jSettings,
    create_neo4j_driver,
)


class Neo4jClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_creates_async_driver_with_managed_lifecycle(self):
        settings = Neo4jSettings(
            uri="bolt://127.0.0.1:7687",
            username="unit-test",
            password="unit-test-only",
        )

        async with create_neo4j_driver(settings) as driver:
            self.assertIsInstance(driver, AsyncDriver)