"""Neo4j driver construction and lifecycle configuration (member B)."""

from dataclasses import dataclass
from neo4j import AsyncDriver, AsyncGraphDatabase

@dataclass(frozen=True, slots=True)
class Neo4jSettings:
    uri: str
    username: str
    password: str
    database: str = "neo4j"


def create_neo4j_driver(settings: Neo4jSettings) -> AsyncDriver:
    return AsyncGraphDatabase.driver(
        settings.uri,
        auth=(settings.username, settings.password),
    )
