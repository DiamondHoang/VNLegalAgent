from typing import Protocol

from src.contracts import JsonObject


class RelationshipRepository(Protocol):
    def traverse_incoming(self, request: JsonObject) -> list[JsonObject]: ...


class EmptyRelationshipRepository:
    def traverse_incoming(self, request: JsonObject) -> list[JsonObject]:
        return []
