from typing import Protocol

from src.contracts import JsonObject


class SemanticRepository(Protocol):
    def search(self, request: JsonObject) -> list[JsonObject]: ...


class EmptySemanticRepository:
    def search(self, request: JsonObject) -> list[JsonObject]:
        return []
