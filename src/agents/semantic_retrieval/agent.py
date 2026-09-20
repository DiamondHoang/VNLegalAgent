from src.contracts import JsonObject
from .repository import EmptySemanticRepository, SemanticRepository


class SemanticRetrievalAgent:
    def __init__(self, repository: SemanticRepository | None = None) -> None:
        self.repository = repository or EmptySemanticRepository()

    def run(self, payload: JsonObject) -> JsonObject:
        return {"matches": self.repository.search(payload)}
