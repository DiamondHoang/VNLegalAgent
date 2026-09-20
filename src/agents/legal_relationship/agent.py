from src.contracts import JsonObject
from .repository import EmptyRelationshipRepository, RelationshipRepository


class LegalRelationshipAgent:
    def __init__(self, repository: RelationshipRepository | None = None) -> None:
        self.repository = repository or EmptyRelationshipRepository()

    def run(self, payload: JsonObject) -> JsonObject:
        return {"documents": self.repository.traverse_incoming(payload)}
