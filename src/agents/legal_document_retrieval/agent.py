from src.contracts import JsonObject
from .repository import DocumentRepository, EmptyDocumentRepository


class LegalDocumentRetrievalAgent:
    def __init__(self, repository: DocumentRepository | None = None) -> None:
        self.repository = repository or EmptyDocumentRepository()

    def run(self, payload: JsonObject) -> JsonObject:
        result = self.repository.retrieve(payload)
        return {
            "documents": result.get("documents", []),
            "document_chunks": result.get("document_chunks", []),
        }
