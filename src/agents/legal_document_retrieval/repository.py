from typing import Protocol

from src.contracts import JsonObject


class DocumentRepository(Protocol):
    def retrieve(self, request: JsonObject) -> JsonObject: ...


class EmptyDocumentRepository:
    def retrieve(self, request: JsonObject) -> JsonObject:
        return {"documents": [], "document_chunks": []}
