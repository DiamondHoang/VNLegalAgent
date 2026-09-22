"""Legal Document Retrieval Agent entry point (member A)."""

from vnlegalagent.contracts import DocumentEvidence, DocumentRetrievalRequest
from vnlegalagent.ports import DocumentStore


class LegalDocumentRetrievalAgent:
    def __init__(self, store: DocumentStore) -> None:
        self._store = store

    async def run(self, request: DocumentRetrievalRequest) -> DocumentEvidence:
        raise NotImplementedError("Member A: dispatch the requested document action")
