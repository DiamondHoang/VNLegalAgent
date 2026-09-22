"""Document retrieval use cases and action dispatch (member A)."""

from vnlegalagent.contracts import DocumentEvidence, DocumentRetrievalRequest
from vnlegalagent.ports import DocumentStore


async def retrieve_documents(
    request: DocumentRetrievalRequest,
    store: DocumentStore,
) -> DocumentEvidence:
    raise NotImplementedError("Member A: implement document retrieval use cases")
