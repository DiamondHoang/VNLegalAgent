"""Giao diện trừu tượng (Protocol) giữa logic nghiệp vụ và hạ tầng. Chỉ được import `contracts`."""

from vnlegalagent.ports.document_store import DocumentStore
from vnlegalagent.ports.embedding import Embedder
from vnlegalagent.ports.llm import LlmClient
from vnlegalagent.ports.relationship_store import RelationshipStore
from vnlegalagent.ports.reranker import Reranker
from vnlegalagent.ports.run_store import RunStore
from vnlegalagent.ports.semantic_store import SemanticStore

__all__ = [
    "DocumentStore",
    "Embedder",
    "LlmClient",
    "RelationshipStore",
    "Reranker",
    "RunStore",
    "SemanticStore",
]
