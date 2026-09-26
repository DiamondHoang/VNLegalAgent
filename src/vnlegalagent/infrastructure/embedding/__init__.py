"""BGE-M3 embedding provider for the semantic lane (member A)."""

from .provider import (
    DEFAULT_MODEL,
    EMBEDDING_DIMENSIONS,
    DocumentChunkEmbeddingProvider,
    FixtureEmbeddingProvider,
)

__all__ = [
    "DEFAULT_MODEL",
    "EMBEDDING_DIMENSIONS",
    "DocumentChunkEmbeddingProvider",
    "FixtureEmbeddingProvider",
]
