"""Port for converting text into embedding vectors."""

from typing import Protocol, runtime_checkable


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Create embeddings compatible with the configured semantic store."""

    @property
    def dimensions(self) -> int: ...

    async def embed_query(self, text: str) -> list[float]: ...
