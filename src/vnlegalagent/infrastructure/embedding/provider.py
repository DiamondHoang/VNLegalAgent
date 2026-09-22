"""EmbeddingProvider implementation compatible with stored vectors (member A)."""


class DocumentChunkEmbeddingProvider:
    dimensions = 1024

    def __init__(self, model_name: str) -> None:
        self._model_name = model_name

    async def embed_query(self, text: str) -> list[float]:
        raise NotImplementedError("Member A: embed the query with the indexed model")
