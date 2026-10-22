"""EmbeddingProvider implementation compatible with the stored vectors.

Every parameter here mirrors ``processing/embed_document_chunks.py`` exactly.
A query embedded with different settings lands in a different region of the
space and every similarity score becomes meaningless — silently, with no
error anywhere.

The settings that must match:

* model ``BAAI/bge-m3``
* dense output only (``return_dense=True``, sparse and ColBERT off)
* ``max_length=8192``
* **no instruction prefix** — the corpus was embedded from raw text. Prefixing
  queries is correct for the bge-v1.5 family and wrong for bge-m3; it is the
  classic silent regression when moving between them.

``FlagEmbedding`` is blocking, so encoding runs in a worker thread.
"""

from __future__ import annotations

import asyncio
from typing import Any, Sequence

from . import model_registry

DEFAULT_MODEL = "BAAI/bge-m3"
DEFAULT_MAX_LENGTH = 8192
EMBEDDING_DIMENSIONS = 1024


class DocumentChunkEmbeddingProvider:
    """Embed a query into the same space as the indexed chunks."""

    dimensions = EMBEDDING_DIMENSIONS

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        *,
        device: str | None = None,
        max_length: int = DEFAULT_MAX_LENGTH,
    ) -> None:
        self._model_name = model_name
        self._device = device
        self._max_length = max_length

    @property
    def model_name(self) -> str:
        return self._model_name

    async def warmup(self) -> None:
        """Load the model before serving traffic."""
        await model_registry.warmup(self._model_name, self._device)

    async def embed_query(self, text: str) -> list[float]:
        """Return the dense vector for one query.

        The query is passed through unchanged: no prefix, no template, no
        normalisation beyond what the model does internally.
        """
        if not text or not text.strip():
            raise ValueError("Cannot embed an empty query")
        model = await model_registry.get_model(self._model_name, self._device)
        vectors = await asyncio.to_thread(self._encode, model, [text])
        vector = vectors[0]
        if len(vector) != self.dimensions:
            raise ValueError(
                f"Model returned {len(vector)} dimensions, expected "
                f"{self.dimensions}; the query would not match the index."
            )
        return vector

    def _encode(self, model: Any, texts: Sequence[str]) -> list[list[float]]:
        # FlagEmbedding gates every progress bar on
        # ``disable=len(sentences) < batch_size``. Passing exactly len(texts)
        # leaves them enabled, which paints "pre tokenize" and "Inference
        # Embeddings" over the terminal on every single query. One more than
        # the input count silences them; the loop still runs once, so the
        # vectors are identical to what the indexing script produced.
        result = model.encode(
            list(texts),
            batch_size=len(texts) + 1,
            max_length=self._max_length,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )
        dense = result["dense_vecs"]
        return [_to_list(vector) for vector in dense]


def _to_list(vector: Any) -> list[float]:
    tolist = getattr(vector, "tolist", None)
    return [float(value) for value in (tolist() if tolist else vector)]


class FixtureEmbeddingProvider:
    """Serve pre-computed vectors from a fixture.

    Unit tests must not load torch, so they use this. It implements the same
    port, which is the point: swapping it in changes nothing above the port.
    """

    dimensions = EMBEDDING_DIMENSIONS

    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self._vectors = vectors

    async def embed_query(self, text: str) -> list[float]:
        try:
            vector = self._vectors[text]
        except KeyError:
            raise KeyError(
                f"No fixture vector for query {text!r}. "
                "Add it with tests/fixtures/extract_member_a.py."
            ) from None
        if len(vector) != self.dimensions:
            raise ValueError(
                f"Fixture vector has {len(vector)} dimensions, expected "
                f"{self.dimensions}"
            )
        return list(vector)


__all__ = [
    "DEFAULT_MAX_LENGTH",
    "DEFAULT_MODEL",
    "EMBEDDING_DIMENSIONS",
    "DocumentChunkEmbeddingProvider",
    "FixtureEmbeddingProvider",
]
