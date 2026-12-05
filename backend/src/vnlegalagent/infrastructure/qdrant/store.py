from __future__ import annotations

from qdrant_client import AsyncQdrantClient, models

from vnlegalagent.contracts.agents import SemanticCandidate
from vnlegalagent.contracts.ids import qdrant_id_for

DENSE = "dense"


class QdrantStore:
    """Cài `SemanticStore`. Point id = UUIDv5(chunk_id); payload chỉ có chunk_id và doc_id."""

    def __init__(self, client: AsyncQdrantClient, *, collection: str, dim: int = 1024) -> None:
        self._client = client
        self._collection = collection
        self._dim = dim

    async def ensure_collection(self) -> None:
        if await self._client.collection_exists(self._collection):
            return
        await self._client.create_collection(
            self._collection,
            vectors_config={
                DENSE: models.VectorParams(
                    size=self._dim,
                    distance=models.Distance.COSINE,
                    datatype=models.Datatype.FLOAT16,
                    on_disk=True,
                )
            },
            hnsw_config=models.HnswConfigDiff(m=16, ef_construct=64, on_disk=True),
        )
        await self._client.create_payload_index(
            self._collection, "doc_id", models.PayloadSchemaType.KEYWORD
        )

    async def upsert(self, items: list[tuple[str, str, list[float]]]) -> None:
        """Mỗi phần tử: (chunk_id, doc_id, vector dày). Kênh từ khóa là BM25 store, không nằm trong Qdrant."""
        points = [
            models.PointStruct(
                id=qdrant_id_for(chunk_id),
                vector={DENSE: [float(x) for x in vec]},
                payload={"chunk_id": chunk_id, "doc_id": doc_id},
            )
            for chunk_id, doc_id, vec in items
        ]
        await self._client.upsert(self._collection, points=points, wait=True)

    @staticmethod
    def _filter(doc_ids: list[str] | None) -> models.Filter | None:
        if doc_ids is None:
            return None
        return models.Filter(
            must=[models.FieldCondition(key="doc_id", match=models.MatchAny(any=doc_ids))]
        )

    async def _query(
        self,
        query: list[float],
        using: str,
        doc_ids: list[str] | None,
        limit: int,
    ) -> list[SemanticCandidate]:
        res = await self._client.query_points(
            self._collection,
            query=query,
            using=using,
            query_filter=self._filter(doc_ids),
            limit=limit,
            with_payload=True,
        )
        return [
            SemanticCandidate(
                rank=i,
                qdrant_id=str(p.id),
                chunk_id=str((p.payload or {})["chunk_id"]),
                doc_id=str((p.payload or {})["doc_id"]),
                score=float(p.score),
            )
            for i, p in enumerate(res.points, start=1)
        ]

    async def dense_search(
        self, vector: list[float], *, doc_ids: list[str] | None, limit: int
    ) -> list[SemanticCandidate]:
        return await self._query([float(x) for x in vector], DENSE, doc_ids, limit)

    async def all_chunk_ids(self) -> set[str]:
        ids: set[str] = set()
        offset = None
        while True:
            points, offset = await self._client.scroll(
                self._collection, limit=1000, offset=offset, with_payload=["chunk_id"],
                with_vectors=False,
            )  # fmt: skip
            ids.update(str((p.payload or {})["chunk_id"]) for p in points)
            if offset is None:
                return ids
