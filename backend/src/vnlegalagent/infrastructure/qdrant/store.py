from __future__ import annotations

import re
import zlib
from collections import Counter

from qdrant_client import AsyncQdrantClient, models

from vnlegalagent.contracts.agents import SemanticCandidate
from vnlegalagent.contracts.ids import qdrant_id_for

DENSE = "dense"
SPARSE = "bm25"
_TOKEN = re.compile(r"\w+", re.UNICODE)


BM25_K1, BM25_B = 1.2, 0.75
BM25_AVGDL = 61.68  # độ dài token trung bình của đoạn (đo bằng scripts/reindex_bm25.py)


def _tokens(text: str) -> Counter[int]:
    return Counter(zlib.crc32(t.encode("utf-8")) for t in _TOKEN.findall(text.lower()))


def sparse_vector(text: str) -> models.SparseVector:
    """Vector thưa phía CÂU TRUY VẤN: mỗi token duy nhất trọng số 1 (Qdrant nhân IDF khi chấm)."""
    items = sorted(_tokens(text))
    return models.SparseVector(indices=list(items), values=[1.0] * len(items))


def bm25_doc_vector(text: str, avgdl: float = BM25_AVGDL) -> models.SparseVector:
    """Vector thưa phía ĐOẠN theo BM25: tf*(k1+1)/(tf+k1*(1-b+b*dl/avgdl)); IDF do Qdrant (Modifier.IDF)."""
    counts = _tokens(text)
    dl = sum(counts.values())
    norm = BM25_K1 * (1 - BM25_B + BM25_B * dl / avgdl)
    items = sorted(counts.items())
    return models.SparseVector(
        indices=[i for i, _ in items],
        values=[tf * (BM25_K1 + 1) / (tf + norm) for _, tf in items],
    )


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
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
            hnsw_config=models.HnswConfigDiff(m=16, ef_construct=64, on_disk=True),
        )
        await self._client.create_payload_index(
            self._collection, "doc_id", models.PayloadSchemaType.KEYWORD
        )

    async def upsert(self, items: list[tuple[str, str, list[float], str]]) -> None:
        """Mỗi phần tử: (chunk_id, doc_id, vector dày, nội dung để dựng vector thưa)."""
        points = [
            models.PointStruct(
                id=qdrant_id_for(chunk_id),
                vector={DENSE: [float(x) for x in vec], SPARSE: bm25_doc_vector(text)},
                payload={"chunk_id": chunk_id, "doc_id": doc_id},
            )
            for chunk_id, doc_id, vec, text in items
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
        query: list[float] | models.SparseVector,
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

    async def sparse_search(
        self, query: str, *, doc_ids: list[str] | None, limit: int
    ) -> list[SemanticCandidate]:
        sv = sparse_vector(query)
        if not sv.indices:
            return []
        return await self._query(sv, SPARSE, doc_ids, limit)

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
