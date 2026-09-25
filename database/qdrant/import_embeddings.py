"""Stream document chunk embeddings into Qdrant and then enable HNSW indexing."""

from __future__ import annotations

import json
import os
import time
import uuid
from collections.abc import Iterator
from pathlib import Path

from qdrant_client import QdrantClient, models


INPUT = Path(os.getenv("QDRANT_EMBEDDINGS_FILE", "/data/processed/document_chunk_embeddings.jsonl"))
URL = os.getenv("QDRANT_URL", "http://qdrant:6333")
COLLECTION = os.getenv("QDRANT_COLLECTION", "document_chunks")
BATCH_SIZE = int(os.getenv("QDRANT_IMPORT_BATCH_SIZE", "256"))
PARALLEL = int(os.getenv("QDRANT_IMPORT_PARALLEL", "2"))
INDEXING_THRESHOLD_KB = int(os.getenv("QDRANT_INDEXING_THRESHOLD_KB", "10000"))
RECREATE = os.getenv("QDRANT_RECREATE_COLLECTION", "false").lower() in {"1", "true", "yes"}
VECTOR_SIZE = 1024
CHUNK_NAMESPACE = uuid.UUID("5b46dbca-5694-51d5-a9bc-6400b9144c27")


def connect() -> QdrantClient:
    for attempt in range(1, 61):
        try:
            client = QdrantClient(url=URL, timeout=60)
            client.get_collections()
            return client
        except Exception as exc:
            if attempt == 60:
                raise
            print(f"Qdrant is not ready ({exc}); retrying in 2 seconds", flush=True)
            time.sleep(2)
    raise RuntimeError("Qdrant connection retry loop ended unexpectedly")


def iter_points() -> Iterator[models.PointStruct]:
    with INPUT.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            vector = row["embedding"]
            if len(vector) != VECTOR_SIZE:
                raise ValueError(
                    f"Line {line_number} has {len(vector)} dimensions; expected {VECTOR_SIZE}"
                )
            chunk_id = str(row["chunk_id"])
            yield models.PointStruct(
                id=str(uuid.uuid5(CHUNK_NAMESPACE, chunk_id)),
                vector=vector,
                payload={"chunk_id": chunk_id, "doc_id": str(row["doc_id"])},
            )


def main() -> None:
    if not INPUT.is_file():
        raise FileNotFoundError(
            f"Missing required Qdrant import file: {INPUT}. "
            "Place the data directory before starting Docker Compose."
        )
    if BATCH_SIZE < 1 or PARALLEL < 1:
        raise ValueError("QDRANT_IMPORT_BATCH_SIZE and QDRANT_IMPORT_PARALLEL must be positive")

    client = connect()
    exists = client.collection_exists(COLLECTION)
    if exists and RECREATE:
        client.delete_collection(COLLECTION)
        exists = False

    if not exists:
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=models.VectorParams(
                size=VECTOR_SIZE,
                distance=models.Distance.COSINE,
                datatype=models.Datatype.FLOAT16,
                on_disk=True,
            ),
            hnsw_config=models.HnswConfigDiff(m=16, ef_construct=64, on_disk=True),
            optimizers_config=models.OptimizersConfigDiff(indexing_threshold=0),
        )
        client.create_payload_index(
            collection_name=COLLECTION,
            field_name="doc_id",
            field_schema=models.PayloadSchemaType.KEYWORD,
            wait=True,
        )
    else:
        client.update_collection(
            collection_name=COLLECTION,
            optimizers_config=models.OptimizersConfigDiff(indexing_threshold=0),
        )

    print(f"Uploading {INPUT} to collection {COLLECTION}", flush=True)
    client.upload_points(
        collection_name=COLLECTION,
        points=iter_points(),
        batch_size=BATCH_SIZE,
        parallel=PARALLEL,
        max_retries=10,
        wait=True,
    )

    client.update_collection(
        collection_name=COLLECTION,
        optimizers_config=models.OptimizersConfigDiff(
            indexing_threshold=INDEXING_THRESHOLD_KB
        ),
    )
    count = client.count(collection_name=COLLECTION, exact=True).count
    print(f"Uploaded {count:,} points; background HNSW indexing is enabled", flush=True)


if __name__ == "__main__":
    main()
