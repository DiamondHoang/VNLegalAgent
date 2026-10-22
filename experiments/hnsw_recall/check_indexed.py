"""Chunk có nằm trong Qdrant không, và Qdrant có đủ chunk không.

probe.py đã loại trừ HNSW: exact=True vét cạn toàn collection mà gold chunk
vẫn không có trong top-20. Còn đúng hai khả năng:

  (a) vector của nó CÓ trong collection nhưng thật sự xếp hạng thấp;
  (b) vector của nó KHÔNG có trong collection.

Script này phân biệt hai khả năng đó bằng cách lấy thẳng point theo id, và
đếm tổng số point so với số dòng trong document_chunks.json.

qdrant_id = uuid5(NAMESPACE, chunk_id) — đúng công thức dùng khi import.

Chạy::

    python experiments/hnsw_recall/check_indexed.py 185666_000006_fa102e5d1796 ...
"""

from __future__ import annotations

import asyncio
import os
import sys
import uuid

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))

NAMESPACE = uuid.UUID("5b46dbca-5694-51d5-a9bc-6400b9144c27")

DEFAULT_IDS = (
    "185666_000006_fa102e5d1796",  # gold — "Đơn vị sự nghiệp công lập;"
    "185666_000015_1c63bc74bf34",  # "Cảnh cáo;"
    "185666_000016_faf925a34dfb",  # "Phạt tiền."
    "185666_000014_21abd1e8b19e",  # "Hình thức xử phạt chính" — ĐÃ thấy trong kết quả
    "179690_000053_145a10def97b",  # "Đơn vị sự nghiệp công lập" — ĐÃ thấy, hạng 2 exact
)


async def main() -> int:
    from vnlegalagent.infrastructure.qdrant.client import (
        QdrantSettings,
        create_qdrant_client,
    )

    chunk_ids = sys.argv[1:] or list(DEFAULT_IDS)
    settings = QdrantSettings.from_env()
    client = create_qdrant_client(settings)

    info = await client.get_collection(settings.collection_name)
    total = getattr(info, "points_count", None)
    print(f"\ncollection {settings.collection_name}")
    print(f"points_count = {total:,}" if isinstance(total, int) else f"points_count = {total}")
    print("document_chunks.json có 672.614 chunk — hai số này phải bằng nhau.\n")

    ids = [str(uuid.uuid5(NAMESPACE, cid)) for cid in chunk_ids]
    points = await client.retrieve(
        collection_name=settings.collection_name,
        ids=ids,
        with_payload=True,
        with_vectors=False,
    )
    present = {str(getattr(p, "id", "")) for p in points}

    width = max(len(c) for c in chunk_ids)
    for cid, pid in zip(chunk_ids, ids):
        mark = "CÓ trong index" if pid in present else "*** KHÔNG CÓ TRONG INDEX ***"
        print(f"  {cid:<{width}}  {pid}  {mark}")

    missing = sum(1 for pid in ids if pid not in present)
    print(f"\nthiếu {missing}/{len(ids)}")
    await client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
