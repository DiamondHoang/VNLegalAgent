"""Đo xem HNSW có thực sự trả về đúng top-K hay không.

Lý do viết script này: cùng một câu hỏi, chạy hai lần qua CLI cho ra hai tập
kết quả khác nhau, trong khi MỌI chunk xuất hiện ở cả hai lần đều có score
giống nhau đến 4 chữ số thập phân. Score giống nhau nghĩa là vector truy vấn
giống nhau; tập kết quả khác nhau nghĩa là chính tầng tìm kiếm bỏ sót.

HNSW là tìm kiếm *gần đúng*. Nó không hứa trả về đúng K láng giềng gần nhất,
chỉ hứa trả về K điểm "khá gần". Mức gần đúng đó do tham số ``hnsw_ef`` quyết
định, và QdrantSemanticStore.search() hiện không truyền ``search_params``, nên
đang chạy bằng mặc định của Qdrant.

Script so sánh mỗi chế độ với ``exact=True`` (duyệt vét cạn, đúng theo định
nghĩa cosine) để ra một con số duy nhất: **recall@K**. Đó là tỷ lệ láng giềng
thật sự mà HNSW tìm thấy. Nếu con số này nhỏ hơn 1.0 thì mọi thí nghiệm đo
chất lượng embedding chạy qua đường này đều đang đo lẫn cả lỗi của index.

Chạy::

    python experiments/hnsw_recall/probe.py \
        --question "đơn vị sự nghiệp công lập có bị xử phạt vi phạm hành chính về đường bộ không" \
        --gold 185666_000006_fa102e5d1796
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))

DEFAULT_EF = (64, 128, 256, 512, 1024)


async def search(client, collection, vector, limit, *, search_params=None):
    """Một lần truy vấn, trả về [(chunk_id, score)] theo đúng thứ tự Qdrant."""
    response = await client.query_points(
        collection_name=collection,
        query=list(vector),
        limit=limit,
        search_params=search_params,
        with_payload=["chunk_id", "doc_id"],
        with_vectors=False,
    )
    points = getattr(response, "points", None)
    points = list(points) if points is not None else list(response)
    return [
        (str((getattr(p, "payload", None) or {}).get("chunk_id", "")), float(getattr(p, "score", 0.0)))
        for p in points
    ]


def rank_of(results, chunk_id):
    for i, (cid, _) in enumerate(results, start=1):
        if cid == chunk_id:
            return i
    return None


def report(name, results, truth, gold, elapsed_ms):
    truth_ids = [c for c, _ in truth]
    found = len(set(c for c, _ in results) & set(truth_ids))
    recall = found / len(truth_ids) if truth_ids else 0.0
    rank = rank_of(results, gold) if gold else None
    cutoff = results[-1][1] if results else float("nan")
    gold_text = "—"
    if gold:
        gold_text = str(rank) if rank else "KHÔNG CÓ"
    print(
        f"  {name:<16} recall@K {recall:>6.1%}  ({found}/{len(truth_ids)})"
        f"   score thấp nhất {cutoff:.4f}"
        f"   hạng gold {gold_text:>8}"
        f"   {elapsed_ms:>7.0f} ms"
    )
    return recall


async def main() -> int:
    import time

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", required=True)
    parser.add_argument("--gold", default=None, help="chunk_id đáp án đúng, nếu biết")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--ef", default=",".join(str(e) for e in DEFAULT_EF))
    parser.add_argument("--repeat", type=int, default=3, help="số lần lặp chế độ mặc định")
    args = parser.parse_args()

    from qdrant_client import models

    from vnlegalagent.infrastructure.embedding.provider import (
        DocumentChunkEmbeddingProvider,
    )
    from vnlegalagent.infrastructure.qdrant.client import (
        QdrantSettings,
        create_qdrant_client,
    )

    settings = QdrantSettings.from_env()
    client = create_qdrant_client(settings)
    embedder = DocumentChunkEmbeddingProvider()

    print(f"\ncollection = {settings.collection_name}   top_k = {args.top_k}")
    print(f"câu hỏi    = {args.question}")
    if args.gold:
        print(f"gold       = {args.gold}")
    print()

    await embedder.warmup()
    vector = await embedder.embed_query(args.question)

    # Chân lý: duyệt vét cạn toàn bộ collection, không qua đồ thị HNSW.
    started = time.perf_counter()
    truth = await search(
        client, settings.collection_name, vector, args.top_k,
        search_params=models.SearchParams(exact=True),
    )
    exact_ms = (time.perf_counter() - started) * 1000
    print("Chuẩn đối chiếu — exact=True (vét cạn, đúng theo định nghĩa cosine):")
    report("exact", truth, truth, args.gold, exact_ms)
    print()

    print("HNSW gần đúng:")
    # Mặc định hiện tại của code: không truyền search_params.
    recalls = []
    for i in range(args.repeat):
        started = time.perf_counter()
        got = await search(client, settings.collection_name, vector, args.top_k)
        recalls.append(
            report(f"mặc định #{i + 1}", got, truth, args.gold, (time.perf_counter() - started) * 1000)
        )
    if len(set(round(r, 4) for r in recalls)) > 1:
        print("  ^ recall thay đổi giữa các lần chạy CÙNG một vector — index không ổn định.\n")
    else:
        print()

    for ef in [int(e) for e in args.ef.split(",") if e.strip()]:
        started = time.perf_counter()
        got = await search(
            client, settings.collection_name, vector, args.top_k,
            search_params=models.SearchParams(hnsw_ef=ef),
        )
        report(f"hnsw_ef={ef}", got, truth, args.gold, (time.perf_counter() - started) * 1000)

    print("\nTop-10 theo exact — đây mới là câu trả lời đúng của embedding:")
    for i, (cid, score) in enumerate(truth[:10], start=1):
        mark = "  <<< GOLD" if cid == args.gold else ""
        print(f"  [{i:>2}] {score:.4f}  {cid}{mark}")

    await client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
