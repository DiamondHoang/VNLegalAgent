#!/usr/bin/env python3
"""Cổng nghiệm thu: chạy 1.000 câu QUA ĐƯỜNG MÃ CHÍNH rồi so với BEST.md.

    python experiments/fullscale/verify_src.py --limit 20     # chạy thử
    python experiments/fullscale/verify_src.py                # cả bộ đề

**Vì sao cần script này.** Mọi con số trong `BEST.md` đo bằng các script ở
`experiments/fullscale/`: chúng đọc thẳng `.npz`/`.npy` trên đĩa, tự tính
dense bằng numpy, tự ghép chuỗi cho cross-encoder. Không script nào chạm vào
`src/`. Code trong `src/` là một bản CHÉP LẠI logic đó sang kiến trúc thật
(Qdrant, PostgreSQL, port/adapter), nên hai bên có thể lệch nhau mà cả hai
vẫn "chạy được". Bộ kiểm thử đơn vị chứng minh từng mảnh đúng như thiết kế;
nó không chứng minh cả đường ống ghép lại ra cùng con số.

Script này gọi đúng những hàm mà CLI gọi — kể cả `doc_titles` và
`parent_context_map` được import thẳng từ `retrieval/cli.py`, để không có
nguy cơ dựng lại chuỗi theo một cách hơi khác.

**Chạy được nhiều lần.** 1.000 câu × ~3 giây ≈ 50 phút. Tiến độ ghi ra đĩa
sau mỗi lô; chạy lại thì bỏ qua phần đã xong. Dùng `--restart` để bỏ hết.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

from vnlegalagent.contracts import (  # noqa: E402
    DocumentRetrievalAction,
    DocumentRetrievalRequest,
    SemanticRetrievalRequest,
)
from vnlegalagent.retrieval.semantic.handoff import (  # noqa: E402
    doc_titles,
    parent_context_map,
)
from vnlegalagent.retrieval.document.service import retrieve_documents  # noqa: E402
from vnlegalagent.retrieval.semantic.fusion import DEFAULT_FUSION_LIMIT  # noqa: E402
from vnlegalagent.retrieval.semantic.rerank import (  # noqa: E402
    DEFAULT_RERANK_TOP_K,
    rerank_candidates,
)
from vnlegalagent.retrieval.semantic.service import (  # noqa: E402
    chunk_ids_in_rank_order,
    retrieve_hybrid_candidates,
)

GOLD = os.path.join(
    ROOT, "experiments", "hierarchy_prefix", "out", "gold_set_1k.json"
)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
STATE = os.path.join(OUT, "verify_src.json")

#: Vô cực dùng cho "không tìm thấy", để các phép tính không phải tách nhánh.
INF = 10**9

#: Mốc của BEST.md, đo bằng đường thí nghiệm. Đây là thứ phải tái lập.
TARGET = {
    "tất cả": {"R@1": 0.491, "R@5": 0.720, "R@10": 0.790, "MRR@10": 0.588,
               "recall@200": 0.904},
    "tầng A": {"R@1": 0.358, "R@5": 0.618, "R@10": 0.706, "MRR@10": 0.466,
               "recall@200": 0.861},
    "tầng B": {"R@1": 0.735, "R@5": 0.907, "R@10": 0.944, "MRR@10": 0.811,
               "recall@200": 0.983},
}

#: Lệch dưới ngần này điểm thì coi như khớp. Chỉ mục BM25 dựng từ PostgreSQL
#: chứ không từ metadata.json nên độ dài trung bình đã lệch sẵn 0,5%; đòi
#: khớp từng chữ số là đòi một thứ không có.
TOLERANCE = 0.010


def load_entries(limit: int | None) -> list[dict]:
    with open(GOLD, encoding="utf-8") as handle:
        entries = json.load(handle)["entries"]
    return entries[:limit] if limit else entries


def load_state(restart: bool) -> dict:
    if restart or not os.path.exists(STATE):
        return {}
    with open(STATE, encoding="utf-8") as handle:
        return json.load(handle)


def save_state(state: dict) -> None:
    os.makedirs(OUT, exist_ok=True)
    tmp = STATE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(state, handle, ensure_ascii=False)
    os.replace(tmp, STATE)


def rank_of(chunk_ids: list[str], gold: str) -> int:
    """Hạng 1-based của chunk gold, hoặc INF nếu không có mặt."""
    try:
        return chunk_ids.index(gold) + 1
    except ValueError:
        return INF


def metrics(ranks: list[int]) -> dict:
    n = len(ranks) or 1
    out = {f"R@{k}": round(sum(1 for r in ranks if r <= k) / n, 4)
           for k in (1, 5, 10, 20)}
    out["MRR@10"] = round(
        sum(1 / r if r <= 10 else 0.0 for r in ranks) / n, 4
    )
    out[f"recall@{DEFAULT_FUSION_LIMIT}"] = round(
        sum(1 for r in ranks if r <= DEFAULT_FUSION_LIMIT) / n, 4
    )
    out["n"] = len(ranks)
    return out


async def run_one(entry: dict, stack: dict) -> dict:
    """Một câu hỏi, đúng các bước mà CLI chạy."""
    question = entry["question"]
    gold = entry["gold_chunk_id"]

    started = time.time()
    candidates = await retrieve_hybrid_candidates(
        SemanticRetrievalRequest(query=question),
        stack["embedder"],
        stack["semantic_store"],
        stack["lexical_store"],
    )
    ordered = chunk_ids_in_rank_order(candidates)
    rank_pre = rank_of(ordered, gold)
    if not ordered:
        return {"pre": INF, "post": INF, "ms": round((time.time() - started) * 1000)}

    evidence = await retrieve_documents(
        DocumentRetrievalRequest(
            action=DocumentRetrievalAction.GET_CHUNKS_BY_IDS, chunk_ids=ordered
        ),
        stack["document_store"],
    )
    reranked = await rerank_candidates(
        question,
        candidates,
        evidence.document_chunks,
        stack["reranker"],
        titles=doc_titles(evidence),
        contexts=await parent_context_map(evidence, stack["document_store"]),
        top_k=DEFAULT_RERANK_TOP_K,
    )
    return {
        "pre": rank_pre,
        "post": rank_of(chunk_ids_in_rank_order(reranked), gold),
        "ms": round((time.time() - started) * 1000),
    }


async def build_stack() -> tuple[dict, object, object]:
    from vnlegalagent.infrastructure.embedding import DocumentChunkEmbeddingProvider
    from vnlegalagent.infrastructure.lexical import Bm25LexicalStore
    from vnlegalagent.infrastructure.postgres.connection import (
        PostgresSettings,
        create_connection_pool,
    )
    from vnlegalagent.infrastructure.postgres.document_store import (
        PostgresDocumentStore,
    )
    from vnlegalagent.infrastructure.qdrant.client import (
        QdrantSettings,
        create_qdrant_client,
    )
    from vnlegalagent.infrastructure.qdrant.semantic_store import QdrantSemanticStore
    from vnlegalagent.infrastructure.reranker import CrossEncoderReranker

    pool = await create_connection_pool(PostgresSettings.from_env())
    qdrant_settings = QdrantSettings.from_env()
    client = create_qdrant_client(qdrant_settings)

    lexical = Bm25LexicalStore()
    if not lexical.available():
        raise SystemExit(
            "Không thấy chỉ mục BM25. Chạy database/bm25/build_index.py trước — "
            "thiếu nó thì script này đo một kênh và con số sẽ không so được."
        )

    embedder = DocumentChunkEmbeddingProvider()
    await embedder.warmup()
    stack = {
        "embedder": embedder,
        "semantic_store": QdrantSemanticStore(client, qdrant_settings.collection_name),
        "document_store": PostgresDocumentStore(pool),
        "lexical_store": lexical,
        "reranker": CrossEncoderReranker(),
    }
    return stack, pool, client


#: Dưới ngần này câu thì không so với mốc. Mốc đo trên 1.000 câu với tỉ lệ
#: tầng 646/354; một lát cắt nhỏ lấy theo thứ tự file vừa nghiêng tỉ lệ đó
#: vừa thô (ở n = 20 thì R@1 nhảy từng bước 0,05, tầng A từng bước 0,125).
#: In ra chữ "LỆCH" trong hoàn cảnh ấy là phát một báo động giả.
MIN_FOR_VERDICT = 1000


def report(entries: list[dict], state: dict) -> None:
    groups = {
        "tất cả": lambda e: True,
        "tầng A": lambda e: e.get("stratum") == "A",
        "tầng B": lambda e: e.get("stratum") == "B",
    }
    columns = ("R@1", "R@5", "R@10", "MRR@10", "recall@200")
    judge = len(state) >= MIN_FOR_VERDICT
    print(f"\n{'':10} {'R@1':>8} {'R@5':>8} {'R@10':>8} {'MRR@10':>8} "
          f"{'rec@200':>9}   n")
    worst = 0.0
    for name, keep in groups.items():
        ranks = [state[str(i)]["post"] for i, e in enumerate(entries)
                 if str(i) in state and keep(e)]
        if not ranks:
            continue
        got = metrics(ranks)
        want = TARGET[name]
        line = f"{name:10}"
        for key in columns:
            value = got[key]
            delta = abs(value - want[key])
            worst = max(worst, delta)
            flag = ("!" if delta > TOLERANCE else " ") if judge else " "
            line += f" {value:7.3f}{flag}"
        print(line + f"  {got['n']}")
        if judge:
            print(f"{'  mốc':10}" + "".join(f" {want[k]:7.3f} " for k in columns))

    done = [state[k] for k in state]
    if done:
        times = sorted(d["ms"] for d in done)
        print(f"\nđộ trễ trung vị {times[len(times)//2]:,} ms/câu")

    print()
    if not judge:
        print(f"Mới {len(state):,}/{MIN_FOR_VERDICT:,} câu — CHƯA so với mốc. "
              "Mốc đo trên cả bộ đề với tỉ lệ tầng 646/354; một lát cắt nhỏ "
              "lấy theo thứ tự file vừa nghiêng tỉ lệ đó vừa thô, nên so ở đây "
              "chỉ sinh ra báo động giả. Chạy không có --limit để nghiệm thu.")
        return
    if worst <= TOLERANCE:
        print(f"KHỚP — lệch lớn nhất {worst:.3f} điểm. Mã chính tái lập được "
              "số đo của thí nghiệm.")
    else:
        print(f"LỆCH — chỗ lệch nhất {worst:.3f} điểm (ngưỡng {TOLERANCE}). "
              "Nghi can số một là chuỗi đưa cho cross-encoder: ngữ cảnh điều "
              "cha ở đây hỏi PostgreSQL còn thí nghiệm đọc tuần tự "
              "document_chunks.json. So một câu cụ thể giữa hai bên trước khi "
              "đi tìm chỗ khác.")


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None,
                        help="Chỉ chạy N câu đầu. Dùng để thử trước khi chạy cả bộ.")
    parser.add_argument("--restart", action="store_true", help="Bỏ tiến độ cũ")
    parser.add_argument("--save-every", type=int, default=20)
    args = parser.parse_args()

    entries = load_entries(args.limit)
    state = load_state(args.restart)
    todo = [i for i in range(len(entries)) if str(i) not in state]
    print(f"{len(entries):,} câu, {len(entries) - len(todo):,} đã có, "
          f"{len(todo):,} phải chạy")

    if todo:
        stack, pool, client = await build_stack()
        started = time.time()
        try:
            for position, index in enumerate(todo, start=1):
                state[str(index)] = await run_one(entries[index], stack)
                if position % args.save_every == 0 or position == len(todo):
                    save_state(state)
                    rate = (time.time() - started) / position
                    left = (len(todo) - position) * rate
                    print(f"  {position:,}/{len(todo):,}  "
                          f"{rate:.1f} s/câu  còn ~{left/60:.0f} phút", flush=True)
        finally:
            save_state(state)
            await pool.close()
            await client.close()

    report(entries, state)


if __name__ == "__main__":
    asyncio.run(main())
