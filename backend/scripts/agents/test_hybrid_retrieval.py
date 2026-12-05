"""Test agent 3: Hybrid Retrieval Agent (không LLM), chạy cô lập trên tập gold riêng.

Đường chạy = `hybrid_search` (đúng đường runtime/e2e): BGE-M3 int8 -> Qdrant dense 200 + BM25 200 -> RRF 1:1 k=20 -> PostgreSQL (nguyên văn,
tên văn bản, ngữ cảnh điều cha) -> bge-reranker int8 (rerank_top_k cặp).

Chạy:  cd backend && ../.venv/Scripts/python.exe scripts/agents/test_hybrid_retrieval.py
Cấu hình từ .env: EMBEDDING_VERSION (chọn collection Qdrant document_chunks_full_v1|v2), BM25_INDEX_DIR,
  EMBEDDING_MODEL_DIR, RERANKER_MODEL_DIR, HYBRID_RETRIEVAL_RERANK, HYBRID_RETRIEVAL_RERANK_TOP_K,
  POSTGRES_*, QDRANT_URL, TEST_LIMIT.
Tập test: dataset/agent-tests/hybrid_retrieval.json (1.000 câu gold, tầng A khó / tầng B dễ).
Chỉ số: R@1/5/10/20, MRR@10, MRR@20, rec@200 trước và sau rerank, tổng và theo tầng A/B; độ trễ trung vị.
Kết quả: results/agent-tests/hybrid_retrieval/{trace.jsonl,result.json,report.md,run.log} (mỗi lần chạy ghi đè kết quả cũ).
"""

from __future__ import annotations

import asyncio
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import AgentTest, run_all
from qdrant_client import AsyncQdrantClient

from vnlegalagent.agents.hybrid_retrieval import HybridConfig, hybrid_search
from vnlegalagent.config import REPO_ROOT, Settings, gpu_available
from vnlegalagent.contracts.agents import SemanticRetrievalRequest
from vnlegalagent.infrastructure.embedding import OnnxEmbedder
from vnlegalagent.infrastructure.lexical import Bm25LexicalStore
from vnlegalagent.infrastructure.postgres import PostgresStore, create_pool
from vnlegalagent.infrastructure.qdrant import QdrantStore
from vnlegalagent.infrastructure.reranker import OnnxReranker

INF = 10**9
TRACE_TOP = 20  # số kết quả đầu lưu vào trace mỗi câu


def rank_of(ids: list[str], gold: str) -> int:
    return ids.index(gold) + 1 if gold in ids else INF


def metrics(ranks: list[int]) -> dict[str, Any]:
    n = len(ranks) or 1
    out: dict[str, Any] = {
        f"R@{k}": round(sum(r <= k for r in ranks) / n, 4) for k in (1, 5, 10, 20)
    }
    out["MRR@10"] = round(sum(1 / r if r <= 10 else 0.0 for r in ranks) / n, 4)
    out["MRR@20"] = round(sum(1 / r if r <= 20 else 0.0 for r in ranks) / n, 4)
    out["rec@200"] = round(sum(r <= 200 for r in ranks) / n, 4)
    out["n"] = len(ranks)
    return out


def _path(p: Path | None, default: str) -> Path:
    p = p or Path(default)
    return p if p.is_absolute() else REPO_ROOT / p


async def main(version: str):
    st = Settings().model_copy(update={"embedding_version": version})
    t = AgentTest(
        "hybrid_retrieval",
        uses_llm=False,
        dataset_ext="json",
        key="index",
        settings=st,
        variant=version,
    )
    emb_dir = _path(st.embedding_model_dir, "data/models/bge-m3-smoke")
    rr_dir = _path(st.reranker_model_dir, "data/models/bge-reranker-v2-m3")
    bm25_dir = _path(st.bm25_index_dir, "data/bm25")
    rerank = st.rerank_enabled  # chỉ rerank khi có GPU
    t.knobs = {
        "EMBEDDING_VERSION": st.embedding_version,
        "qdrant_collection": st.qdrant_collection,
        "embedding_model": emb_dir.name,
        "reranker_model": rr_dir.name if rerank else "(tắt)",
        "HYBRID_RETRIEVAL_RERANK": f"{st.hybrid_retrieval_rerank} (hiệu lực: {rerank}, GPU: {gpu_available()})",
        "HYBRID_RETRIEVAL_RERANK_TOP_K": st.hybrid_retrieval_rerank_top_k,
        "POSTGRES_DB": st.postgres_db,
    }
    entries = json.loads(t.dataset_path.read_text(encoding="utf-8"))[
        "entries"
    ]  # tệp có thêm khóa `dropped`
    entries = entries[: t.limit] if t.limit else entries
    lexical = Bm25LexicalStore(str(bm25_dir))
    if not lexical.available():
        raise SystemExit(
            f"Chưa có chỉ mục BM25 ở {bm25_dir}: nạp dữ liệu bằng `python scripts/load_all.py`"
        )
    pool = await create_pool(st.postgres_dsn)
    client = AsyncQdrantClient(url=st.qdrant_url, check_compatibility=False, timeout=120)
    config = HybridConfig(use_rerank=rerank, rerank_pool=st.hybrid_retrieval_rerank_top_k)
    kw: dict[str, Any] = dict(
        embedder=OnnxEmbedder(emb_dir),
        store=QdrantStore(client, collection=st.qdrant_collection),
        documents=PostgresStore(pool),
        reranker=OnnxReranker(rr_dir) if rerank else None,
        config=config,
        lexical=lexical,
    )
    t.knobs["hybrid"] = (
        f"RRF {config.dense_weight:g}:{config.lexical_weight:g} k={config.rrf_k}, "
        f"depth={config.candidate_depth}, rerank_pool={config.rerank_pool}"
    )
    done: dict[int, dict[str, Any]] = {int(k): v for k, v in t.prev.items()}
    todo = [i for i in range(len(entries)) if i not in done]
    t.log(
        f"{len(entries)} câu, {len(todo)} phải chạy; collection={st.qdrant_collection} db={st.postgres_db}"
    )
    t0 = time.time()
    try:
        for n, i in enumerate(todo, 1):
            e, t1 = entries[i], time.time()
            for attempt in range(6):  # Qdrant ReadTimeout khi bộ nhớ đệm nguội: thử lại
                try:
                    # top_k = độ sâu: cần đủ 200 hạng để tính rec@200 trước/sau rerank
                    res = await hybrid_search(
                        SemanticRetrievalRequest(query=e["question"], top_k=config.candidate_depth),
                        **kw,
                    )
                    pre = res.pre_rerank or res.candidates
                    break
                except Exception:
                    if attempt == 5:
                        raise
                    await asyncio.sleep(3 * (attempt + 1))
            gold = e["gold_chunk_id"]

            def top(c: Any) -> list[dict[str, Any]]:
                return [
                    {
                        "rank": m.rank,
                        "chunk_id": m.chunk_id,
                        "doc_id": m.doc_id,
                        "score": round(m.score, 5),
                    }
                    for m in c.matches[:TRACE_TOP]
                ]

            row = {
                "index": i, "error": None,
                "pre": rank_of([m.chunk_id for m in pre.matches], gold),
                "post": rank_of([m.chunk_id for m in res.candidates.matches], gold),
                "ms": round((time.time() - t1) * 1000),
                "question": e["question"], "stratum": e["stratum"],
                "gold_chunk_id": gold, "gold_doc_id": e["gold_doc_id"],
                "doc_hit_post": any(m.doc_id == e["gold_doc_id"] for m in res.candidates.matches[:TRACE_TOP]),
                "n_pre": len(pre.matches), "missing_chunk_ids": res.missing_chunk_ids[:20],
                "top_pre": top(pre), "top_post": top(res.candidates),
            }  # fmt: skip
            done[i] = row
            t.write_case(row)
            if n % 10 == 0 or n == len(todo):
                t.log(f"{n}/{len(todo)}  {(time.time() - t0) / n:.1f} s/câu")
    finally:
        await pool.close()
        await client.close()

    rows = [done[i] for i in sorted(done)]
    summary: dict[str, Any] = {"groups": {}}
    groups = {
        "tất cả": lambda r: True,
        "tầng A": lambda r: r["stratum"] == "A",
        "tầng B": lambda r: r["stratum"] == "B",
    }
    for name, keep in groups.items():
        sel = [r for r in rows if keep(r)]
        if not sel:
            continue
        summary["groups"][name] = {
            "pre_rerank": metrics([r["pre"] for r in sel]),
            "post_rerank": metrics([r["post"] for r in sel]),
        }
    ms = [r["ms"] for r in rows]
    summary["latency_ms_median"] = statistics.median(ms) if ms else None
    t.finish(summary, rows)
    return t


if __name__ == "__main__":
    asyncio.run(run_all("hybrid_retrieval", ["v1", "v2"], main))
