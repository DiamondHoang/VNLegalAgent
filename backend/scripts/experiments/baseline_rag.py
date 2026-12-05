"""Baseline RAG một lượt: truy xuất top-k đoạn -> một lần gọi LLM trả lời. Ba chế độ truy xuất (RAG_MODE):

  bm25    BM25 store (chỉ mục bm25_title: tên văn bản + nguyên văn) ... results/bm25/<model>/run_N        (hàng "BM25 + LLM")
  dense   Qdrant dense (bge-m3, EMBEDDING_VERSION) ... results/naive_rag/<model>/run_N   (hàng "Naive RAG")
  hybrid  BM25 store + dense, RRF 1:1 k=20 depth 200, không rerank ... results/hybrid_rag/<model>/run_N   (hàng "Hybrid RAG")

Không có planner, tìm văn bản, đồ thị quan hệ, Evidence Agent, temporal engine, rerank. Cùng LLM, cùng kho, cùng prompt trả lời.
Để so Validity Accuracy công bằng với Agentic RAG, prompt có thêm mục "Thông tin các văn bản" (doc_id, số hiệu, ngày ban hành, ngày có hiệu lực,
ngày hết hiệu lực, tình trạng hiện tại: đúng các trường văn bản mà Agentic đọc được) và schema có `document_validity` như Agentic.

Chạy:  cd backend && RAG_MODE=bm25 .venv/Scripts/python.exe -X utf8 scripts/experiments/baseline_rag.py
Cấu hình từ `.env` như run_e2e.py (LLM, TEST_LIMIT, E2E_CONCURRENCY, E2E_DATASET, POSTGRES_*, QDRANT_*, EMBEDDING_*).
Tùy chọn: RAG_MODE (mặc định bm25), RAG_TOP_K (mặc định 20 đoạn đưa vào prompt, dùng chung cho cả ba chế độ).

Kết quả: results/<hệ thống>/<model>/run_N/  (resume giống run_e2e: run dở chạy tiếp, đủ thì mở run_{N+1})
  config.json, run.log, records.jsonl, .complete
  <case_id>/00_input.json, 01_retrieval.json, 02_llm_answer.json, final.json
`final.json` cùng khóa với run_e2e/agentic; `retrieved_contexts` theo thứ hạng truy xuất (tính được MRR và Context Recall),
`first_ref_rank` = thứ hạng nhỏ nhất của một đoạn chuẩn (None nếu không có).
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

BACKEND = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND / "scripts" / "agents"))
sys.path.insert(0, str(BACKEND / "scripts" / "experiments"))

from _baseline_common import VALIDITY, coerce_citations, coerce_validity, log_factory, write  # noqa: E402
from _common import COMPLETE_MARK, model_root, pick_run_dir  # noqa: E402
from pydantic import BaseModel, Field, field_validator  # noqa: E402
from qdrant_client import AsyncQdrantClient  # noqa: E402

from vnlegalagent.agents.hybrid_retrieval import HybridConfig, hybrid_search  # noqa: E402
from vnlegalagent.config import REPO_ROOT, Settings  # noqa: E402
from vnlegalagent.contracts.agents import SemanticRetrievalRequest  # noqa: E402
from vnlegalagent.datasets.e2e import load_e2e_cases  # noqa: E402
from vnlegalagent.infrastructure.embedding import OnnxEmbedder  # noqa: E402
from vnlegalagent.infrastructure.lexical import Bm25LexicalStore  # noqa: E402
from vnlegalagent.infrastructure.llm import build_llm_client, build_rate_limiter  # noqa: E402
from vnlegalagent.infrastructure.postgres import PostgresStore, create_pool  # noqa: E402
from vnlegalagent.infrastructure.qdrant import QdrantStore  # noqa: E402

DATASET = Path(os.environ.get("E2E_DATASET") or REPO_ROOT / "dataset" / "e2e" / "e2e_240.jsonl")
MODE = os.environ.get("RAG_MODE", "bm25")
RESULT_DIR = {"bm25": "bm25", "dense": "naive_rag", "hybrid": "hybrid_rag"}[MODE]
BASE = REPO_ROOT / "results" / RESULT_DIR
TOP_K = int(os.environ.get("RAG_TOP_K", "20"))
CHUNK_CHARS = 3000  # cắt mỗi đoạn trong prompt (đoạn dài hiếm)


class Citation(BaseModel):
    chunk_id: str | None = Field(
        default=None, description="chunk_id của đoạn đã dùng, lấy từ ngữ cảnh"
    )
    so_ky_hieu: str | None = Field(default=None, description="Số hiệu văn bản")
    provision: str | None = Field(default=None, description="Điều/khoản/điểm")


class DocValidity(BaseModel):
    doc_id: str = Field(description="doc_id của văn bản (lấy từ mục Thông tin các văn bản)")
    status: str = Field(description=f"Một trong: {VALIDITY}")


class RagAnswer(BaseModel):
    answer: str = Field(description="Câu trả lời bằng tiếng Việt")
    citations: list[Citation] = Field(default_factory=list)

    @field_validator("citations", mode="before")
    @classmethod
    def _coerce_citations(cls, v: Any) -> Any:
        return coerce_citations(v, chunk_ids=True)

    document_validity: list[DocValidity] = Field(
        default_factory=list,
        description="Hiệu lực tại ngày hiệu lực đã cho của từng văn bản được dẫn",
    )

    @field_validator("document_validity", mode="before")
    @classmethod
    def _coerce_validity(cls, v: Any) -> Any:
        return coerce_validity(v)


PROMPT = """Bạn là trợ lý pháp luật Việt Nam. Trả lời câu hỏi CHỈ dựa trên các đoạn văn bản bên dưới; không dùng kiến thức bên ngoài.
Hiệu lực pháp luật xét tại ngày: {as_of}.

Yêu cầu:
- answer: trả lời ngắn gọn, chính xác. Nếu các đoạn không đủ căn cứ thì nói rõ không tìm thấy, không bịa.
- citations: các đoạn bạn đã dùng (chunk_id lấy đúng từ ngữ cảnh, kèm số hiệu và điều/khoản).
- document_validity: với mỗi văn bản được dẫn, tình trạng hiệu lực tại ngày trên ({validity}); doc_id lấy từ mục Thông tin các văn bản.

Thông tin các văn bản (từ cơ sở dữ liệu; "tình trạng hiện tại" là trạng thái đến thời điểm cập nhật dữ liệu, không nhất thiết là tại ngày xét):
{doc_info}

Ngữ cảnh ({n} đoạn, xếp theo độ liên quan):
{context}

Câu hỏi: {question}"""


def render_doc_info(chunks: list[dict[str, Any]]) -> str:
    """Mỗi văn bản (không trùng) một dòng: doc_id, số hiệu, ngày ban hành, ngày có hiệu lực, ngày hết hiệu lực, tình trạng hiện tại."""
    seen: dict[str, str] = {}
    for c in chunks:
        if c["doc_id"] not in seen:
            seen[c["doc_id"]] = (
                f"- doc_id={c['doc_id']} | {c['so_ky_hieu'] or ''} | ban hành {c['ngay_ban_hanh'] or 'chưa rõ'}; "
                f"có hiệu lực từ {c['ngay_co_hieu_luc'] or 'chưa rõ'}; hết hiệu lực từ {c['ngay_het_hieu_luc'] or 'không có'}; "
                f"tình trạng hiện tại: {c['tinh_trang_hieu_luc'] or 'chưa rõ'}")  # fmt: skip
    return "\n".join(seen.values()) or "không có"


def render_context(chunks: list[dict[str, Any]]) -> str:
    parts = []
    for c in chunks:
        text = c["text"] if len(c["text"]) <= CHUNK_CHARS else c["text"][:CHUNK_CHARS] + "…"
        head = f"[chunk_id={c['chunk_id']}] {c['so_ky_hieu'] or ''} | {c['title'] or ''} | {c['hierarchy_path']}"
        parts.append(f"{head}\n{text}")
    return "\n\n".join(parts)


class Retriever:
    def __init__(
        self,
        pg: PostgresStore,
        qdrant: QdrantStore,
        embedder: Any | None,
        lexical: Bm25LexicalStore,
    ) -> None:
        self.pg, self.qdrant, self.embedder, self.lexical = pg, qdrant, embedder, lexical
        # Cùng cấu hình đã chốt với e2e (RRF 1:1, k=20, depth 200, kênh BM25 có tên văn bản), chỉ tắt rerank.
        self.hybrid_cfg = dataclasses.replace(
            HybridConfig(use_rerank=False),
            candidate_depth=max(HybridConfig().candidate_depth, TOP_K),
        )

    async def search(self, query: str) -> list[Any]:
        if MODE == "bm25":
            return (await self.lexical.search(query, top_k=TOP_K)).matches
        if MODE == "dense":
            (vector,) = await self.embedder.embed([query])
            return await self.qdrant.dense_search(vector, doc_ids=None, limit=TOP_K)
        res = await hybrid_search(
            SemanticRetrievalRequest(query=query, top_k=TOP_K), embedder=self.embedder, store=self.qdrant,
            documents=self.pg, reranker=None, config=self.hybrid_cfg, lexical=self.lexical,
        )  # fmt: skip
        return res.candidates.matches

    async def hydrate(self, matches: list[Any]) -> list[dict[str, Any]]:
        if not matches:
            return []
        chunks = {
            c.chunk_id: c for c in await self.pg.get_chunks_by_ids([m.chunk_id for m in matches])
        }
        docs = {
            d.id: d for d in await self.pg.get_documents_by_ids(list({m.doc_id for m in matches}))
        }
        out = []
        for m in matches:
            c, d = chunks.get(m.chunk_id), docs.get(m.doc_id)
            if c is None:
                continue
            out.append({"rank": m.rank, "score": round(m.score, 4), "chunk_id": m.chunk_id, "doc_id": m.doc_id,
                        "so_ky_hieu": d.so_ky_hieu if d else None, "title": d.title if d else None,
                        "chunk_type": c.chunk_type, "hierarchy_path": c.hierarchy_path, "text": c.content_text,
                        "ngay_ban_hanh": str(d.ngay_ban_hanh) if d and d.ngay_ban_hanh else None,
                        "ngay_co_hieu_luc": str(d.ngay_co_hieu_luc) if d and d.ngay_co_hieu_luc else None,
                        "ngay_het_hieu_luc": str(d.ngay_het_hieu_luc) if d and d.ngay_het_hieu_luc else None,
                        "tinh_trang_hieu_luc": str(d.tinh_trang_hieu_luc) if d and d.tinh_trang_hieu_luc else None})  # fmt: skip
        return out


async def run_case(
    case: dict[str, Any], settings: Settings, limiter: Any, retr: Retriever, out_root: Path, log
) -> dict[str, Any]:
    cdir = out_root / case["case_id"]
    cdir.mkdir(parents=True, exist_ok=True)
    llm = build_llm_client(settings, limiter)
    write(
        cdir / "00_input.json",
        {"question": case["question"], "as_of_date": case["as_of_date"], "case": case},
    )
    status, failure, out, chunks = "succeeded", None, None, []
    t0 = time.perf_counter()
    try:
        t1 = time.perf_counter()
        matches = await retr.search(case["question"])
        chunks = await retr.hydrate(matches)
        write(cdir / "01_retrieval.json", {"stage": "retrieval", "mode": MODE, "top_k": TOP_K,
              "duration_ms": round((time.perf_counter() - t1) * 1000), "query": case["question"],
              "results": [{k: v for k, v in c.items() if k != "text"} for c in chunks]})  # fmt: skip
        prompt = PROMPT.format(as_of=case["as_of_date"], validity=VALIDITY, doc_info=render_doc_info(chunks),
                               n=len(chunks), context=render_context(chunks), question=case["question"])  # fmt: skip
        t2 = time.perf_counter()
        out = await llm.generate_structured(prompt, RagAnswer)
        write(cdir / "02_llm_answer.json", {"stage": "llm_answer", "duration_ms": round((time.perf_counter() - t2) * 1000),
              "prompt": prompt, "output": out.model_dump(mode="json")})  # fmt: skip
    except Exception as exc:
        status, failure = "error", f"{type(exc).__name__}: {exc}"
        write(
            cdir / "02_llm_answer.json",
            {"stage": "llm_answer", "status": "error", "error": traceback.format_exc()},
        )
        log(f"  LỖI: {failure}")
    if status == "succeeded" and not (out and out.answer.strip()):
        status, failure = "failed", "không tạo được câu trả lời"
    ms = round((time.perf_counter() - t0) * 1000)
    ref_ids = {c["chunk_id"] for c in case["contexts"]}
    ranks = [c["rank"] for c in chunks if c["chunk_id"] in ref_ids]
    final = {
        "case_id": case["case_id"], "status": status, "failure": failure, "duration_ms": ms,
        "question": case["question"], "as_of_date": case["as_of_date"],
        "domain": case["domain"], "difficulty": case["difficulty"], "category": case["category"],
        "root_doc_ids": case["root_doc_ids"], "expected_validity": case["expected_validity"],
        "required_evidence_groups": case["required_evidence_groups"], "ground_truth": case["ground_truth"],
        "answer": out.answer if out else None,
        "citations": [c.model_dump() for c in out.citations] if out else [],
        "validity_claimed": [v.model_dump() for v in out.document_validity] if out else [],
        "retrieved_contexts": [{k: c[k] for k in ("rank", "chunk_id", "doc_id", "chunk_type", "hierarchy_path", "text")}
                               for c in chunks],
        "reference_contexts": case["contexts"],
        "reference_chunk_ids_retrieved": [c["chunk_id"] for c in case["contexts"] if c["chunk_id"] in {x["chunk_id"] for x in chunks}],
        "first_ref_rank": min(ranks) if ranks else None,
        "llm_usage": llm.usage().model_dump(),
    }  # fmt: skip
    write(cdir / "final.json", final)
    return final


async def main() -> None:
    settings = Settings()
    p = Path(
        settings.embedding_model_dir or "data/models/bge-m3-smoke"
    )  # .env ghi đường dẫn tương đối
    settings.embedding_model_dir = p if p.is_absolute() else REPO_ROOT / p
    out_root, resumed = pick_run_dir(model_root(BASE, settings))
    out_root.mkdir(parents=True, exist_ok=True)
    log_path = out_root / "run.log"
    if not resumed:
        log_path.write_text("", encoding="utf-8")
    log = log_factory(log_path)
    config = {
        "system": RESULT_DIR, "retrieval": MODE, "top_k": TOP_K, "rerank": False, "doc_metadata_in_prompt": True,
        "hybrid": {**dataclasses.asdict(HybridConfig(use_rerank=False)),
                   "lexical_channel": "bm25_title (Bm25LexicalStore)"},  # tham số RRF thực tế (chế độ hybrid)
        "llm_provider": "nvidia", "llm_model": settings.llm_model,
        "reasoning_effort": settings.llm_reasoning_effort,
        "embedding_version": settings.embedding_version if MODE != "bm25" else None,
        "qdrant_collection": settings.qdrant_collection, "dataset": DATASET.name,
        "started": datetime.now().isoformat(timespec="seconds"),
    }  # fmt: skip
    write(out_root / "config.json", config)
    log(f"{'CHẠY TIẾP' if resumed else 'CHẠY MỚI'} -> {out_root}")
    log(f"cấu hình: {json.dumps(config, ensure_ascii=False)}")

    cases = load_e2e_cases(DATASET)
    if settings.test_limit:
        cases = cases[: settings.test_limit]
    limiter = build_rate_limiter(settings.limits, settings)
    pool = await create_pool(settings.postgres_dsn)
    qclient = AsyncQdrantClient(url=settings.qdrant_url, check_compatibility=False)
    embedder = OnnxEmbedder(settings.embedding_model_dir) if MODE != "bm25" else None
    bm25_dir = Path(settings.bm25_index_dir or "data/bm25")
    lexical = Bm25LexicalStore(str(bm25_dir if bm25_dir.is_absolute() else REPO_ROOT / bm25_dir))
    if not lexical.available():
        raise SystemExit(f"Chưa có chỉ mục BM25 ở {bm25_dir}: chạy `python scripts/load_all.py`")
    retr = Retriever(
        PostgresStore(pool),
        QdrantStore(qclient, collection=settings.qdrant_collection),
        embedder,
        lexical,
    )
    sem = asyncio.Semaphore(settings.e2e_concurrency)

    async def one(case: dict[str, Any]) -> dict[str, Any]:
        fp = out_root / case["case_id"] / "final.json"
        if resumed and fp.exists():
            prev = json.loads(fp.read_text(encoding="utf-8"))
            if prev.get("status") != "error":
                log(f"câu {case['case_id']}: đã có kết quả, bỏ qua")
                return prev
        async with sem:
            clog = (
                log
                if settings.e2e_concurrency == 1
                else (lambda m, cid=case["case_id"]: log(f"[{cid}] {m}"))
            )
            clog(f"câu {case['case_id']}: {case['question']}")
            rec = await run_case(case, settings, limiter, retr, out_root, clog)
            clog(
                f"  -> {rec['status']} ({rec['duration_ms']}ms, ref rank {rec['first_ref_rank']}); trả lời: {rec['answer']}"
            )
            return rec

    try:
        log(f"chạy {len(cases)} câu, song song {settings.e2e_concurrency}")
        records = list(await asyncio.gather(*(one(c) for c in cases)))
    finally:
        await qclient.close()
        await pool.close()
    (out_root / "records.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in records),
        encoding="utf-8",
    )
    if not any(r["status"] == "error" for r in records):
        (out_root / COMPLETE_MARK).write_text(
            datetime.now().isoformat(timespec="seconds"), encoding="utf-8"
        )
    log(f"xong {len(records)} câu; kết quả: {out_root}")


if __name__ == "__main__":
    asyncio.run(main())
