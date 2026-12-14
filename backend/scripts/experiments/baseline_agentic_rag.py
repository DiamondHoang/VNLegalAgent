"""Baseline: Agentic RAG (SQL + vector), không đồ thị quan hệ, không planner/evidence/temporal.

LLM tự gọi công cụ trên kho dữ liệu của hệ thống, tối đa MAX_STEPS bước:
  sql_query        Postgres chỉ-đọc (documents, document_chunks)
  semantic_search  Qdrant dense (bge-m3, EMBEDDING_VERSION trong .env)
  keyword_search   BM25 store (bm25_title: tên văn bản + nguyên văn)
Không có (trừ get_relationships khi AGENTIC_GRAPH=1): Neo4j (quan hệ sửa đổi/bãi bỏ), Query Planning, Evidence Agent, Temporal Engine, rerank.

Biến thể có đồ thị: AGENTIC_GRAPH=1 thêm công cụ get_relationships (Neo4j, cùng hàm/độ sâu với hệ thống),
kết quả vào results/agentic_rag_graph/ (mặc định tắt: results/agentic_rag/).

Chạy:  cd backend && .venv/Scripts/python.exe -X utf8 scripts/experiments/baseline_agentic_rag.py
Cấu hình từ `.env` như run_e2e.py (LLM, TEST_LIMIT, E2E_CONCURRENCY, E2E_DATASET, POSTGRES_*, QDRANT_*, EMBEDDING_*).
Tùy chọn môi trường: AGENTIC_MAX_STEPS (mặc định 8), AGENTIC_GRAPH (0/1, mặc định 0).

Kết quả: results/agentic_rag/<model>/run_N/  (resume giống run_e2e: run dở chạy tiếp, đủ thì mở run_{N+1})
  config.json, run.log, records.jsonl, .complete
  <case_id>/00_input.json, 01_agent_steps.json (từng bước: công cụ, tham số, kết quả, thời gian), final.json
`final.json` cùng khóa với run_e2e; `retrieved_contexts` = mọi chunk agent đã đọc (theo thứ tự xuất hiện),
`first_search_chunk_ids` = thứ hạng của lần tìm kiếm vector/từ khóa đầu tiên (để tính MRR một phần).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

BACKEND = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND / "scripts" / "agents"))
sys.path.insert(0, str(BACKEND / "scripts" / "experiments"))

from _baseline_common import coerce_citations, log_factory, write  # noqa: E402
from _baseline_validity import evaluate_validity  # noqa: E402
from _common import COMPLETE_MARK, model_root, pick_run_dir  # noqa: E402
from neo4j import AsyncGraphDatabase  # noqa: E402
from pydantic import BaseModel, Field, field_validator  # noqa: E402
from qdrant_client import AsyncQdrantClient  # noqa: E402

from vnlegalagent.agents.legal_relationship_retrieval import retrieve_relationships  # noqa: E402
from vnlegalagent.config import REPO_ROOT, Settings  # noqa: E402
from vnlegalagent.contracts.agents import RelationshipRetrievalRequest, RelationshipTree  # noqa: E402
from vnlegalagent.contracts.relationships import LEGAL_EFFECT_RELATIONSHIPS  # noqa: E402
from vnlegalagent.datasets.e2e import load_e2e_cases  # noqa: E402
from vnlegalagent.infrastructure.embedding import OnnxEmbedder  # noqa: E402
from vnlegalagent.infrastructure.lexical import Bm25LexicalStore  # noqa: E402
from vnlegalagent.infrastructure.llm import build_llm_client, build_rate_limiter  # noqa: E402
from vnlegalagent.infrastructure.neo4j import Neo4jStore  # noqa: E402
from vnlegalagent.infrastructure.postgres import PostgresStore, create_pool  # noqa: E402
from vnlegalagent.infrastructure.qdrant import QdrantStore  # noqa: E402

DATASET = Path(os.environ.get("E2E_DATASET") or REPO_ROOT / "dataset" / "e2e" / "e2e_240.jsonl")
GRAPH = os.environ.get("AGENTIC_GRAPH", "0") == "1"
BASE = (
    REPO_ROOT / "results" / ("agentic_rag_graph" if GRAPH else "agentic_rag")
)  # results/<hệ thống>/<model>/run_N
MAX_STEPS = int(os.environ.get("AGENTIC_MAX_STEPS", "8"))
SEARCH_LIMIT = 10  # chunk mỗi lần tìm kiếm
SQL_ROWS = 20  # dòng tối đa mỗi lần SQL
CELL_CHARS = 1500  # cắt mỗi ô văn bản trả về cho LLM
OBS_CHARS = 9000  # cắt tổng kết quả mỗi bước đưa vào prompt
SQL_TIMEOUT_MS = 15000
SELECT_ONLY = re.compile(r"^\s*(select|with)\b", re.I)


SQL_HINT = (
    "[Gợi ý schema] documents(id, title, so_ky_hieu, ngay_ban_hanh DATE, loai_van_ban, ngay_co_hieu_luc DATE, ngay_het_hieu_luc DATE, "
    "nganh, linh_vuc, co_quan_ban_hanh, pham_vi, tinh_trang_hieu_luc, has_relationship); "
    "document_chunks(chunk_id, doc_id, chunk_type, hierarchy_path JSONB, content_text). Nội dung đoạn luật nằm ở "
    "document_chunks.content_text (nối: document_chunks c JOIN documents d ON c.doc_id = d.id); documents không có content_text. "
    "ILIKE chỉ dùng cho cột văn bản (cột ngày/jsonb phải ép ::text). Chỉ một câu SELECT, không có dấu ; ở cuối."
)


# ----------------------------------------------------------------------------- schema đầu ra của LLM
class Citation(BaseModel):
    chunk_id: str | None = Field(default=None, description="chunk_id đã đọc trong kết quả công cụ")
    so_ky_hieu: str | None = Field(
        default=None, description="Số hiệu văn bản, ví dụ 293/2025/NĐ-CP"
    )
    provision: str | None = Field(
        default=None, description="Điều/khoản/điểm, ví dụ 'điểm b khoản 3 Điều 3'"
    )


class AgentStep(BaseModel):
    action: Literal["sql_query", "semantic_search", "keyword_search", "get_relationships", "final"]
    reasoning: str = Field(default="", description="Một hai câu: vì sao chọn bước này")
    sql: str | None = Field(default=None, description="action=sql_query: câu SELECT")
    query: str | None = Field(
        default=None, description="action=semantic_search|keyword_search: nội dung tìm"
    )
    doc_ids: list[str] | None = Field(
        default=None,
        description="Lọc theo doc_id (tùy chọn) cho hai công cụ tìm kiếm; bắt buộc với get_relationships",
    )
    answer: str | None = Field(default=None, description="action=final: câu trả lời tiếng Việt")
    citations: list[Citation] = Field(default_factory=list, description="action=final")

    @field_validator("citations", mode="before")
    @classmethod
    def _coerce_citations(cls, v: Any) -> Any:
        return coerce_citations(v, chunk_ids=True)


SYSTEM = """Bạn là trợ lý pháp luật Việt Nam. Trả lời câu hỏi CHỈ dựa trên nội dung đọc được từ kho dữ liệu qua công cụ; không dùng kiến thức bên ngoài.
Hiệu lực pháp luật xét tại ngày: {as_of}.

Kho dữ liệu:
- Postgres, bảng documents(id, title, so_ky_hieu, ngay_ban_hanh, loai_van_ban, ngay_co_hieu_luc, ngay_het_hieu_luc,
  nganh, linh_vuc, co_quan_ban_hanh, pham_vi, tinh_trang_hieu_luc, has_relationship)
  và document_chunks(chunk_id, doc_id, chunk_type, hierarchy_path jsonb, content_text). chunk_type: điều/khoản/điểm...
- Qdrant: chunk văn bản, tìm theo ngữ nghĩa (dense) hoặc từ khóa (BM25).

Công cụ (mỗi bước dùng đúng một):
- sql_query: chỉ SELECT/WITH, ví dụ tìm văn bản theo so_ky_hieu/title (ILIKE) hoặc đọc chunk của một doc_id. Tối đa {sql_rows} dòng/lần.
- semantic_search: query = câu mô tả nội dung; doc_ids tùy chọn để giới hạn văn bản. Trả {limit} chunk.
- keyword_search: query = từ khóa/cụm từ chính xác; doc_ids tùy chọn. Trả {limit} chunk.
{graph_tool}- final: khi đã đủ bằng chứng (hoặc hết bước). Trả answer, citations (chunk_id đã đọc). Nếu không tìm thấy căn cứ thì nói rõ không tìm thấy, không bịa.

Lưu ý: văn bản có thể đã bị sửa đổi/bãi bỏ/thay thế; hãy kiểm tra nội dung đọc được và cột tình trạng hiệu lực.{graph_note}
Tối đa {max_steps} bước; ở bước cuối bắt buộc action=final."""


GRAPH_TOOL = """- get_relationships: chỉ gọi SAU KHI đã tìm thấy văn bản (có doc_id) bằng các công cụ trên. doc_ids = văn bản cần kiểm tra
  (bỏ trống thì dùng các văn bản đã gặp ở các bước trước). Trả cây các văn bản sửa đổi/bổ sung/thay thế/bãi bỏ/đình chỉ/tạm ngừng
  tác động lên chúng (document_id, so_ky_hieu, relationship, ngày hiệu lực). Chỉ cho biết văn bản nào tác động; muốn biết nội dung
  thay đổi thì đọc chunk của văn bản tác động bằng sql_query/semantic_search/keyword_search.
"""
GRAPH_NOTE = (
    "\nVới câu hỏi về điều khoản hiện hành: sau khi đã tìm được văn bản gốc, hãy gọi get_relationships cho văn bản đó để biết "
    "nó có bị sửa đổi/bãi bỏ trước ngày xét hay không."
)


# ----------------------------------------------------------------------------- công cụ
def clip(value: Any) -> Any:
    if isinstance(value, (int, float, bool, type(None))):
        return value
    text = (
        json.dumps(value, ensure_ascii=False, default=str)
        if isinstance(value, (dict, list))
        else str(value)
    )
    return text if len(text) <= CELL_CHARS else text[:CELL_CHARS] + "…"


class Tools:
    def __init__(self, pool: Any, pg: PostgresStore, qdrant: QdrantStore, embedder: Any,
                 graph: Neo4jStore | None = None, max_depth: int = 3,
                 lexical: Bm25LexicalStore | None = None) -> None:  # fmt: skip
        self.pool, self.pg, self.qdrant, self.embedder = pool, pg, qdrant, embedder
        self.lexical = lexical  # BM25 store (bm25_title)
        self.graph, self.max_depth = graph, max_depth

    async def get_relationships(
        self, doc_ids: list[str] | None
    ) -> tuple[list[dict[str, Any]], list[RelationshipTree]]:
        if self.graph is None:
            raise ValueError("công cụ get_relationships không có trong cấu hình này")
        if not doc_ids:
            raise ValueError("chưa có doc_id nào: hãy tìm văn bản trước bằng sql_query/semantic_search/keyword_search, "
                             "rồi gọi get_relationships với doc_id của văn bản tìm được")  # fmt: skip
        res = await retrieve_relationships(
            RelationshipRetrievalRequest(document_ids=doc_ids[:10], relationship_types=list(LEGAL_EFFECT_RELATIONSHIPS),
                                         max_depth=self.max_depth),
            self.graph, max_depth_limit=self.max_depth, full_traversal=True,
        )  # fmt: skip

        def node(n: Any) -> dict[str, Any]:
            m = n.metadata
            return {"document_id": n.document_id, "so_ky_hieu": m.so_ky_hieu if m else None,
                    "relationship": str(n.relationship), "direction": n.direction,
                    "ngay_co_hieu_luc": m.ngay_co_hieu_luc if m else None,
                    "tinh_trang_hieu_luc": m.tinh_trang_hieu_luc if m else None,
                    "affected_by": [node(c) for c in n.affected_by]}  # fmt: skip

        trees = [{"document_id": t.document_id, "so_ky_hieu": t.metadata.so_ky_hieu if t.metadata else None,
                  "affected_by": [node(n) for n in t.affected_by]} for t in res.relationships.documents]  # fmt: skip
        return trees, res.relationships.documents

    async def sql_query(self, sql: str | None) -> tuple[list[dict[str, Any]], list[str]]:
        text = (sql or "").strip().rstrip(";")
        if not SELECT_ONLY.match(text) or ";" in text:
            raise ValueError("chỉ cho phép một câu SELECT/WITH")
        wrapped = f"SELECT * FROM ({text}) AS q LIMIT {SQL_ROWS}"
        try:
            async with self.pool.acquire() as conn, conn.transaction(readonly=True):
                await conn.execute(f"SET LOCAL statement_timeout = {SQL_TIMEOUT_MS}")
                rows = [dict(r) for r in await conn.fetch(wrapped)]
        except (
            Exception
        ) as exc:  # trả lỗi kèm gợi ý schema để agent tự sửa nhanh (không đổi prompt chính)
            raise ValueError(f"{type(exc).__name__}: {exc} {SQL_HINT}") from exc
        seen = [str(r["chunk_id"]) for r in rows if r.get("chunk_id")]
        return [{k: clip(v) for k, v in r.items()} for r in rows], seen

    async def _hydrate(self, matches: list[Any]) -> list[dict[str, Any]]:
        chunks = {
            c.chunk_id: c for c in await self.pg.get_chunks_by_ids([m.chunk_id for m in matches])
        }
        docs = {
            d.id: d for d in await self.pg.get_documents_by_ids(list({m.doc_id for m in matches}))
        }
        out = []
        for m in matches:
            c, d = chunks.get(m.chunk_id), docs.get(m.doc_id)
            out.append(
                {
                    "rank": m.rank,
                    "score": round(m.score, 4),
                    "chunk_id": m.chunk_id,
                    "doc_id": m.doc_id,
                    "so_ky_hieu": d.so_ky_hieu if d else None,
                    "title": clip(d.title) if d and d.title else None,
                    "tinh_trang_hieu_luc": d.tinh_trang_hieu_luc if d else None,
                    "chunk_type": c.chunk_type if c else None,
                    "hierarchy_path": clip(c.hierarchy_path) if c else None,
                    "text": clip(c.content_text) if c else None,
                }
            )
        return out

    async def semantic_search(self, query: str | None, doc_ids: list[str] | None):
        (vector,) = await self.embedder.embed([query or ""])
        matches = await self.qdrant.dense_search(
            vector, doc_ids=doc_ids or None, limit=SEARCH_LIMIT
        )
        return await self._hydrate(matches), [m.chunk_id for m in matches]

    async def keyword_search(self, query: str | None, doc_ids: list[str] | None):
        matches = (
            await self.lexical.search(query or "", doc_ids=doc_ids or None, top_k=SEARCH_LIMIT)
        ).matches
        return await self._hydrate(matches), [m.chunk_id for m in matches]


def render_history(steps: list[dict[str, Any]]) -> str:
    if not steps:
        return "(chưa có bước nào)"
    parts = []
    for s in steps:
        args = {k: v for k, v in s["args"].items() if v}
        obs = json.dumps(s["observation"], ensure_ascii=False, default=str)
        if len(obs) > OBS_CHARS:
            obs = obs[:OBS_CHARS] + "…(đã cắt)"
        parts.append(
            f"[Bước {s['step']}] {s['action']} {json.dumps(args, ensure_ascii=False)}\nKết quả: {obs}"
        )
    return "\n\n".join(parts)


# ----------------------------------------------------------------------------- một câu
async def run_case(
    case: dict[str, Any], settings: Settings, limiter: Any, tools: Tools, out_root: Path, log
) -> dict[str, Any]:
    cdir = out_root / case["case_id"]
    cdir.mkdir(parents=True, exist_ok=True)
    llm = build_llm_client(settings, limiter)
    write(
        cdir / "00_input.json",
        {"question": case["question"], "as_of_date": case["as_of_date"], "case": case},
    )
    system = SYSTEM.format(as_of=case["as_of_date"], sql_rows=SQL_ROWS, limit=SEARCH_LIMIT,
                           max_steps=MAX_STEPS,
                           graph_tool=GRAPH_TOOL if GRAPH else "", graph_note=GRAPH_NOTE if GRAPH else "")  # fmt: skip
    steps: list[dict[str, Any]] = []
    seen: dict[str, None] = {}  # chunk_id theo thứ tự xuất hiện
    trees: dict[str, RelationshipTree] = {}
    seen_docs: dict[str, None] = {}  # doc_id theo thứ tự xuất hiện (mặc định cho get_relationships)
    first_search: list[str] | None = None
    final_step: AgentStep | None = None
    status, failure, t0 = "succeeded", None, time.perf_counter()
    try:
        for n in range(1, MAX_STEPS + 1):
            last = n == MAX_STEPS
            prompt = (f"{system}\n\nCâu hỏi: {case['question']}\n\nLịch sử các bước:\n{render_history(steps)}\n\n"
                      f"Bước {n}/{MAX_STEPS}. {'BẮT BUỘC action=final.' if last else 'Chọn bước tiếp theo.'}")  # fmt: skip
            t1 = time.perf_counter()
            step = await llm.generate_structured(prompt, AgentStep)
            llm_ms = round((time.perf_counter() - t1) * 1000)
            if last and step.action != "final":
                step = step.model_copy(update={"action": "final"})
            if step.action == "final" and not (step.answer or "").strip():
                # model nhỏ đôi khi bỏ trống answer ở bước final (lý do nằm trong reasoning): hỏi lại tối đa 2 lần
                for _ in range(2):
                    step = await llm.generate_structured(
                        prompt + "\n\nLưu ý: action=final BẮT BUỘC có trường answer không rỗng "
                        "(nếu không tìm thấy căn cứ thì nói rõ điều đó trong answer).", AgentStep)  # fmt: skip
                    if last and step.action != "final":
                        step = step.model_copy(update={"action": "final"})
                    if step.action != "final" or (step.answer or "").strip():
                        break
            if step.action == "final":
                final_step = step
                steps.append({"step": n, "action": "final", "args": {}, "observation": None, "llm_ms": llm_ms,
                              "reasoning": step.reasoning, **({"prompt": prompt} if n == 1 else {})})  # fmt: skip
                break
            t2, error, args_used = time.perf_counter(), None, {}
            try:
                if step.action == "sql_query":
                    observation, ids = await tools.sql_query(step.sql)
                elif step.action == "get_relationships":
                    # agent bỏ trống doc_ids: dùng tối đa 5 văn bản đã gặp ở các bước trước (theo thứ tự xuất hiện)
                    used = step.doc_ids or list(seen_docs)[:5]
                    observation, fetched = await tools.get_relationships(used)
                    trees.update((tree.document_id, tree) for tree in fetched)
                    ids = []
                    args_used = {"doc_ids_used": used, "doc_ids_defaulted": not step.doc_ids}
                elif step.action == "semantic_search":
                    observation, ids = await tools.semantic_search(step.query, step.doc_ids)
                else:
                    observation, ids = await tools.keyword_search(step.query, step.doc_ids)
                if step.action != "sql_query" and first_search is None:
                    first_search = ids
                seen.update(dict.fromkeys(ids))
                if (
                    step.action != "get_relationships"
                ):  # ghi nhớ văn bản đã gặp (kết quả tìm kiếm hoặc dòng SQL)
                    for row in observation:
                        doc = row.get("doc_id") or row.get("id")
                        if doc:
                            seen_docs.setdefault(str(doc), None)
            except Exception as exc:  # lỗi công cụ (SQL sai...) đưa lại cho LLM tự sửa
                observation, error = (
                    {"error": f"{type(exc).__name__}: {exc}"},
                    f"{type(exc).__name__}: {exc}",
                )
            steps.append({"step": n, "action": step.action, "reasoning": step.reasoning, "llm_ms": llm_ms,
                          "tool_ms": round((time.perf_counter() - t2) * 1000), "error": error,
                          "args": {"sql": step.sql, "query": step.query, "doc_ids": step.doc_ids, **args_used},
                          "observation": observation, **({"prompt": prompt} if n == 1 else {})})  # fmt: skip
            log(f"  bước {n}: {step.action} {'LỖI ' + error if error else ''}")
    except Exception as exc:
        status, failure = "error", f"{type(exc).__name__}: {exc}"
        log(f"  LỖI: {failure}")
        steps.append({"step": len(steps) + 1, "action": "error", "error": traceback.format_exc()})
    write(cdir / "01_agent_steps.json", steps)

    chunks = {c.chunk_id: c for c in await tools.pg.get_chunks_by_ids(list(seen))} if seen else {}
    retrieved = [{"chunk_id": cid, "doc_id": c.doc_id, "chunk_type": c.chunk_type,
                  "hierarchy_path": c.hierarchy_path, "text": c.content_text}
                 for cid in seen if (c := chunks.get(cid))]  # fmt: skip
    # Resolve only observed documents, including SQL rows that returned chunk IDs.
    doc_ids = dict.fromkeys([*seen_docs, *(c.doc_id for c in chunks.values())])
    validity_result = {}
    if status == "succeeded":
        try:
            docs = await tools.pg.get_documents_by_ids(list(doc_ids)) if doc_ids else []
            validity_result = evaluate_validity(
                cdir, case["as_of_date"], docs, list(trees.values())
            )
        except Exception as exc:
            status, failure = "error", f"Temporal validity: {exc}"
    ms = round((time.perf_counter() - t0) * 1000)
    if status == "succeeded" and (final_step is None or not final_step.answer):
        status, failure = "failed", "không tạo được câu trả lời"
    final = {
        "case_id": case["case_id"], "status": status, "failure": failure, "duration_ms": ms,
        "question": case["question"], "as_of_date": case["as_of_date"],
        "domain": case["domain"], "difficulty": case["difficulty"], "category": case["category"],
        "root_doc_ids": case["root_doc_ids"], "expected_validity": case["expected_validity"],
        "required_evidence_groups": case["required_evidence_groups"], "ground_truth": case["ground_truth"],
        "answer": final_step.answer if final_step else None,
        "citations": [c.model_dump() for c in final_step.citations] if final_step else [],
        "validity_result": validity_result,
        "retrieved_contexts": retrieved, "reference_contexts": case["contexts"],
        "reference_chunk_ids_retrieved": [c["chunk_id"] for c in case["contexts"] if c["chunk_id"] in seen],
        "first_search_chunk_ids": first_search or [],
        "n_steps": len(steps), "tool_calls": [s["action"] for s in steps if s["action"] not in ("final", "error")],
        "llm_usage": llm.usage().model_dump(),
    }  # fmt: skip
    write(cdir / "final.json", final)
    return final


async def main() -> None:
    settings = Settings()
    for attr, default in (
        ("embedding_model_dir", "data/models/bge-m3-smoke"),
    ):  # .env ghi đường dẫn tương đối
        p = Path(getattr(settings, attr) or default)
        setattr(settings, attr, p if p.is_absolute() else REPO_ROOT / p)
    out_root, resumed = pick_run_dir(model_root(BASE, settings))
    out_root.mkdir(parents=True, exist_ok=True)
    log_path = out_root / "run.log"
    if not resumed:
        log_path.write_text("", encoding="utf-8")
    log = log_factory(log_path)
    config = {
        "system": "agentic_rag_graph" if GRAPH else "agentic_rag",
        "tools": ["sql_query", "semantic_search", "keyword_search", *(["get_relationships"] if GRAPH else [])],
        "relationship_max_depth": settings.legal_relationship_retrieval_max_depth if GRAPH else None,
        "max_steps": MAX_STEPS, "search_limit": SEARCH_LIMIT, "sql_rows": SQL_ROWS,
        "llm_provider": "nvidia", "llm_model": settings.llm_model,
        "reasoning_effort": settings.llm_reasoning_effort, "embedding_version": settings.embedding_version,
        "qdrant_collection": settings.qdrant_collection, "rerank": False, "relationship_graph": GRAPH,
        "dataset": DATASET.name, "started": datetime.now().isoformat(timespec="seconds"),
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
    driver = graph = None
    if GRAPH:
        driver = AsyncGraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_user, settings.neo4j_password.get_secret_value()),
        )
        graph = Neo4jStore(driver)
    bm25_dir = Path(settings.bm25_index_dir or "data/bm25")
    lexical = Bm25LexicalStore(str(bm25_dir if bm25_dir.is_absolute() else REPO_ROOT / bm25_dir))
    if not lexical.available():
        raise SystemExit(f"Chưa có chỉ mục BM25 ở {bm25_dir}: chạy `python scripts/load_all.py`")
    tools = Tools(pool, PostgresStore(pool), QdrantStore(qclient, collection=settings.qdrant_collection),
                  OnnxEmbedder(settings.embedding_model_dir), graph, settings.legal_relationship_retrieval_max_depth,
                  lexical)  # fmt: skip
    sem = asyncio.Semaphore(settings.e2e_concurrency)

    async def one(case: dict[str, Any]) -> dict[str, Any]:
        fp = out_root / case["case_id"] / "final.json"
        if resumed and fp.exists():
            prev = json.loads(fp.read_text(encoding="utf-8"))
            if prev.get("status") != "error" and "validity_result" in prev:
                log(f"câu {case['case_id']}: đã có kết quả, bỏ qua")
                return prev
        async with sem:
            clog = (
                log
                if settings.e2e_concurrency == 1
                else (lambda m, cid=case["case_id"]: log(f"[{cid}] {m}"))
            )
            clog(f"câu {case['case_id']}: {case['question']}")
            rec = await run_case(case, settings, limiter, tools, out_root, clog)
            clog(
                f"  -> {rec['status']} ({rec['duration_ms']}ms, {rec['n_steps']} bước); trả lời: {rec['answer']}"
            )
            return rec

    try:
        log(f"chạy {len(cases)} câu, song song {settings.e2e_concurrency}")
        records = list(await asyncio.gather(*(one(c) for c in cases)))
    finally:
        await qclient.close()
        await pool.close()
        if driver is not None:
            await driver.close()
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
