"""Test e2e toàn hệ thống theo `figures/architecture.png`, ghi đầu vào/đầu ra TỪNG agent để debug.

Chạy:  cd backend && .venv/Scripts/python.exe scripts/e2e/run_e2e.py
Không có tham số dòng lệnh: mọi cấu hình lấy từ `.env` (cấu hình tốt nhất đã đặt ở đó):
  QUERY_PLANNING_PROMPT, LEGAL_DOCUMENT_RETRIEVAL_MODE, EMBEDDING_VERSION, HYBRID_RETRIEVAL_RERANK,
  LEGAL_RELATIONSHIP_RETRIEVAL_MAX_DEPTH, khóa/model NVIDIA, TEST_LIMIT,
  E2E_RERUN_FAILED (1 = khi chạy tiếp run dở, chạy lại cả câu failed; mặc định chỉ câu error).
Tập test: dataset/e2e/e2e_240.jsonl (DatasetSample; chuyển đổi khi nạp).

Luồng (theo sơ đồ): Query Planning -> [Legal Document Retrieval <-> Hybrid Retrieval] -> kiểm tra có quan hệ?
  -> Legal Relationship Retrieval -> Legal Document Retrieval (lấy điều khoản tác động) -> Legal Evidence Analysis
  -> Temporal Validity Engine -> Grounded Answer.

Kết quả: results/e2e/<tên_tập>/<model>/run_N/  (cùng model: run dở thì chạy tiếp, run đủ thì mở run_{N+1}; không cần env resume)
  config.json           cấu hình lúc chạy (không có khóa bí mật)
  <case_id>/NN_<stage>.json   {stage, status, duration_ms, input, output, llm_calls, error} cho mỗi bước
  <case_id>/final.json   câu hỏi, đáp án, ngữ cảnh truy xuất, ngữ cảnh chuẩn, ground truth (đầu vào cho bước chấm)
  records.jsonl, run.log
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import sys
import time
import traceback
from contextlib import asynccontextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Any

for _stream in (sys.stdout, sys.stderr):  # Windows: console mặc định cp1252
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

BACKEND = Path(__file__).resolve().parents[2]
sys.path.insert(
    0, str(BACKEND / "scripts" / "agents")
)  # tái dùng bộ chạy Document Retrieval Agent đã test

from _common import COMPLETE_MARK, model_root, pick_run_dir  # noqa: E402
from test_legal_document_retrieval import (  # noqa: E402
    make_agent_runner,
    run_deterministic,
    run_ladder,
)

from vnlegalagent.agents.grounded_answer import answer_is_direct, answer_question  # noqa: E402
from vnlegalagent.agents.grounded_answer.confidence import compute_confidence  # noqa: E402
from vnlegalagent.agents.hybrid_retrieval import HybridConfig, hybrid_search  # noqa: E402
from vnlegalagent.agents.legal_document_retrieval import retrieve_documents  # noqa: E402
from vnlegalagent.agents.legal_evidence_analysis import analyze_evidence  # noqa: E402
from vnlegalagent.agents.legal_evidence_analysis.fusion import fuse_evidence  # noqa: E402
from vnlegalagent.agents.legal_relationship_retrieval import retrieve_relationships  # noqa: E402
from vnlegalagent.agents.query_planning.planner import plan_query  # noqa: E402
from vnlegalagent.agents.temporal_validity_engine import run_temporal_rule_engine  # noqa: E402
from vnlegalagent.api.runtime import ProductionRuntime  # noqa: E402
from vnlegalagent.config import REPO_ROOT, Settings, gpu_available  # noqa: E402
from vnlegalagent.contracts.agents import (  # noqa: E402
    DocumentChangeResult,
    DocumentEvidence,
    DocumentRetrievalAction,
    DocumentRetrievalRequest,
    EvidenceFusionRequest,
    GroundedAnswerRequest,
    RelationshipRetrievalRequest,
    SemanticRetrievalRequest,
    TemporalValidityRequest,
)
from vnlegalagent.contracts.relationships import LEGAL_EFFECT_RELATIONSHIPS  # noqa: E402
from vnlegalagent.datasets.e2e import load_e2e_cases  # noqa: E402
from vnlegalagent.orchestration.workflow import _parent_path, _unverified_edges  # noqa: E402

DATASET = Path(os.environ.get("E2E_DATASET") or REPO_ROOT / "dataset" / "e2e" / "e2e_240.jsonl")
E2E_BASE = REPO_ROOT / "results" / "e2e" / DATASET.stem  # <tập>/<model>/run_N
OUT_ROOT = E2E_BASE  # main() đổi sang <tập>/<model>/run_N
UNSCOPED_EXTRA = 6  # số đoạn tìm trên toàn kho thêm vào khi phạm vi văn bản chỉ là phỏng đoán
AMEND_TOP_K = 5  # số đoạn tìm theo nội dung câu hỏi trong mỗi văn bản sửa đổi
TOP_K = 20  # mặc định như workflow.py; main() đổi theo HYBRID_RETRIEVAL_RERANK_TOP_K

#: thứ tự cố định các bước: tên tệp ổn định giữa các lần chạy (bước không chạy vẫn có tệp "skipped")
STAGES = [
    ("query_planning", "Query Planning Agent"),
    ("legal_document_retrieval_entry", "Legal Document Retrieval Agent (điểm vào theo văn bản)"),
    ("hybrid_retrieval", "Hybrid Retrieval Agent"),
    ("legal_document_retrieval_hydrate", "Legal Document Retrieval Agent (lấy nội dung chunk)"),
    ("relations_check", "Relations to check?"),
    ("legal_relationship_retrieval", "Legal Relationship Retrieval Agent"),
    (
        "legal_document_retrieval_related",
        "Legal Document Retrieval Agent (lấy điều khoản tác động)",
    ),
    ("legal_evidence_analysis_fuse", "Legal Evidence Analysis Agent (gộp bằng chứng, không LLM)"),
    ("legal_evidence_analysis_extract", "Legal Evidence Analysis Agent (trích thay đổi, LLM)"),
    ("temporal_validity_engine", "Temporal Validity Engine Agent"),
    ("grounded_answer", "Grounded Answer Agent"),
]


def to_json(obj: Any) -> Any:
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    if isinstance(obj, dict):
        return {str(k): to_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_json(v) for v in obj]
    if isinstance(obj, (date, datetime)):
        return obj.isoformat()
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    return str(obj)


class RecordingLlm:
    """Bọc LlmClient: ghi prompt, đầu ra thô (đã parse) và lỗi của mọi lần gọi vào bước đang chạy."""

    def __init__(self, inner: Any, holder: dict[str, Any]) -> None:
        self._inner, self._holder = inner, holder

    async def generate_structured(self, prompt: str, schema: Any) -> Any:
        t0, entry = time.perf_counter(), {"schema": schema.__name__, "prompt": prompt}
        self._holder["sink"].append(entry)
        try:
            out = await self._inner.generate_structured(prompt, schema)
            entry["output"] = to_json(out)
            return out
        except Exception as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            entry["ms"] = round((time.perf_counter() - t0) * 1000)

    def usage(self) -> Any:
        return self._inner.usage()


class CaseRecorder:
    def __init__(self, case_dir: Path, holder: dict[str, Any], log) -> None:
        self.dir, self.holder, self.log = case_dir, holder, log
        self.written: set[str] = set()
        case_dir.mkdir(parents=True, exist_ok=True)

    def _write(self, key: str, payload: dict[str, Any]) -> None:
        index = [k for k, _ in STAGES].index(key) + 1
        title = dict(STAGES)[key]
        body = {"stage": key, "agent": title, **payload}
        (self.dir / f"{index:02d}_{key}.json").write_text(
            json.dumps(to_json(body), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self.written.add(key)

    @asynccontextmanager
    async def step(self, key: str, input_: Any):
        llm_calls: list[dict[str, Any]] = []
        self.holder["sink"] = llm_calls
        box: dict[str, Any] = {"output": None, "extra": {}}
        t0 = time.perf_counter()
        status, error = "ok", None
        try:
            yield box
        except Exception as exc:
            status, error = "error", f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
            raise
        finally:
            ms = round((time.perf_counter() - t0) * 1000)
            self._write(key, {"status": status, "duration_ms": ms, "input": input_,
                              "output": box["output"], **box["extra"], "llm_calls": llm_calls,
                              "error": error})  # fmt: skip
            self.log(f"  [{key}] {status} {ms}ms")

    def skip(self, key: str, input_: Any, reason: str, output: Any = None) -> None:
        self._write(key, {"status": "skipped", "duration_ms": 0, "input": input_, "output": output,
                          "reason": reason, "llm_calls": [], "error": None})  # fmt: skip
        self.log(f"  [{key}] skipped: {reason}")

    def fill_skipped(self, reason: str) -> None:
        for key, _ in STAGES:
            if key not in self.written:
                self.skip(key, None, reason)


def chunk_view(c: Any) -> dict[str, Any]:
    return {"chunk_id": c.chunk_id, "doc_id": c.doc_id, "chunk_type": c.chunk_type,
            "hierarchy_path": c.hierarchy_path, "text": c.content_text}  # fmt: skip


def count_changes(nodes: list[Any]) -> int:
    return sum(len(n.changes) + count_changes(n.affected_by) for n in nodes)


async def run_case(
    case: dict[str, Any], rt: ProductionRuntime, settings: Settings, doc_runner: Any, log
) -> dict[str, Any]:
    query, as_of = case["question"], date.fromisoformat(case["as_of_date"])
    holder: dict[str, Any] = {"sink": []}
    deps = rt.new_deps()
    deps.llm = RecordingLlm(deps.llm, holder)
    deps.hybrid = dataclasses.replace(
        deps.hybrid, candidate_depth=max(deps.hybrid.candidate_depth, TOP_K)
    )  # mỗi nhánh đủ sâu để trả TOP_K
    rec = CaseRecorder(OUT_ROOT / case["case_id"], holder, log)
    (rec.dir / "00_input.json").write_text(
        json.dumps(
            to_json({"question": query, "as_of_date": as_of, "case": case}),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    diagnostics: list[dict[str, Any]] = []
    evidence: list[DocumentEvidence] = []
    retrieved: list[Any] = []
    answer = confidence = None
    validity = None
    agent_usage = None  # token của Document Retrieval Agent (LangChain), không đi qua deps.llm
    status, failure, t_start = "succeeded", None, time.perf_counter()
    try:
        # 1. Query Planning
        async with rec.step("query_planning", {"query": query, "as_of_date": as_of,
                                                "prompt_variant": settings.query_planning_prompt}) as st:  # fmt: skip
            planned = await plan_query(query, llm=deps.llm, clock=deps.clock, as_of_date=as_of,
                                       prompt_variant=settings.query_planning_prompt)  # fmt: skip
            st["output"] = planned
        route = planned.plan.selected_agent

        # 2. Điểm vào theo văn bản (nếu planner chọn)
        scope: list[str] | None = None
        untrusted_scope = False
        if route == "LEGAL_DOCUMENT_RETRIEVAL":
            mode = settings.legal_document_retrieval_mode
            async with rec.step(
                "legal_document_retrieval_entry", {"query": query, "mode": mode}
            ) as st:
                out = await doc_runner(deps.documents, query)
                agent_usage = out.get("usage")
                ev = DocumentEvidence(documents=out["documents"], document_chunks=out["chunks"])
                st["output"] = {"documents": ev.documents, "chunks": len(ev.document_chunks),
                                "tools": out.get("tools")}  # fmt: skip
                st["extra"] = {"agent_calls": out.get("calls"), "agent_events": out.get("events"),
                               "agent_reasoning": out.get("reasoning"), "agent_usage": out.get("usage")}  # fmt: skip
            if ev.documents:
                scope = [d.id for d in ev.documents]
                evidence.append(ev)
                # Văn bản chỉ tìm được bằng so khớp tên GẦN ĐÚNG (không số hiệu, không khớp chuỗi con): phạm vi này là
                # phỏng đoán. Nếu sai thì hybrid bị nhốt trong văn bản sai (vd. câu hỏi chỉ nêu nội dung, không nêu văn bản).
                untrusted_scope = not any(
                    (c.get("rows") or 0) > 0
                    and ((c.get("arguments") or {}).get("so_ky_hieu")
                         or str((c.get("notes") or {}).get("title_strategy")).endswith(("EXACT", "FOLDED")))
                    for c in (out.get("calls") or [])
                )  # fmt: skip
            else:
                diagnostics.append(
                    {
                        "code": "document_not_found",
                        "detail": "không tìm thấy văn bản; tìm theo nội dung",
                    }
                )
        else:
            rec.skip(
                "legal_document_retrieval_entry", {"route": route}, "planner chọn HYBRID_RETRIEVAL"
            )

        # 3. Hybrid Retrieval (dense + BM25 + rerank nếu có GPU)
        hybrid_in = {"query": query, "doc_ids": scope, "top_k": TOP_K, "rerank_active": deps.reranker is not None,
                     "embedding_version": settings.embedding_version}  # fmt: skip
        async with rec.step("hybrid_retrieval", hybrid_in) as st:
            result = await hybrid_search(
                SemanticRetrievalRequest(query=query, doc_ids=scope, top_k=TOP_K),
                embedder=deps.embedder, store=deps.semantic, documents=deps.documents,
                reranker=deps.reranker, config=deps.hybrid, lexical=deps.lexical,
            )  # fmt: skip
            candidates = result.candidates
            if (
                untrusted_scope
            ):  # bổ sung vài đoạn tìm theo nội dung trên toàn kho, ngoài phạm vi phỏng đoán
                wide = await hybrid_search(
                    SemanticRetrievalRequest(query=query, doc_ids=None, top_k=TOP_K),
                    embedder=deps.embedder, store=deps.semantic, documents=deps.documents,
                    reranker=deps.reranker, config=deps.hybrid, lexical=deps.lexical,
                )  # fmt: skip
                have = {m.chunk_id for m in candidates.matches}
                extra = [m for m in wide.candidates.matches if m.chunk_id not in have][
                    :UNSCOPED_EXTRA
                ]
                candidates = candidates.model_copy(
                    update={"matches": [*candidates.matches, *extra]}
                )
                result.missing_chunk_ids = [*result.missing_chunk_ids, *wide.missing_chunk_ids]
            st["output"] = {"matches": candidates.matches, "missing_chunk_ids": result.missing_chunk_ids,
                            "untrusted_scope": untrusted_scope}  # fmt: skip

        # 4. Legal Document Retrieval: nội dung chính thức của chunk (+ khoản cha của "điểm")
        hyd_in = {"chunk_ids": [m.chunk_id for m in candidates.matches], "scope_doc_ids": scope}
        if candidates.matches or scope:
            async with rec.step("legal_document_retrieval_hydrate", hyd_in) as st:
                if candidates.matches:
                    req = DocumentRetrievalRequest(action=DocumentRetrievalAction.GET_CHUNKS_BY_IDS,
                                                   chunk_ids=hyd_in["chunk_ids"])  # fmt: skip
                else:
                    req = DocumentRetrievalRequest(action=DocumentRetrievalAction.GET_CHUNKS_BY_DOCUMENT,
                                                   document_ids=(scope or [])[: deps.limits.max_documents])  # fmt: skip
                got = await retrieve_documents(req, deps.documents)
                chunks = got.evidence.document_chunks
                if candidates.matches:
                    have, merged = {c.chunk_id for c in chunks}, []
                    for c in chunks:
                        merged.append(c)
                        path = _parent_path(c.hierarchy_path) if c.chunk_type == "điểm" else None
                        if path is None:
                            continue
                        parent = await retrieve_documents(
                            DocumentRetrievalRequest(action=DocumentRetrievalAction.GET_CHUNKS_BY_DOCUMENT,
                                                     document_ids=[c.doc_id], hierarchy_path=path),
                            deps.documents,
                        )  # fmt: skip
                        for p in parent.evidence.document_chunks:
                            if p.chunk_type == "khoản" and p.chunk_id not in have:
                                have.add(p.chunk_id)
                                merged.append(p)
                    got.evidence.document_chunks = merged
                evidence.append(got.evidence)
                if got.missing_ids:
                    diagnostics.append({"code": "missing_pointer", "ids": got.missing_ids})
                st["output"] = {"documents": got.evidence.documents,
                                "chunks": [chunk_view(c) for c in got.evidence.document_chunks],
                                "missing_ids": got.missing_ids}  # fmt: skip
        else:
            rec.skip("legal_document_retrieval_hydrate", hyd_in, "không có ứng viên")

        docs = list({d.id: d for e in evidence for d in e.documents}.values())

        # 5. Có quan hệ cần kiểm tra không? (cờ has_relationship của văn bản)
        flagged = [d.id for d in docs if d.has_relationship]
        async with rec.step("relations_check", {"document_ids": [d.id for d in docs]}) as st:
            st["output"] = {
                "relations_to_check": bool(flagged),
                "documents_with_relationship": flagged,
            }

        relationships: list[Any] = []
        if flagged:
            rel_in = {"document_ids": [d.id for d in docs], "max_depth": settings.legal_relationship_retrieval_max_depth,
                      "relationship_types": [str(t) for t in LEGAL_EFFECT_RELATIONSHIPS]}  # fmt: skip
            async with rec.step("legal_relationship_retrieval", rel_in) as st:
                rel = await retrieve_relationships(
                    RelationshipRetrievalRequest(document_ids=rel_in["document_ids"],
                                                 relationship_types=list(LEGAL_EFFECT_RELATIONSHIPS),
                                                 max_depth=deps.limits.max_relationship_depth),
                    deps.relationships, max_depth_limit=deps.limits.max_relationship_depth, full_traversal=True,
                )  # fmt: skip
                relationships.append(rel.relationships)
                st["output"] = {"relationships": rel.relationships, "truncated": rel.truncated}

            # 7. Legal Document Retrieval: văn bản/điều khoản tác động
            parents: dict[str, list[str]] = {}

            def walk(nodes: list[Any], parent: str) -> None:
                for n in nodes:
                    parents.setdefault(parent, []).append(n.document_id)
                    walk(n.affected_by, n.document_id)

            for group in relationships:
                for tree in group.documents:
                    walk(tree.affected_by, tree.document_id)
            if parents:
                async with rec.step("legal_document_retrieval_related", {"parents": parents}) as st:
                    have = {d.id for e in evidence for d in e.documents}
                    wanted = list(
                        dict.fromkeys([*parents, *(c for k in parents.values() for c in k)])
                    )
                    need = [i for i in wanted if i not in have]
                    if need:
                        res = await retrieve_documents(
                            DocumentRetrievalRequest(action=DocumentRetrievalAction.GET_DOCUMENTS_BY_IDS,
                                                     document_ids=need), deps.documents)  # fmt: skip
                        evidence.append(res.evidence)
                    by_id = {d.id: d for e in evidence for d in e.documents}
                    found: dict[str, int] = {}
                    for target, kids in parents.items():
                        keyword = by_id[target].so_ky_hieu if target in by_id else None
                        if not keyword:
                            diagnostics.append({"code": "no_keyword", "ids": [target]})
                            continue
                        res = await retrieve_documents(
                            DocumentRetrievalRequest(
                                action=DocumentRetrievalAction.SEARCH_CHUNKS_BY_DOCUMENT_KEYWORD,
                                document_ids=list(dict.fromkeys(kids)), affected_document_id=target, keyword=keyword,
                            ), deps.documents)  # fmt: skip
                        evidence.append(res.evidence)
                        found[target] = len(res.evidence.document_chunks)
                        if not res.evidence.document_chunks:
                            diagnostics.append(
                                {"code": "change_source_not_found", "ids": [target, *kids]}
                            )
                        # Từ khóa (số hiệu văn bản gốc) thường chỉ trúng đoạn mở đầu của văn bản sửa đổi; tìm thêm
                        # theo nội dung câu hỏi TRONG các văn bản sửa đổi để lấy đúng điều khoản sửa đổi.
                        sem = await hybrid_search(
                            SemanticRetrievalRequest(query=query, doc_ids=list(dict.fromkeys(kids)), top_k=AMEND_TOP_K),
                            embedder=deps.embedder, store=deps.semantic, documents=deps.documents,
                            reranker=deps.reranker, config=deps.hybrid, lexical=deps.lexical,
                        )  # fmt: skip
                        ids = [m.chunk_id for m in sem.candidates.matches]
                        if ids:
                            more = await retrieve_documents(
                                DocumentRetrievalRequest(action=DocumentRetrievalAction.GET_CHUNKS_BY_IDS,
                                                         chunk_ids=ids), deps.documents)  # fmt: skip
                            evidence.append(more.evidence)
                            found[target] += len(more.evidence.document_chunks)
                    st["output"] = {"fetched_documents": need, "source_chunks_per_target": found}
            else:
                rec.skip(
                    "legal_document_retrieval_related",
                    None,
                    "không có văn bản tác động có hiệu lực pháp lý",
                )
        else:
            rec.skip(
                "legal_relationship_retrieval",
                None,
                "không có quan hệ cần kiểm tra (Relations to check? = No)",
            )
            rec.skip("legal_document_retrieval_related", None, "không có quan hệ cần kiểm tra")

        # 8. Gộp bằng chứng
        async with rec.step(
            "legal_evidence_analysis_fuse",
            {"evidence_sets": len(evidence), "relationship_sets": len(relationships)},
        ) as st:
            fusion = fuse_evidence(EvidenceFusionRequest(
                document_evidence=evidence,
                semantic_candidates=[candidates] if candidates else [],
                legal_relationships=relationships,
            ))  # fmt: skip
            diagnostics.extend(
                {"code": d.code, "detail": d.detail, "ids": d.source_ids}
                for d in fusion.diagnostics
            )
            ctx = fusion.context
            retrieved = ctx.document_chunks
            st["output"] = {"documents": ctx.documents, "chunks": [chunk_view(c) | {"semantic_score": c.semantic_score} for c in ctx.document_chunks],
                            "relationship_trees": ctx.relationship_trees}  # fmt: skip

        # 9. Legal Evidence Analysis (chỉ khi có cạnh hiệu lực pháp lý)
        if any(t.affected_by for t in ctx.relationship_trees):
            async with rec.step(
                "legal_evidence_analysis_extract", {"relationship_trees": ctx.relationship_trees}
            ) as st:
                res = await analyze_evidence(ctx, deps.llm)
                changes = res.changes
                diagnostics.extend(
                    {"code": d.code, "detail": d.detail, "ids": d.source_ids}
                    for d in res.diagnostics
                )
                st["output"] = {
                    "changes": changes,
                    "dropped": [d.model_dump(mode="json") for d in res.diagnostics],
                }
        else:
            changes = DocumentChangeResult(document_change_trees=[])
            rec.skip(
                "legal_evidence_analysis_extract",
                None,
                "không có quan hệ hiệu lực pháp lý cần trích xuất",
                changes,
            )

        # 10. Temporal Validity Engine
        async with rec.step(
            "temporal_validity_engine", {"as_of_date": as_of, "document_changes": changes}
        ) as st:
            validity = run_temporal_rule_engine(
                TemporalValidityRequest(
                    as_of_date=as_of, retrieval_context=ctx, document_changes=changes
                )
            )
            st["output"] = validity

        # 11. Grounded Answer
        req = GroundedAnswerRequest(query=query, as_of_date=as_of, retrieval_context=ctx,
                                    document_changes=changes, validity_decision=validity)  # fmt: skip
        async with rec.step(
            "grounded_answer",
            {"query": query, "as_of_date": as_of, "chunks_in_context": len(ctx.document_chunks)},
        ) as st:
            # NVIDIA: không cắt prompt (hằng số mặc định tính theo trần token cũ).
            no_cap = {"max_prompt_chars": 10**9, "max_total_chars": 10**9}
            answer = await answer_question(req, deps.llm, **no_cap)
            confidence = compute_confidence(
                answer, validity, unverified_legal_edges=_unverified_edges(changes)
            )
            direct = None
            if confidence == "low" and not await answer_is_direct(req, answer, deps.llm):
                direct = False
                answer, confidence = None, None
            st["output"] = {"answer": answer, "confidence": confidence, "answer_is_direct": direct}
        if answer is None or answer.answer is None:
            status = "failed"
            failure = "không tạo được câu trả lời có căn cứ"
    except Exception as exc:
        status, failure = "error", f"{type(exc).__name__}: {exc}"
        log(f"  LỖI: {failure}")
    rec.fill_skipped(f"không chạy tới do lỗi: {failure}" if status == "error" else "không chạy")

    final = {
        "case_id": case["case_id"], "status": status, "failure": failure,
        "duration_ms": round((time.perf_counter() - t_start) * 1000),
        "question": query, "as_of_date": as_of,
        "domain": case["domain"], "difficulty": case["difficulty"], "category": case["category"],
        "root_doc_ids": case["root_doc_ids"], "expected_validity": case["expected_validity"],
        "required_evidence_groups": case["required_evidence_groups"],
        "ground_truth": case["ground_truth"],
        "answer": answer.answer if answer else None,
        "confidence": confidence,
        "supported_claims": answer.supported_claims if answer else [],
        "citations": answer.citations if answer else [],
        "rejected_claims": answer.rejected_claims if answer else [],
        "retrieved_contexts": [chunk_view(c) for c in retrieved],
        "reference_contexts": case["contexts"],
        "reference_chunk_ids_retrieved": [c["chunk_id"] for c in case["contexts"] if c["chunk_id"] in {x.chunk_id for x in retrieved}],
        "diagnostics": diagnostics,
        "route": locals().get("route"),
        "validity_result": ({d.doc_id: d.status.value for d in validity.document_results}
                            if validity is not None else None),  # trạng thái hiệu lực Temporal Engine tính ra
        "llm_usage": deps.llm.usage().model_dump(), "agent_usage": agent_usage,
    }  # fmt: skip
    (rec.dir / "final.json").write_text(
        json.dumps(to_json(final), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return to_json(final)


async def main() -> None:
    global TOP_K, OUT_ROOT
    settings = Settings()
    # thư mục theo model; run mới nhất chưa đủ -> chạy tiếp, đủ rồi -> run_{N+1}
    OUT_ROOT, resumed = pick_run_dir(model_root(E2E_BASE, settings))
    TOP_K = (
        settings.hybrid_top_k
    )  # số chunk cuối cùng; số ứng viên rerank là hybrid_retrieval_rerank_top_k
    # .env ghi đường dẫn so với gốc repo; ProductionRuntime mở thẳng nên đổi sang tuyệt đối
    for attr, default in (("embedding_model_dir", "data/models/bge-m3-smoke"),
                          ("reranker_model_dir", "data/models/bge-reranker-v2-m3")):  # fmt: skip
        p = Path(getattr(settings, attr) or default)
        setattr(settings, attr, p if p.is_absolute() else REPO_ROOT / p)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    log_path = OUT_ROOT / "run.log"
    if not resumed:
        log_path.write_text("", encoding="utf-8")

    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    config = {
        "llm_provider": "nvidia", "llm_model": settings.llm_model,
        "reasoning_effort": settings.llm_reasoning_effort,
        "query_planning_prompt": settings.query_planning_prompt,
        "legal_document_retrieval_mode": settings.legal_document_retrieval_mode,
        "embedding_version": settings.embedding_version, "qdrant_collection": settings.qdrant_collection,
        "hybrid_retrieval_rerank": settings.hybrid_retrieval_rerank, "gpu_available": gpu_available(),
        "rerank_effective": settings.rerank_enabled,
        "legal_relationship_retrieval_max_depth": settings.legal_relationship_retrieval_max_depth,
        "top_k": TOP_K,
        "hybrid": {**dataclasses.asdict(HybridConfig(rerank_pool=settings.hybrid_retrieval_rerank_top_k)),
                   "lexical_channel": "bm25_title (Bm25LexicalStore)"},  # tham số RRF thực tế
        "started": datetime.now().isoformat(timespec="seconds"),
        "e2e_concurrency": settings.e2e_concurrency,
        "nvidia_requests_per_minute": settings.nvidia_requests_per_minute,
        "nvidia_retry_initial_seconds": settings.nvidia_retry_initial_seconds,
        "nvidia_retry_max_seconds": settings.nvidia_retry_max_seconds,
    }  # fmt: skip
    (OUT_ROOT / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log(f"{'CHẠY TIẾP' if resumed else 'CHẠY MỚI'} -> {OUT_ROOT}")
    log(f"cấu hình: {json.dumps(config, ensure_ascii=False)}")

    cases = load_e2e_cases(DATASET)
    if settings.test_limit:
        cases = cases[: settings.test_limit]

    rt = ProductionRuntime(settings)
    await rt.open()
    mode = settings.legal_document_retrieval_mode
    doc_runner = {"agent": lambda: make_agent_runner(settings, rt.limiter),
                  "deterministic": lambda: run_deterministic, "ladder": lambda: run_ladder}[mode]()  # fmt: skip
    try:
        conc = settings.e2e_concurrency
        sem = asyncio.Semaphore(conc)

        async def one(case: dict[str, Any]) -> dict[str, Any]:
            final_path = OUT_ROOT / case["case_id"] / "final.json"
            if (
                resumed and final_path.exists()
            ):  # câu đã xong (không lỗi) ở lần chạy dở trước -> dùng lại
                prev = json.loads(final_path.read_text(encoding="utf-8"))
                rerun = {"error", "failed"} if settings.e2e_rerun_failed else {"error"}
                if prev.get("status") not in rerun:  # failed chỉ chạy lại khi E2E_RERUN_FAILED=1
                    log(f"câu {case['case_id']}: đã có kết quả, bỏ qua")
                    return prev
            async with sem:
                clog = (
                    log if conc == 1 else (lambda m, cid=case["case_id"]: log(f"[{cid}] {m}"))
                )  # song song: gắn mã câu vào log
                clog(f"câu {case['case_id']}: {case['question']}")
                rec = await run_case(case, rt, settings, doc_runner, clog)
                clog(f"  -> {rec['status']} ({rec['duration_ms']}ms); trả lời: {rec['answer']}")
                return rec

        log(f"chạy {len(cases)} câu, song song {conc}")
        records = list(await asyncio.gather(*(one(c) for c in cases)))  # giữ nguyên thứ tự câu
    finally:
        await rt.close()
    (OUT_ROOT / "records.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8"
    )
    if not any(
        r["status"] == "error" for r in records
    ):  # còn câu error -> run chưa đủ, lần sau chạy tiếp run này (failed coi là đã xong)
        (OUT_ROOT / COMPLETE_MARK).write_text(
            datetime.now().isoformat(timespec="seconds"), encoding="utf-8"
        )
    log(f"xong {len(records)} câu; kết quả: {OUT_ROOT}")


if __name__ == "__main__":
    asyncio.run(main())
