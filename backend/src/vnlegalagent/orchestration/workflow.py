"""Workflow LangGraph nối các bước của một lượt hỏi (LangGraph chỉ xuất hiện ở thư mục này).

Mỗi nút là một bước trace. Dữ liệu nặng nằm trong `_Run` (một đối tượng cho một lượt); trạng thái
LangGraph chỉ mang tín hiệu định tuyến. Kết quả cuối luôn là đúng một trạng thái của FR-009a,
và lượt lỗi/hết ngân sách không bao giờ được trình bày như có kết luận (FR-015).
"""

from __future__ import annotations

import asyncio
import json
import re
import unicodedata
from typing import Any, Literal, TypedDict
from uuid import UUID, uuid4

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from vnlegalagent.agents.grounded_answer import answer_is_direct, answer_question
from vnlegalagent.agents.grounded_answer.confidence import compute_confidence
from vnlegalagent.agents.legal_document_retrieval import sanitize_metadata_filters
from vnlegalagent.agents.legal_evidence_analysis import analyze_evidence
from vnlegalagent.agents.legal_evidence_analysis.fusion import FusionResult, fuse_evidence
from vnlegalagent.agents.query_planning.planner import PlanResult, plan_query, resolve_as_of
from vnlegalagent.contracts.agents import (
    DocumentChangeResult,
    DocumentEvidence,
    DocumentMetadata,
    DocumentRetrievalAction,
    DocumentRetrievalRequest,
    EvidenceFusionRequest,
    GroundedAnswerRequest,
    GroundedLegalAnswer,
    LegalRelationships,
    RelationshipRetrievalRequest,
    SemanticCandidates,
    SemanticRetrievalRequest,
    TemporalValidityRequest,
    ValidityDecision,
)
from vnlegalagent.contracts.budget import BudgetExceeded
from vnlegalagent.contracts.relationships import LEGAL_EFFECT_RELATIONSHIPS
from vnlegalagent.contracts.runs import (
    Confidence,
    DateSource,
    Diagnostic,
    RunDetail,
    RunStatus,
    RunSummary,
)
from vnlegalagent.orchestration.agent_tools import Toolbox
from vnlegalagent.orchestration.deps import Deps
from vnlegalagent.orchestration.trace import StepRecorder, TraceRecorder

Route = Literal["document", "semantic", "finish"]

_EXTRACT_PROMPT_ZERO_SHOT = """Câu hỏi pháp luật dưới đây có thể nêu một văn bản cụ thể.
Trích xuất số hiệu văn bản (`so_ky_hieu`) và/hoặc tên văn bản (`title`) đúng như trong câu hỏi.
Để trống nếu không nêu. Đặt `action` là FIND_DOCUMENTS. Không bịa số hiệu.

Câu hỏi: {query}
"""
# Mặc định: có ví dụ mẫu (recall văn bản gốc 76,1% so với 71,6% khi không có ví dụ, 240 câu)
_EXTRACT_PROMPT = _EXTRACT_PROMPT_ZERO_SHOT.replace(
    "Câu hỏi: {query}",
    "Ví dụ: 'Nghị định 12/2022/NĐ-CP có hiệu lực từ khi nào?' -> so_ky_hieu='12/2022/NĐ-CP'.\n"
    "Ví dụ: 'Bộ luật Lao động quy định thử việc tối đa bao lâu?' -> title='Bộ luật Lao động'.\n"
    "Ví dụ: 'Tôi bị trả lương chậm thì xử lý thế nào?' -> để trống.\n\n"
    "Câu hỏi: {query}",
)

_TOP_K = 20
_SO_KY_HIEU = re.compile(r"\d+(?:/[\w\-]+)+")


def clean_so_ky_hieu(value: str | None) -> str | None:
    """LLM hay trả "Nghị định 189/2025/NĐ-CP"; kho tìm khớp chính xác theo "189/2025/NĐ-CP"."""
    if value is None:
        return None
    text = unicodedata.normalize("NFC", value).strip()
    match = _SO_KY_HIEU.search(text)
    return match.group(0) if match else (text or None)


def _parent_path(path: dict[str, Any]) -> dict[str, Any] | None:
    """Đường dẫn khoản chứa một điểm (bỏ khóa `điểm` ở cấp sâu nhất); None nếu không phải điểm."""
    out: dict[str, Any] = json.loads(json.dumps(path))
    node = out
    while isinstance(node, dict):
        nxt = next((v for v in node.values() if isinstance(v, dict) and "nhãn" in v), None)
        if nxt is None:
            return None
        if "điểm" in nxt:
            del nxt["điểm"]
            return out
        node = nxt
    return None


def _narrow_by_issuer(query: str, docs: list[DocumentMetadata]) -> list[DocumentMetadata]:
    """Cùng số hiệu của nhiều địa phương: giữ văn bản của nơi ban hành được nêu trong câu hỏi."""
    text = unicodedata.normalize("NFC", query).casefold()
    kept = []
    for d in docs:
        name = unicodedata.normalize("NFC", d.co_quan_ban_hanh or "").casefold()
        for prefix in ("ubnd", "ủy ban nhân dân", "uỷ ban nhân dân", "hđnd"):
            name = name.removeprefix(prefix).strip()
        if name and name in text:
            kept.append(d)
    return kept


def _unverified_edges(changes: DocumentChangeResult) -> int:
    """Số cạnh hiệu lực pháp lý chưa có thay đổi nào được kiểm chứng (changes=[] không chứng minh
    văn bản không tác động)."""

    def count(nodes: list[Any]) -> int:
        return sum(
            (1 if n.changes_document and not n.changes else 0) + count(n.affected_by) for n in nodes
        )

    return sum(count(t.affected_by) for t in changes.document_change_trees)


_REWRITE_PROMPT = """Viết lại câu hỏi pháp luật dưới đây thành một câu tìm kiếm theo đúng ngôn ngữ
văn bản quy phạm pháp luật Việt Nam (thuật ngữ pháp lý, tên chức danh/cơ quan đầy đủ, tên chế
định như "thẩm quyền xử phạt"), giữ nguyên ý, không thêm dữ kiện, không bịa số hiệu văn bản.
Trả về JSON gồm `query`.

Câu hỏi: {query}
"""


class _RewrittenQuery(BaseModel):
    query: str


async def _retry_with_rewrite(run: _Run) -> _Run | None:
    """Chỉ khi lượt đầu không có câu trả lời: viết lại câu truy hồi rồi chạy lại một lần.
    Lượt đã trả lời được không bao giờ đi qua đây nên không bị ảnh hưởng."""
    try:
        rewritten = await run.deps.llm.generate_structured(
            _REWRITE_PROMPT.format(query=run.query), _RewrittenQuery
        )
        alt_query = rewritten.query.strip()
        if not alt_query or alt_query == run.query:
            return None
        alt = _Run(run.deps, run.rec, run.query, run.as_of_param, run.as_of, run.source)
        alt.retrieval_query = alt_query
        alt.diagnostics = [*run.diagnostics]
        alt.diag("query_rewritten", "query_planning", alt_query)
        await _build_graph(alt).ainvoke({})
    except Exception as exc:  # hết ngân sách/lỗi tạm: giữ kết quả lượt đầu, nhưng ghi lại lý do
        run.diag("retry_failed", "query_planning", f"{type(exc).__name__}: {exc}"[:300])
        return None
    return alt if alt.answer is not None and alt.answer.answer is not None else None


def _empty_answer(as_of: Any) -> GroundedLegalAnswer:
    return GroundedLegalAnswer(
        answer=None, as_of_date=as_of, supported_claims=[], citations=[], rejected_claims=[]
    )


class GraphState(TypedDict, total=False):
    route: Route


class _Run:
    """Trạng thái và bộ nhớ làm việc của một lượt chạy."""

    def __init__(
        self,
        deps: Deps,
        rec: TraceRecorder,
        query: str,
        as_of_param: Any,
        as_of: Any,
        source: DateSource,
    ) -> None:
        self.deps, self.rec, self.query = deps, rec, query
        self.as_of_param, self.as_of, self.source = as_of_param, as_of, source
        self.tools = Toolbox(deps)
        self.plan: PlanResult | None = None
        self.retrieval_query: str | None = None  # lượt thử lại: câu truy hồi đã viết lại
        self.scope_doc_ids: list[str] | None = None
        self.candidates: SemanticCandidates | None = None
        self.evidence: list[DocumentEvidence] = []
        self.relationships: list[LegalRelationships] = []
        self.fusion: FusionResult | None = None
        self.changes: DocumentChangeResult | None = None
        self.validity: ValidityDecision | None = None
        self.answer: GroundedLegalAnswer | None = None
        self.confidence: Confidence | None = None
        self.diagnostics: list[Diagnostic] = []
        self.current_step: str | None = None
        self.current_agent: str = "query_planning"
        self.status: RunStatus | None = None

    def diag(
        self,
        code: str,
        stage: str,
        detail: str,
        ids: list[str] | None = None,
        blocking: bool = False,
    ) -> None:
        self.diagnostics.append(
            Diagnostic(
                code=code, stage=stage, source_ids=ids or [], detail=detail, blocking=blocking
            )
        )

    def enter(self, step: StepRecorder, agent: str) -> None:
        self.current_step, self.current_agent = step.step_id, agent

    def evidence_documents(self) -> list[DocumentMetadata]:
        return [d for e in self.evidence for d in e.documents]


def _build_graph(run: _Run) -> Any:
    deps, rec = run.deps, run.rec

    async def plan(_: Any) -> dict[str, Any]:
        if run.retrieval_query:  # lượt thử lại: bỏ qua lập kế hoạch, chỉ truy hồi theo nội dung
            return {"route": "semantic"}
        async with rec.step("query_planning", "llm", {"query": run.query}) as step:
            run.enter(step, "query_planning")
            run.plan = await plan_query(
                run.query, llm=deps.llm, clock=deps.clock, as_of_date=run.as_of_param,
                prompt_variant=deps.prompt_variants.get("planner", "zero_shot_description"),
            )  # fmt: skip
            step.output({"selected_agent": run.plan.plan.selected_agent})
            if run.plan.plan.selected_agent == "LEGAL_DOCUMENT_RETRIEVAL":
                return {"route": "document"}
            return {"route": "semantic"}

    async def document_entry(_: Any) -> dict[str, Any]:
        async with rec.step("legal_document_retrieval", "llm", {"query": run.query}) as step:
            run.enter(step, "legal_document_retrieval")
            extracted = await deps.llm.generate_structured(
                _EXTRACT_PROMPT.format(query=run.query), DocumentRetrievalRequest
            )
            request = DocumentRetrievalRequest(
                action=DocumentRetrievalAction.FIND_DOCUMENTS,
                so_ky_hieu=clean_so_ky_hieu(extracted.so_ky_hieu),
                title=extracted.title,
                metadata_filters=sanitize_metadata_filters(extracted.metadata_filters),
            )
            if not (request.so_ky_hieu or request.title):
                step.skip(
                    "câu hỏi không nêu số hiệu hoặc tên văn bản; chuyển sang tìm theo nội dung"
                )
                return {"route": "semantic"}
            try:
                result = await run.tools.documents(step, request)
            except ValueError:  # tham số do LLM trích xuất bị từ chối: không làm hỏng cả lượt
                run.diag(
                    "document_params_rejected",
                    "legal_document_retrieval",
                    "tham số tìm văn bản bị từ chối; tìm theo nội dung",
                )
                step.output({"documents": 0, "rejected": True})
                return {"route": "semantic"}
            if (
                not result.evidence.documents
                and request.so_ky_hieu
                and (request.title or request.metadata_filters)
            ):  # tiêu đề/bộ lọc do LLM suy đoán sai: số hiệu mới là khóa chính xác
                result = await run.tools.documents(
                    step,
                    DocumentRetrievalRequest(
                        action=DocumentRetrievalAction.FIND_DOCUMENTS,
                        so_ky_hieu=request.so_ky_hieu,
                    ),
                )
            if result.ambiguous:
                narrowed = _narrow_by_issuer(run.query, result.candidates)
                if len(narrowed) == 1:
                    result.evidence.documents = narrowed
                    result.ambiguous, result.candidates = False, []
            if (
                result.ambiguous
            ):  # số hiệu trùng giữa nhiều cơ quan, không thu hẹp được: tìm theo nội dung
                run.diag(
                    "document_ambiguous",
                    "legal_document_retrieval",
                    f"số hiệu khớp {len(result.candidates)} văn bản; tìm theo nội dung",
                    [d.id for d in result.candidates],
                )
                step.output({"ambiguous": True, "candidates": len(result.candidates)})
                return {"route": "semantic"}
            if not result.evidence.documents:
                run.diag(
                    "document_not_found",
                    "legal_document_retrieval",
                    "không tìm thấy văn bản theo số hiệu/tên; tìm theo nội dung",
                )
                step.output({"documents": 0})
                return {"route": "semantic"}
            run.scope_doc_ids = [d.id for d in result.evidence.documents]
            run.evidence.append(result.evidence)
            step.output({"documents": len(run.scope_doc_ids)})
            return {"route": "semantic"}

    async def semantic(_: Any) -> dict[str, Any]:
        async with rec.step(
            "hybrid_retrieval", "deterministic", {"scoped": run.scope_doc_ids is not None}
        ) as step:
            run.enter(step, "hybrid_retrieval")
            request = SemanticRetrievalRequest(
                query=run.retrieval_query or run.query, doc_ids=run.scope_doc_ids, top_k=_TOP_K
            )
            result = await run.tools.semantic(step, request)
            run.candidates = result.candidates
            if result.missing_chunk_ids:
                run.diag(
                    "missing_pointer",
                    "hybrid_retrieval",
                    "ứng viên không hydrate được",
                    result.missing_chunk_ids,
                )
            step.output({"candidates": len(result.candidates.matches)})
        return {}

    async def add_parent_clauses(step: Any, result: Any) -> None:
        # Đoạn "điểm" thường thiếu câu dẫn của khoản (vd. mức phạt); chèn khoản cha ngay sau nó.
        chunks = result.evidence.document_chunks
        have = {c.chunk_id for c in chunks}
        merged: list[Any] = []
        for c in chunks:
            merged.append(c)
            if c.chunk_type != "điểm":
                continue
            path = _parent_path(c.hierarchy_path)
            if path is None:
                continue
            got = await run.tools.documents(
                step,
                DocumentRetrievalRequest(
                    action=DocumentRetrievalAction.GET_CHUNKS_BY_DOCUMENT,
                    document_ids=[c.doc_id],
                    hierarchy_path=path,
                ),
            )
            for parent in got.evidence.document_chunks:
                if parent.chunk_type == "khoản" and parent.chunk_id not in have:
                    have.add(parent.chunk_id)
                    merged.append(parent)
        result.evidence.document_chunks = merged

    async def hydrate(_: Any) -> dict[str, Any]:
        async with rec.step("legal_document_retrieval", "deterministic", None) as step:
            run.enter(step, "legal_document_retrieval")
            matches = run.candidates.matches if run.candidates else []
            if matches:
                request = DocumentRetrievalRequest(
                    action=DocumentRetrievalAction.GET_CHUNKS_BY_IDS,
                    chunk_ids=[m.chunk_id for m in matches],
                )
            elif run.scope_doc_ids:
                request = DocumentRetrievalRequest(
                    action=DocumentRetrievalAction.GET_CHUNKS_BY_DOCUMENT,
                    document_ids=run.scope_doc_ids[: deps.limits.max_documents],
                )
            else:
                step.skip("không có ứng viên để lấy nội dung chính thức")
                return {}
            result = await run.tools.documents(step, request)
            if matches:
                await add_parent_clauses(step, result)
            run.evidence.append(result.evidence)
            if result.missing_ids:
                run.diag(
                    "missing_pointer",
                    "legal_document_retrieval",
                    "ID không có trong kho văn bản",
                    result.missing_ids,
                )
            step.output({"chunks": len(result.evidence.document_chunks)})
        return {}

    async def relationships(_: Any) -> dict[str, Any]:
        async with rec.step("legal_relationship_retrieval", "deterministic", None) as step:
            run.enter(step, "legal_relationship_retrieval")
            ids = list(dict.fromkeys(d.id for d in run.evidence_documents()))
            if not ids:
                step.skip("không có văn bản để duyệt quan hệ")
                return {}
            request = RelationshipRetrievalRequest(
                document_ids=ids,
                relationship_types=list(LEGAL_EFFECT_RELATIONSHIPS),
                max_depth=deps.limits.max_relationship_depth,
            )
            result = await run.tools.relationships(step, request)
            run.relationships.append(result.relationships)
            run.diagnostics.extend(result.diagnostics)
            step.output({"roots": len(ids), "truncated": result.truncated})
        return {}

    async def related(_: Any) -> dict[str, Any]:
        purpose = {"purpose": "văn bản tác động"}
        async with rec.step("legal_document_retrieval", "deterministic", purpose) as step:
            run.enter(step, "legal_document_retrieval")
            parents: dict[str, list[str]] = {}

            def walk(nodes: list[Any], parent: str) -> None:
                for n in nodes:
                    parents.setdefault(parent, []).append(n.document_id)
                    walk(n.affected_by, n.document_id)

            for group in run.relationships:
                for tree in group.documents:
                    walk(tree.affected_by, tree.document_id)
            if not parents:
                step.skip("không có văn bản tác động có hiệu lực pháp lý")
                return {}
            have = {d.id for d in run.evidence_documents()}
            kids_all = (c for kids in parents.values() for c in kids)
            wanted = list(dict.fromkeys([*parents, *kids_all]))
            need = [i for i in wanted if i not in have]
            if need:
                fetch = DocumentRetrievalRequest(
                    action=DocumentRetrievalAction.GET_DOCUMENTS_BY_IDS, document_ids=need
                )
                result = await run.tools.documents(step, fetch)
                run.evidence.append(result.evidence)
                if result.missing_ids:
                    run.diag(
                        "missing_pointer", "legal_document_retrieval",
                        "văn bản tác động không có trong kho", result.missing_ids,
                    )  # fmt: skip
            by_id = {d.id: d for d in run.evidence_documents()}
            found = 0
            for target, kids in parents.items():
                keyword = by_id[target].so_ky_hieu if target in by_id else None
                if not keyword:
                    run.diag(
                        "no_keyword", "legal_document_retrieval",
                        "văn bản bị tác động thiếu số hiệu để tìm nguồn sửa đổi", [target],
                    )  # fmt: skip
                    continue
                search = DocumentRetrievalRequest(
                    action=DocumentRetrievalAction.SEARCH_CHUNKS_BY_DOCUMENT_KEYWORD,
                    document_ids=list(dict.fromkeys(kids)),
                    affected_document_id=target,
                    keyword=keyword,
                )
                result = await run.tools.documents(step, search)
                run.evidence.append(result.evidence)
                if result.evidence.document_chunks:
                    found += 1
                else:
                    run.diag(
                        "change_source_not_found", "legal_document_retrieval",
                        "có cạnh hiệu lực pháp lý nhưng chưa tìm thấy đoạn sửa đổi trong nguồn",
                        [target, *kids],
                    )  # fmt: skip
            step.output({"targets": len(parents), "with_source_chunks": found})
        return {}

    async def fuse(_: Any) -> dict[str, Any]:
        async with rec.step("legal_evidence_analysis", "deterministic", None) as step:
            run.enter(step, "legal_evidence_analysis")
            run.fusion = fuse_evidence(
                EvidenceFusionRequest(
                    document_evidence=run.evidence,
                    semantic_candidates=[run.candidates] if run.candidates else [],
                    legal_relationships=run.relationships,
                )
            )
            run.diagnostics.extend(run.fusion.diagnostics)
            ctx = run.fusion.context
            step.output({"documents": len(ctx.documents), "chunks": len(ctx.document_chunks)})
        return {}

    async def extract(_: Any) -> dict[str, Any]:
        assert run.fusion is not None
        async with rec.step("legal_evidence_analysis", "llm", None) as step:
            run.enter(step, "legal_evidence_analysis")
            if not any(t.affected_by for t in run.fusion.context.relationship_trees):
                run.changes = DocumentChangeResult(document_change_trees=[])
                step.skip("không có quan hệ hiệu lực pháp lý cần trích xuất")
                return {}
            result = await analyze_evidence(run.fusion.context, deps.llm)
            run.changes = result.changes
            run.diagnostics.extend(result.diagnostics)

            def count(nodes: list[Any]) -> int:
                return sum(len(n.changes) + count(n.affected_by) for n in nodes)

            total = sum(count(t.affected_by) for t in result.changes.document_change_trees)
            step.output({"changes": total, "dropped": len(result.diagnostics)})
        return {}

    async def temporal(_: Any) -> dict[str, Any]:
        assert run.fusion is not None and run.changes is not None
        async with rec.step(
            "temporal_validity_engine", "deterministic", {"as_of_date": run.as_of.isoformat()}
        ) as step:
            run.enter(step, "temporal_validity_engine")
            run.validity = await run.tools.temporal(
                step,
                TemporalValidityRequest(
                    as_of_date=run.as_of,
                    retrieval_context=run.fusion.context,
                    document_changes=run.changes,
                ),
            )
            for c in run.validity.conflicts:
                run.diag(
                    "validity_conflict", "temporal_validity_engine", c.reason, c.source_chunk_ids
                )
            for m in run.validity.missing_effective_dates:
                run.diag("missing_effective_date", "temporal_validity_engine", m.reason, [m.doc_id])
            step.output(
                {
                    "documents": len(run.validity.document_results),
                    "hierarchy": len(run.validity.hierarchy_results),
                    "conflicts": len(run.validity.conflicts),
                }
            )
        return {}

    async def answer(_: Any) -> dict[str, Any]:
        assert run.fusion is not None
        async with rec.step(
            "grounded_answer", "llm", {"chunks": len(run.fusion.context.document_chunks)}
        ) as step:
            run.enter(step, "grounded_answer")
            assert run.validity is not None and run.changes is not None
            validity = run.validity
            answer_request = GroundedAnswerRequest(
                query=run.query,
                as_of_date=run.as_of,
                retrieval_context=run.fusion.context,
                document_changes=run.changes,
                validity_decision=validity,
            )
            run.answer = await answer_question(
                answer_request,
                deps.llm,
            )
            run.confidence = compute_confidence(
                run.answer, validity, unverified_legal_edges=_unverified_edges(run.changes)
            )
            if run.confidence == "low" and not await answer_is_direct(
                answer_request, run.answer, deps.llm
            ):  # căn cứ yếu + đoạn trích không trả lời trực tiếp: từ chối thay vì đoán
                run.diag(
                    "answer_not_direct", "grounded_answer",
                    "đoạn được trích không trả lời trực tiếp câu hỏi",
                    [c.chunk_id for c in run.answer.citations],
                )  # fmt: skip
                run.answer, run.confidence = _empty_answer(run.answer.as_of_date), None
            step.output(
                {
                    "supported_claims": len(run.answer.supported_claims),
                    "rejected_claims": len(run.answer.rejected_claims),
                }
            )
        return {}

    def after_plan(state: dict[str, Any]) -> str:
        return str(state.get("route", "finish"))

    graph = StateGraph(GraphState)
    for name, fn in [
        ("plan", plan), ("document_entry", document_entry), ("semantic", semantic),
        ("hydrate", hydrate), ("relationships", relationships), ("related", related),
        ("fuse", fuse), ("extract", extract), ("temporal", temporal), ("answer", answer),
    ]:  # fmt: skip
        graph.add_node(name, fn)  # type: ignore[call-overload]
    graph.add_edge(START, "plan")
    graph.add_conditional_edges(
        "plan", after_plan, {"document": "document_entry", "semantic": "semantic"}
    )
    graph.add_conditional_edges("document_entry", after_plan, {"semantic": "semantic"})
    graph.add_edge("semantic", "hydrate")
    graph.add_edge("hydrate", "relationships")
    graph.add_edge("relationships", "related")
    graph.add_edge("related", "fuse")
    graph.add_edge("fuse", "extract")
    graph.add_edge("extract", "temporal")
    graph.add_edge("temporal", "answer")
    graph.add_edge("answer", END)
    return graph.compile()


async def _slow_watcher(run: _Run, started_ms_clock: Any) -> None:
    await run.deps.sleep(run.deps.limits.run_deadline_seconds)
    elapsed = int((run.deps.now() - started_ms_clock).total_seconds() * 1000)
    await run.rec.slow_warning(
        elapsed, running_step_id=run.current_step
    )  # không hủy lượt (FR-015a)


async def run_query(
    deps: Deps, query: str, *, as_of_date: Any = None, run_id: UUID | None = None
) -> RunDetail:
    run_id = run_id or uuid4()
    resolution = resolve_as_of(query, deps.clock, as_of_date)
    as_of, source = resolution.as_of_date, resolution.date_source
    created = deps.now()
    limits = deps.limits.model_dump()

    rec = TraceRecorder(run_id, deps.runs, now=deps.now, limits=limits)
    run = _Run(deps, rec, query, as_of_date, as_of, source)
    await deps.runs.save_run(
        RunSummary(
            run_id=run_id,
            query=query,
            as_of_date=as_of,
            date_source=source,
            status="running",
            created_at=created,
        )
    )
    await rec.run_started(query, as_of, source)
    watcher = asyncio.create_task(_slow_watcher(run, created))

    try:
        await _build_graph(run).ainvoke({})
        if run.answer is None or run.answer.answer is None:
            retried = await _retry_with_rewrite(run)
            if retried is not None:
                run = retried
        if run.answer is not None and run.answer.answer is not None:
            run.status = "succeeded"
        else:
            run.status = "failed"
            run.diag(
                "no_grounded_answer",
                run.current_agent,
                "không tạo được câu trả lời có căn cứ từ nguồn truy xuất",
                blocking=True,
            )
    except BudgetExceeded as exc:
        run.status = "budget_exhausted"
        run.diag(exc.resource, run.current_agent, exc.detail, blocking=True)
        run.answer, run.confidence = None, None
    except Exception as exc:
        run.status = "failed"
        run.diag(type(exc).__name__, run.current_agent, str(exc), blocking=True)
        run.answer, run.confidence = None, None
    finally:
        watcher.cancel()

    assert run.status is not None
    await rec.run_finished(run.status)
    finished = deps.now()
    duration_ms = int((finished - created).total_seconds() * 1000)
    detail = RunDetail(
        run_id=run_id, query=query, as_of_date=as_of, date_source=source, status=run.status,
        created_at=created, finished_at=finished, duration_ms=duration_ms,
        limits=limits, corpus_snapshot=deps.corpus_snapshot, answer=run.answer,
        confidence=run.confidence,
        diagnostics=run.diagnostics,
        retrieved_chunk_ids=(
            [c.chunk_id for c in run.fusion.context.document_chunks] if run.fusion else []
        ),
    )  # fmt: skip
    await deps.runs.save_detail(detail)
    for call_id, payload in rec.payloads().items():
        await deps.runs.save_tool_payload(run_id, call_id, payload)
    return detail
