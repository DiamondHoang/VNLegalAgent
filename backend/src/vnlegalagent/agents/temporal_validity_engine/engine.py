"""Temporal Validity: quy tắc xác định theo ngày, scope và lineage nguồn (FR-006, FR-008).

Chính sách (docs/architecture_design.tex, rule T01-T12):
- Ngày hết hiệu lực là ngày cuối còn hiệu lực.
  Mặc định theo kết quả test: scripts/agents/test_temporal_validity_engine.py.
- Khoảng hiệu lực đóng [start, end]: `ngay_het_hieu_luc` là NGÀY CUỐI CÙNG còn hiệu lực ("đến hết ngày X"); đối chiếu 807 văn bản
  trong corpus: 211/239 văn bản nêu "đến hết ngày X" lưu đúng X. Không còn hiệu lực từ ngày X+1 (ghi trong research.md D7).
- Ngày hết hiệu lực để trống là "chưa biết", không phải hiệu lực vĩnh viễn: nếu ảnh chụp cổng ghi đã
  hết hiệu lực mà thiếu ngày thì trả KHONG_XAC_DINH kèm `missing_effective_dates`.
- Ngày áp dụng của một thay đổi là `ngay_co_hieu_luc` của văn bản tác động
  (hợp đồng chưa có ngày riêng).
- Không bắc cầu máy móc: sự kiện của C chỉ tác động tới A khi C sửa đúng phần B đã dùng để sửa A.
- Hai sự kiện cùng ngày chồng phạm vi mà kết quả khác nhau: xung đột,
  không lấy thứ tự JSON làm thứ tự.
- Quan hệ thông tin không bao giờ sinh thay đổi, dù dữ liệu đầu vào có gán `changes`.
Kết quả không phụ thuộc thứ tự đầu vào (mọi danh sách được sắp xếp xác định).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from typing import Any

from vnlegalagent.agents.temporal_validity_engine.paths import canonical_path, is_ancestor, overlaps
from vnlegalagent.contracts.agents import (
    ChangeAction,
    ChangeNode,
    DocumentChangeTree,
    DocumentMetadata,
    DocumentValidityResult,
    HierarchyValidityResult,
    MissingEffectiveDate,
    RelationshipCategory,
    TemporalValidityRequest,
    ValidityConflict,
    ValidityDecision,
    ValidityStatus,
)

_RESTORE_UNKNOWN = "RESTORE_UNKNOWN"
_TEXT_ACTIONS = {
    ChangeAction.SUA_DOI_BO_SUNG,
    ChangeAction.THAY_THE,
    ChangeAction.DINH_CHINH,
}
_SUSPEND_ACTIONS = {ChangeAction.TAM_NGUNG_HIEU_LUC, ChangeAction.DINH_CHI_THI_HANH}
Scope = tuple[str, ...]


@dataclass(frozen=True)
class _Event:
    on: date
    action: str  # ChangeAction.value hoặc _RESTORE_UNKNOWN
    scope: Scope
    path: dict[str, Any] | None
    old: str | None
    new: str | None
    sources: tuple[str, ...]
    source_doc: str

    def key(self) -> tuple[Any, ...]:
        return (self.on, self.scope, self.action, self.old or "", self.new or "", self.sources)

    def effect(self) -> tuple[Any, ...]:
        return (self.action, self.scope, self.old, self.new)


def _parse_date(value: Any) -> date | None:
    if value is None or isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value))
    except ValueError:
        return None


def _norm_text(text: str) -> str:
    return " ".join(text.split())


class _Ctx:
    def __init__(self, request: TemporalValidityRequest) -> None:
        self.as_of = request.as_of_date
        rc = request.retrieval_context
        self.docs: dict[str, DocumentMetadata] = {d.id: d for d in rc.documents}
        self.tree_meta: dict[str, dict[str, Any]] = {}
        stack = list(rc.relationship_trees)
        for tree in stack:
            if tree.metadata:
                self.tree_meta.setdefault(tree.document_id, tree.metadata.model_dump())
        self._collect_node_meta([n for t in rc.relationship_trees for n in t.affected_by])
        # Văn bản tác động pháp lý lên gốc (cạnh vào): ngày có hiệu lực của chúng, để biết đã có hiệu lực chưa.
        self.amenders: dict[str, list[date | None]] = {}
        for tree in rc.relationship_trees:
            starts = self.amenders.setdefault(tree.document_id, [])
            for n in tree.affected_by:
                if n.changes_document and n.direction == "incoming":
                    starts.append(_parse_date(n.metadata.ngay_co_hieu_luc if n.metadata else None))
        self.chunks = {c.chunk_id: c for c in rc.document_chunks}
        self.missing: dict[tuple[str, tuple[str, ...]], set[str]] = {}
        self.unknown_scopes: dict[tuple[str, Scope], dict[str, Any] | None] = {}

    def _collect_node_meta(self, nodes: list[Any]) -> None:
        for n in nodes:
            if n.metadata:
                self.tree_meta.setdefault(n.document_id, n.metadata.model_dump())
            self._collect_node_meta(n.affected_by)

    def meta(self, doc_id: str) -> dict[str, Any] | None:
        if doc_id in self.docs:
            return self.docs[doc_id].model_dump()
        return self.tree_meta.get(doc_id)

    def start(self, doc_id: str) -> date | None:
        meta = self.meta(doc_id)
        return _parse_date(meta.get("ngay_co_hieu_luc")) if meta else None

    def note_missing(self, doc_id: str, fields: list[str], chunk_ids: Iterable[str]) -> None:
        self.missing.setdefault((doc_id, tuple(fields)), set()).update(chunk_ids)


def _baseline_status(ctx: _Ctx, doc_id: str) -> ValidityStatus:
    status = _date_status(ctx, doc_id)
    meta = ctx.meta(doc_id)
    snapshot = str((meta or {}).get("tinh_trang_hieu_luc") or "").casefold()
    if (
        status == ValidityStatus.CON_HIEU_LUC
        and "một phần" in snapshot
        and "hết hiệu lực" in snapshot
    ):
        # Hết một phần nghĩa là có văn bản khác sửa/thay thế một phần; chỉ tính khi nó đã có hiệu lực tại as_of.
        starts = ctx.amenders.get(doc_id)
        if (
            starts
        ):  # có văn bản sửa đổi trong đồ thị: đối chiếu ngày (thiếu ngày thì coi là đã có hiệu lực)
            applied = any(s is None or s <= ctx.as_of for s in starts)
            return ValidityStatus.HET_HIEU_LUC_MOT_PHAN if applied else ValidityStatus.CON_HIEU_LUC
        # Đồ thị không có văn bản sửa đổi nào: cột tình trạng là trạng thái HIỆN NAY, không cho biết hết một phần từ
        # khi nào. Không có bằng chứng có thay đổi hiệu lực trước as_of thì giữ CON_HIEU_LUC (đối chiếu nội dung văn bản
        # cho thấy các ca này đều là văn bản sửa đổi có hiệu lực SAU ngày hỏi; tin cột tình trạng sẽ sai cho mọi ngày hỏi quá khứ).
        return ValidityStatus.CON_HIEU_LUC
    return status


def _date_status(ctx: _Ctx, doc_id: str) -> ValidityStatus:
    meta = ctx.meta(doc_id)
    own_chunks = [c.chunk_id for c in ctx.chunks.values() if c.doc_id == doc_id]
    start = _parse_date(meta.get("ngay_co_hieu_luc")) if meta else None
    if start is None:
        ctx.note_missing(doc_id, ["ngay_co_hieu_luc"], own_chunks)
        snap = str((meta or {}).get("tinh_trang_hieu_luc") or "").casefold()
        end0 = _parse_date((meta or {}).get("ngay_het_hieu_luc"))
        if end0 is not None and ctx.as_of > end0:
            return (
                ValidityStatus.HET_HIEU_LUC_TOAN_BO
            )  # thiếu ngày bắt đầu nhưng ngày hết đã qua: chắc chắn đã hết hiệu lực
        if snap.startswith("còn hiệu lực") and (end0 is None or ctx.as_of <= end0):
            return (
                ValidityStatus.CON_HIEU_LUC
            )  # thiếu ngày bắt đầu: tin cột tình trạng "còn hiệu lực"
        return ValidityStatus.KHONG_XAC_DINH
    if ctx.as_of < start:
        return ValidityStatus.CHUA_CO_HIEU_LUC
    assert meta is not None
    end = _parse_date(meta.get("ngay_het_hieu_luc"))
    if end is not None:
        expired = ctx.as_of > end
        return ValidityStatus.HET_HIEU_LUC_TOAN_BO if expired else ValidityStatus.CON_HIEU_LUC
    # Không có ngày hết hiệu lực: dựa vào cột "tình trạng hiệu lực" của Postgres ("một phần" xử lý ở _baseline_status).
    snapshot = str(meta.get("tinh_trang_hieu_luc") or "").casefold()
    if "hết hiệu lực" in snapshot and "một phần" not in snapshot:
        return ValidityStatus.HET_HIEU_LUC_TOAN_BO
    if "ngưng hiệu lực" in snapshot or "tạm ngưng" in snapshot:
        return ValidityStatus.TAM_NGUNG_HIEU_LUC
    return ValidityStatus.CON_HIEU_LUC


def _events_from_node(node: ChangeNode, target: str, ctx: _Ctx) -> list[_Event]:
    """Sự kiện do node.document_id tác động lên `target`, kèm sự kiện dẫn xuất qua lineage."""
    own: list[_Event] = []
    # nút outgoing: văn bản cha tác động lên nút (không phải nút tác động lên `target`), không sinh sự kiện cho `target`
    legal = (
        node.category == RelationshipCategory.LEGAL_EFFECT
        and node.changes_document
        and node.direction == "incoming"
    )
    if legal:
        start = ctx.start(node.document_id)
        for ch in node.changes:
            scope = canonical_path(ch.target_hierarchy_path)
            if start is None:
                ctx.note_missing(node.document_id, ["ngay_co_hieu_luc"], ch.source_chunk_ids)
                ctx.unknown_scopes[(target, scope)] = ch.target_hierarchy_path
                continue
            own.append(
                _Event(
                    start,
                    ch.action.value,
                    scope,
                    ch.target_hierarchy_path,
                    ch.old_text,
                    ch.new_text,
                    tuple(ch.source_chunk_ids),
                    node.document_id,
                )
            )
    derived: list[_Event] = []
    for child in node.affected_by:
        for ce in _events_from_node(child, node.document_id, ctx):
            for be in own:
                link = _derive(ce, be, node.document_id, ctx)
                if link is not None:
                    derived.append(link)
    return own + derived


def _derive(ce: _Event, be: _Event, middle_doc: str, ctx: _Ctx) -> _Event | None:
    """Sự kiện của C (ce) lên B có làm đổi phần B đã dùng để sửa A (be) hay không."""
    if be.new is None or be.action == _RESTORE_UNKNOWN:
        return None
    own_scopes = {
        canonical_path(ctx.chunks[c].hierarchy_path)
        for c in be.sources
        if c in ctx.chunks and ctx.chunks[c].doc_id == middle_doc
    }
    if not any(ce.scope == s or ce.scope == () for s in own_scopes):
        return None  # C sửa phần khác của B: A giữ phiên bản đã nhận từ B
    sources = tuple(dict.fromkeys(be.sources + ce.sources))
    if ce.action in {a.value for a in _TEXT_ACTIONS}:
        if ce.old is not None:
            if _norm_text(ce.old) not in _norm_text(be.new):
                return None  # cụm bị sửa không nằm trong phần B đã sửa A
            new = _norm_text(be.new).replace(_norm_text(ce.old), ce.new or "", 1)
        elif ce.new is not None:
            new = ce.new
        else:
            return None
        return _Event(
            ce.on,
            ChangeAction.SUA_DOI_BO_SUNG.value,
            be.scope,
            be.path,
            be.new,
            new,
            sources,
            ce.source_doc,
        )
    if ce.action == ChangeAction.BO_SUNG.value:
        return None  # bổ sung vào B không chứng minh thay đổi phần đã sửa A
    return _Event(ce.on, _RESTORE_UNKNOWN, be.scope, be.path, None, None, sources, ce.source_doc)


def _active(events: list[_Event], as_of: date) -> list[_Event]:
    return sorted((e for e in events if e.on <= as_of), key=_Event.key)


def _find_conflicts(doc_id: str, active: list[_Event]) -> tuple[list[ValidityConflict], set[Scope]]:
    conflicts: dict[tuple[str, ...], ValidityConflict] = {}
    conflicted: set[Scope] = set()
    for i, a in enumerate(active):
        for b in active[i + 1 :]:
            if a.on != b.on or not overlaps(a.scope, b.scope) or a.effect() == b.effect():
                continue
            sources = tuple(sorted(set(a.sources) | set(b.sources)))
            conflicts.setdefault(
                sources,
                ValidityConflict(
                    doc_id=doc_id,
                    hierarchy_path=a.path if len(a.scope) >= len(b.scope) else b.path,
                    source_chunk_ids=list(sources),
                    reason=(
                        f"hai nguồn ({a.source_doc}, {b.source_doc}) cùng ngày {a.on.isoformat()} "
                        "tác động chồng phạm vi và không có thứ tự ưu tiên"
                    ),
                ),
            )
            conflicted.update({a.scope, b.scope})
    return [conflicts[k] for k in sorted(conflicts)], conflicted


def _resolve_scope(
    ctx: _Ctx, doc_id: str, scope: Scope, events: list[_Event], base_ok: ValidityStatus
) -> tuple[HierarchyValidityResult | None, list[ValidityConflict]]:
    here = [e for e in events if e.scope == scope]
    path = next((e.path for e in sorted(here, key=_Event.key) if e.path), None)
    if path is None:
        path = ctx.unknown_scopes.get((doc_id, scope)) or {}
    own_chunks = [c for c in ctx.chunks.values() if c.doc_id == doc_id]
    base_chunk = min(
        (c for c in own_chunks if canonical_path(c.hierarchy_path) == scope),
        key=lambda c: c.chunk_id,
        default=None,
    )  # fmt: skip
    meta_start = ctx.start(doc_id)
    pending = sorted(e.on for e in here if e.on > ctx.as_of)

    def result(
        status: ValidityStatus, text: str | None, vfrom: date | None, applied: list[str]
    ) -> HierarchyValidityResult:
        return HierarchyValidityResult(
            doc_id=doc_id, hierarchy_path=path, status=status, effective_text=text,
            valid_from=vfrom, valid_to=pending[0] if pending else None,
            applied_source_chunk_ids=list(dict.fromkeys(applied)),
        )  # fmt: skip

    baseline_text = base_chunk.content_text if base_chunk else None
    applied: list[str] = [base_chunk.chunk_id] if base_chunk else []
    if base_ok not in (
        ValidityStatus.CON_HIEU_LUC,
        ValidityStatus.HET_HIEU_LUC_MOT_PHAN,
    ):  # "một phần" vẫn còn điều khoản hiệu lực để áp thay đổi
        return result(base_ok, baseline_text, None, applied), []
    if (doc_id, scope) in ctx.unknown_scopes:
        return result(ValidityStatus.KHONG_XAC_DINH, None, None, applied), []

    status = ValidityStatus.CON_HIEU_LUC
    text = baseline_text
    vfrom = meta_start
    conflicts: list[ValidityConflict] = []
    for e in _active(here, ctx.as_of):
        sources = list(e.sources)
        if e.action == _RESTORE_UNKNOWN:
            conflicts.append(
                ValidityConflict(
                    doc_id=doc_id, hierarchy_path=path or None, source_chunk_ids=sources,
                    reason="phần văn bản sửa đổi đã bị bãi bỏ/ngưng nhưng nguồn không nói hậu quả "
                           "cho văn bản gốc; việc phục hồi quy định ban đầu chưa xác định",
                )
            )  # fmt: skip
            return result(ValidityStatus.KHONG_XAC_DINH, None, e.on, applied + sources), conflicts
        action = ChangeAction(e.action)
        if action in _TEXT_ACTIONS:
            if e.new is None:
                # Thay đổi đã có hiệu lực nhưng nguồn không cung cấp văn bản mới: điều khoản VẪN còn hiệu lực, chỉ là chưa biết
                # nội dung hiện hành (effective_text = None); không coi là xung đột và không đoán nội dung.
                text = None
                vfrom = e.on
                applied += sources
                continue
            if e.old is None or text is None or _norm_text(e.old) == _norm_text(text):
                text = e.new
            elif _norm_text(e.old) in _norm_text(text):
                text = _norm_text(text).replace(_norm_text(e.old), e.new, 1)
            else:
                conflicts.append(
                    _conflict(
                        doc_id,
                        path,
                        sources,
                        "old_text không khớp văn bản hiện hành tại phạm vi này",
                    )
                )
                return result(
                    ValidityStatus.KHONG_XAC_DINH, None, e.on, applied + sources
                ), conflicts
        elif action == ChangeAction.BO_SUNG:
            text = e.new if text is None else f"{text} {e.new}" if e.new else text
        elif action == ChangeAction.BAI_BO:
            status, text = ValidityStatus.HET_HIEU_LUC_TOAN_BO, None
        elif action in _SUSPEND_ACTIONS and status == ValidityStatus.CON_HIEU_LUC:
            status = (
                ValidityStatus.TAM_NGUNG_HIEU_LUC
            )  # không suy tự phục hồi khi thiếu điều kiện kết thúc
        vfrom = e.on
        applied += sources
    for e in ctx_active_ancestors(events, scope, ctx.as_of):
        if status == ValidityStatus.CON_HIEU_LUC:
            status = _ancestor_status(e)
    return result(status, text, vfrom, applied), conflicts


def ctx_active_ancestors(events: list[_Event], scope: Scope, as_of: date) -> list[_Event]:
    return [e for e in _active(events, as_of) if is_ancestor(e.scope, scope)]


def _ancestor_status(e: _Event) -> ValidityStatus:
    if e.action in (ChangeAction.BAI_BO.value, ChangeAction.THAY_THE.value):
        return ValidityStatus.HET_HIEU_LUC_TOAN_BO
    if e.action in {a.value for a in _SUSPEND_ACTIONS}:
        return ValidityStatus.TAM_NGUNG_HIEU_LUC
    return ValidityStatus.CON_HIEU_LUC


def _conflict(
    doc_id: str, path: dict[str, Any] | None, sources: list[str], reason: str
) -> ValidityConflict:
    return ValidityConflict(
        doc_id=doc_id, hierarchy_path=path or None, source_chunk_ids=sources, reason=reason
    )


def _document_status(
    base: ValidityStatus,
    events: list[_Event],
    as_of: date,
    unknown_scoped: bool,
    conflicts: list[ValidityConflict],
) -> tuple[ValidityStatus, list[ValidityConflict]]:
    """Trạng thái cấp văn bản từ trạng thái nền và các sự kiện đang có hiệu lực."""
    active = _active(events, as_of)
    whole = [e for e in active if e.scope == ()]
    if base == ValidityStatus.HET_HIEU_LUC_MOT_PHAN:
        # Đã bị sửa một phần mà sau đó bị bãi bỏ/thay thế toàn văn bản thì hết hiệu lực toàn bộ.
        if any(e.action in (ChangeAction.BAI_BO.value, ChangeAction.THAY_THE.value) for e in whole):
            return ValidityStatus.HET_HIEU_LUC_TOAN_BO, conflicts
        return base, conflicts
    if base != ValidityStatus.CON_HIEU_LUC:
        return base, conflicts
    for e in whole:
        if e.action in (ChangeAction.BAI_BO.value, ChangeAction.THAY_THE.value):
            return ValidityStatus.HET_HIEU_LUC_TOAN_BO, conflicts
    for e in whole:
        if e.action in {a.value for a in _SUSPEND_ACTIONS}:
            return ValidityStatus.TAM_NGUNG_HIEU_LUC, conflicts
    for e in (
        whole
    ):  # sửa/bổ sung/đính chính toàn văn chưa được hỗ trợ (T09): không chọn hành vi gần giống
        conflicts = [
            *conflicts,
            _conflict(
                "",
                e.path,
                list(e.sources),
                f"hành động {e.action} với phạm vi toàn văn bản chưa được hỗ trợ",
            ),
        ]
        return ValidityStatus.KHONG_XAC_DINH, conflicts
    if (
        any(e.action != ChangeAction.DINH_CHINH.value for e in active) or unknown_scoped
    ):  # đính chính chỉ sửa câu chữ, không làm hết hiệu lực một phần
        return ValidityStatus.HET_HIEU_LUC_MOT_PHAN, conflicts
    return ValidityStatus.CON_HIEU_LUC, conflicts


def _roots(trees: list[DocumentChangeTree]) -> list[DocumentChangeTree]:
    return sorted(trees, key=lambda t: t.document_id)


def run_temporal_rule_engine(request: TemporalValidityRequest) -> ValidityDecision:
    """Tính hiệu lực với ngày hết hiệu lực là ngày cuối còn hiệu lực."""
    ctx = _Ctx(request)
    rc = request.retrieval_context

    base: dict[str, ValidityStatus] = {}
    order: list[str] = [d.id for d in rc.documents]
    for doc_id in order:
        base[doc_id] = _baseline_status(ctx, doc_id)

    events_by_root: dict[str, list[_Event]] = {}
    for tree in _roots(request.document_changes.document_change_trees):
        events = events_by_root.setdefault(tree.document_id, [])
        for node in tree.affected_by:
            events.extend(_events_from_node(node, tree.document_id, ctx))
        if tree.document_id not in base:
            base[tree.document_id] = _baseline_status(ctx, tree.document_id)

    hierarchy: list[HierarchyValidityResult] = []
    conflicts: list[ValidityConflict] = []
    doc_status: dict[str, ValidityStatus] = dict(base)
    for doc_id in sorted(events_by_root):
        events = events_by_root[doc_id]
        found, conflicted = _find_conflicts(doc_id, _active(events, ctx.as_of))
        conflicts.extend(found)
        scopes = sorted(
            {e.scope for e in events if e.scope != ()}
            | {s for (d, s) in ctx.unknown_scopes if d == doc_id and s != ()}
        )
        local_conflicts: list[ValidityConflict] = []
        for scope in scopes:
            if scope in conflicted:
                path = next((e.path for e in events if e.scope == scope and e.path), None) or {}
                hierarchy.append(
                    HierarchyValidityResult(
                        doc_id=doc_id,
                        hierarchy_path=path,
                        status=ValidityStatus.KHONG_XAC_DINH,
                        effective_text=None,
                        valid_from=None,
                        valid_to=None,
                        applied_source_chunk_ids=[],
                    )
                )
                continue
            res, new_conflicts = _resolve_scope(ctx, doc_id, scope, events, base[doc_id])
            if res is not None:
                hierarchy.append(res)
            local_conflicts.extend(new_conflicts)
        conflicts.extend(local_conflicts)
        unknown_scoped = bool(conflicted) or any(d == doc_id for (d, _) in ctx.unknown_scopes)
        status, extra = _document_status(base[doc_id], events, ctx.as_of, unknown_scoped, [])
        for c in extra:
            conflicts.append(c.model_copy(update={"doc_id": doc_id}))
        doc_status[doc_id] = status

    missing = [
        MissingEffectiveDate(
            doc_id=doc_id, source_chunk_ids=sorted(ids), missing_fields=list(fields),
            reason=f"thiếu {', '.join(fields)} nên không xác định được thứ tự/hiệu lực",
        )
        for (doc_id, fields), ids in sorted(ctx.missing.items())
    ]  # fmt: skip
    return ValidityDecision(
        as_of_date=ctx.as_of,
        document_results=[DocumentValidityResult(doc_id=d, status=doc_status[d]) for d in order],
        hierarchy_results=sorted(
            hierarchy, key=lambda h: (h.doc_id, canonical_path(h.hierarchy_path))
        ),
        conflicts=conflicts,
        missing_effective_dates=missing,
    )
