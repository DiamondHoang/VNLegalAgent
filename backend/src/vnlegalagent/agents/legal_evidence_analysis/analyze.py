"""Trích xuất thay đổi có cấu trúc từ văn bản tác động (FR-005..FR-007, FR-008).

LLM chỉ đọc đoạn đã cấp và điền `ExtractedChanges`; việc dựng cây, loại quan hệ, nguồn và kiểm tra
văn bản bám nguồn do mã làm. LLM không quyết hiệu lực (đó là việc của temporal rule engine).
"""

from __future__ import annotations

import difflib
import json
import re
import unicodedata
from typing import Any, cast

from pydantic import BaseModel, Field, ValidationError, field_validator

from vnlegalagent.agents.legal_evidence_analysis.source_spans import (
    amendment_summary_path,
    article_header,
    continued_replacement,
    directive_path,
    explicit_locator_path,
    names_target_in_heading,
    path_matches,
    repeal_list_article_path,
    repealed_article_paths,
    repealed_chapter_paths,
    repealed_clause_paths,
    repealed_listed_paths,
    repealed_single_article_path,
    replacement_text,
    substitution_text,
    unclosed_replacement_text,
    unnumbered_clause_addition,
)
from vnlegalagent.agents.temporal_validity_engine.paths import canonical_path
from vnlegalagent.contracts.agents import (
    Change,
    ChangeAction,
    ChangeNode,
    DocumentChangeResult,
    DocumentChangeTree,
    RelationshipCategory,
    RelationshipNode,
    RetrievalContext,
    ScoredDocumentChunk,
)
from vnlegalagent.contracts.runs import Diagnostic
from vnlegalagent.ports.llm import LlmClient

_STAGE = "legal_evidence"
DEFAULT_MAX_BATCHES = 5  # số lần gọi LLM tối đa mỗi lượt cho trích xuất

_PROMPT = """Bạn trích xuất thay đổi pháp lý có cấu trúc.
Chỉ đọc các đoạn văn bản dưới đây, không suy đoán.
Mỗi cặp là: văn bản TÁC ĐỘNG -> văn bản BỊ TÁC ĐỘNG, kèm loại quan hệ.

Các cặp cần xét:
{pairs}

Các đoạn văn bản (mã trong ngoặc vuông):
{chunks}

Với mỗi hành động thay đổi có thật trong đoạn của văn bản tác động, trả một `changes[]` gồm:
`source_doc_id`, `target_doc_id`, `action` (trùng loại quan hệ của cặp), `target_hierarchy_path`
(cây nhãn của đơn vị bị tác động, ví dụ
{{"điều": {{"nhãn": "Điều 5", "khoản": {{"nhãn": "Khoản 1"}}}}}}; null nếu tác động toàn văn bản),
`old_text` và `new_text` (trích NGUYÊN VĂN từ đầu phạm vi thay đổi; null nếu code có thể lấy từ chỉ thị rõ ràng hoặc không có nguồn),
`source_chunk_ids` (mã các đoạn làm căn cứ, gồm đoạn của văn bản tác động).
Phân biệt vị trí BỊ SỬA với vị trí đoạn trong văn bản TÁC ĐỘNG. Đọc tiêu đề trong hierarchy
để khôi phục Điều bị sửa khi thân đoạn chỉ ghi khoản/điểm. Không lấy điều/khoản dẫn chiếu
bên trong nội dung mới làm vị trí bị sửa. Mỗi vị trí bị sửa là một thay đổi riêng.
Chỉ với chỉ thị thật (Bỏ/Sửa/Bổ sung...): nếu ghi "X được sửa đổi tại khoản N Điều M của văn bản BỊ TÁC ĐỘNG", vị trí bị sửa là Điều M/Khoản N đó, không phải điều của X. Câu dẫn chiếu ("theo quy định tại...") không phải thay đổi.
Liệt kê đủ từng khoản/điểm khi chỉ thị liệt kê nhiều vị trí. Ghép từng nội dung mới với đúng vị trí.
Nếu câu ghi “sửa đổi khoản ... như sau”, bắt đầu new_text ngay sau dấu mở trích dẫn,
kể cả số thứ tự và câu dẫn thuộc khoản. Giữ đủ mã đoạn nguồn chứa nội dung đó.
old_text lấy từ văn bản BỊ TÁC ĐỘNG ở vị trí bị sửa hoặc cụm cũ được trích trong chỉ thị;
new_text lấy từ phần nội dung thay thế của văn bản TÁC ĐỘNG. Không sao chép new_text sang old_text.
Nếu chưa thấy nội dung cũ thì để null; không suy đoán. Không tạo thay đổi toàn văn bản chỉ từ
tiêu đề chung "sửa đổi một số điều" nếu chỉ thị cụ thể ở các đoạn khác.
Không tạo thay đổi nếu đoạn không nêu hành động rõ ràng; trả `changes` rỗng.
"""


class ExtractedChange(BaseModel):
    source_doc_id: str
    target_doc_id: str
    action: ChangeAction
    target_hierarchy_path: dict[str, Any] | None = None
    old_text: str | None = None
    new_text: str | None = None
    source_chunk_ids: list[str] = Field(default_factory=list)


_CHANGE_KEYS = (
    "source_doc_id",
    "target_doc_id",
    "action",
    "target_hierarchy_path",
    "old_text",
    "new_text",
    "source_chunk_ids",
)
_CARRIED_KEYS = ("old_text", "new_text", "source_chunk_ids")


def _unnest_change(item: Any) -> list[Any]:
    """Model nhỏ hay thiếu một dấu `}` nên các trường sau `target_hierarchy_path` (old_text, new_text,
    source_chunk_ids, rồi cả thay đổi kế tiếp) rơi vào BÊN TRONG vị trí. Tách lại: vị trí chỉ giữ nhãn cấp,
    các trường lọt vào được trả về đúng chỗ, thay đổi lồng bên trong thành phần tử riêng."""
    path = item.get("target_hierarchy_path") if isinstance(item, dict) else None
    if not isinstance(path, dict) or not any(k in path for k in _CHANGE_KEYS):
        return [item]
    outer = dict(item)
    clean = {k: v for k, v in path.items() if k not in _CHANGE_KEYS}
    outer["target_hierarchy_path"] = clean or None
    for key in _CARRIED_KEYS:
        if key in path and not outer.get(key):
            outer[key] = path[key]
    out = [outer]
    if "source_doc_id" in path and "action" in path:
        out += _unnest_change({k: path[k] for k in _CHANGE_KEYS if k in path})
    return out


class ExtractedChanges(BaseModel):
    changes: list[ExtractedChange] = Field(default_factory=list)

    @field_validator("changes", mode="before")
    @classmethod
    def _drop_incomplete_items(cls, value: Any) -> Any:
        """LLM hay để lại một phần tử cụt ở cuối danh sách: bỏ phần tử đó, giữ các phần tử đủ."""
        if not isinstance(value, list):
            return value
        kept: list[Any] = []
        for item in [part for raw in value for part in _unnest_change(raw)]:
            if isinstance(item, ExtractedChange):
                kept.append(item)
                continue
            try:
                kept.append(ExtractedChange.model_validate(item))
            except ValidationError:
                continue
        return kept


class LegalEvidenceResult(BaseModel):
    changes: DocumentChangeResult
    diagnostics: list[Diagnostic] = Field(default_factory=list)


def _norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def _is_legal(node: RelationshipNode) -> bool:
    return node.category == RelationshipCategory.LEGAL_EFFECT and node.changes_document


def _pair_key(node: RelationshipNode, parent: str) -> tuple[str, str]:
    """(văn bản tác động, văn bản bị tác động) của cạnh `parent`-`node`. Nút `incoming`: nút tác động lên văn bản cha;
    nút `outgoing`: văn bản cha tác động lên nút (cạnh đi từ gốc ra), nên chiều đảo lại."""
    return (
        (parent, node.document_id) if node.direction == "outgoing" else (node.document_id, parent)
    )


def _collect_pairs(
    nodes: list[RelationshipNode], parent: str, out: dict[tuple[str, str], RelationshipNode]
) -> None:
    for node in nodes:
        if _is_legal(node):
            out.setdefault(_pair_key(node, parent), node)
        _collect_pairs(node.affected_by, node.document_id, out)


def _diag(code: str, detail: str, ids: list[str]) -> Diagnostic:
    return Diagnostic(code=code, stage=_STAGE, source_ids=ids, detail=detail, blocking=False)


_ACTION_MARKERS = ("sửa đổi", "bổ sung", "thay thế", "bãi bỏ", "thay cụm từ", "bỏ cụm từ")


def _compact(text: str) -> str:
    return "".join(unicodedata.normalize("NFC", text).casefold().split())


_EVIDENCE_MARKERS = (*_ACTION_MARKERS, "thay khoản", "thay điều", "thay điểm", "thay từ", "bỏ từ", "hết hiệu lực",
                     "đình chỉ", "tạm ngừng", "hủy bỏ", "thay đổi")  # fmt: skip
_COMPACT_MARKERS = tuple(_compact(m) for m in _EVIDENCE_MARKERS)


def _is_preamble(chunk: ScoredDocumentChunk) -> bool:
    """Đoạn căn cứ ban hành ("Căn cứ ...") nhắc nhiều số hiệu và từ "sửa đổi" nhưng không phải hành động thay đổi."""
    text = _norm(chunk.content_text)
    return (
        text.startswith("căn cứ") or text.count("căn cứ ") >= 2
    ) and not _ISSUE_DIRECTIVE.search(text)


def _evidence_score(chunk: ScoredDocumentChunk, target_numbers: set[str]) -> int:
    """2 = nhắc số hiệu văn bản bị tác động; 1 = có từ chỉ hành động; 0 = không (hoặc là đoạn căn cứ ban hành)."""
    if _is_preamble(chunk):
        return 0
    # Tiêu đề trong hierarchy (vd. "Điều 1. Sửa đổi khoản 2 Điều 2 Quyết định số X") cũng là bằng chứng.
    text = _compact(
        chunk.content_text + " " + json.dumps(chunk.hierarchy_path or {}, ensure_ascii=False)
    )
    if any(n and n in text for n in target_numbers):
        return 2
    return 1 if any(m in text for m in _COMPACT_MARKERS) else 0


def _render(chunks: list[ScoredDocumentChunk]) -> tuple[str, set[str]]:
    """Đưa toàn bộ đoạn vào prompt, không cắt."""
    lines = [
        f"[{c.chunk_id}] (văn bản {c.doc_id}) hierarchy={json.dumps(c.hierarchy_path, ensure_ascii=False)}\n{c.content_text}"
        for c in chunks
    ]
    return "\n".join(lines), {c.chunk_id for c in chunks}


def _resolve_doc(
    raw: str,
    known: dict[str, str],
    chunk_doc: dict[str, str],
    number_doc: dict[str, str],
) -> str | None:
    """Đưa một mã văn bản LLM trả về (có thể sai) về đúng mã văn bản đã xét; None nếu không chắc.
    Các lỗi thấy trong thực tế: trả mã đoạn thay mã văn bản, trả số ký hiệu (68/2026/NĐ-CP),
    sai/thiếu vài ký tự của mã, kèm chữ thừa ("Article 185254")."""
    r = _norm(raw)
    if not r:
        return None
    if r in known:
        return known[r]
    if (doc := chunk_doc.get(raw.strip())) and doc in known.values():
        return doc
    if (doc := number_doc.get(r)) and doc in known.values():
        return doc
    inside = {known[k] for k in known if len(k) >= 4 and k in r}
    if len(inside) == 1:
        return next(iter(inside))
    close = difflib.get_close_matches(r, list(known), n=2, cutoff=0.85)
    if close:
        ratios = [difflib.SequenceMatcher(None, r, c).ratio() for c in close]
        if len(close) == 1 or ratios[0] - ratios[1] >= 0.05:
            return known[close[0]]
    return None


def _repair_pair(
    change: ExtractedChange,
    pairs: dict[tuple[str, str], RelationshipNode],
    chunk_doc: dict[str, str],
    number_doc: dict[str, str],
    real_docs: set[str],
) -> ExtractedChange:
    """Sửa mã văn bản sai của LLM về một cặp đã xét, chỉ khi kết quả duy nhất. Các kiểm tra bám
    nguồn trong `_validate` vẫn áp dụng (đoạn căn cứ phải thuộc văn bản tác động, văn bản trích
    phải có nguyên văn trong đoạn), nên sửa nhầm cặp vẫn bị loại."""
    if (change.source_doc_id, change.target_doc_id) in pairs:
        return change
    known = {_norm(d): d for pair in pairs for d in pair}
    src = _resolve_doc(change.source_doc_id, known, chunk_doc, number_doc)
    tgt = _resolve_doc(change.target_doc_id, known, chunk_doc, number_doc)
    action = change.action.value
    fixed: tuple[str, str] | None = None
    if src and tgt:
        if (src, tgt) in pairs:
            fixed = (src, tgt)
        elif (tgt, src) in pairs and pairs[(tgt, src)].relationship.value == action:
            fixed = (tgt, src)  # LLM đảo chiều tác động
    elif src or tgt:  # một vế hỏng (placeholder...): hoàn thiện từ vế còn lại nếu chỉ có một cặp
        raw_bad = change.target_doc_id if src else change.source_doc_id
        if _norm(raw_bad) in real_docs:
            return change  # vế kia là văn bản thật nhưng không có cạnh hiệu lực: không đoán
        side = 0 if src else 1
        known_side = src or tgt
        cands = [
            p for p in pairs if p[side] == known_side and pairs[p].relationship.value == action
        ]
        if len(cands) == 1:
            fixed = cands[0]
    if fixed is None:
        return change  # không nhận ra được: giữ nguyên để _validate báo unknown_pair
    return change.model_copy(update={"source_doc_id": fixed[0], "target_doc_id": fixed[1]})


_TEXT_OPTIONAL_ACTIONS = frozenset(
    {ChangeAction.BAI_BO, ChangeAction.DINH_CHI_THI_HANH, ChangeAction.TAM_NGUNG_HIEU_LUC}
)  # bãi bỏ/đình chỉ/tạm ngừng: bản chất là hành động, không cần cụm từ cũ/mới
_ELLIPSIS = re.compile(r"\.{3,}|…")


def _cut_path(path: dict[str, Any], depth: int) -> dict[str, Any]:
    """Cắt cây nhãn vị trí xuống `depth` cấp đầu (điều -> khoản -> điểm...)."""
    out: dict[str, Any] = {}
    for key, value in path.items():
        if isinstance(value, dict) and "nhãn" in value:
            node: dict[str, Any] = {"nhãn": value["nhãn"]}
            if depth > 1:
                node.update(_cut_path(value, depth - 1))
            out[key] = node
    return out


def _target_provisions(
    chunks: dict[str, ScoredDocumentChunk], target_doc_id: str, path: dict[str, Any] | None
) -> list[ScoredDocumentChunk]:
    """Điều khoản của văn bản BỊ SỬA tại `path`; nếu không có đoạn riêng thì lùi dần lên điều khoản cha gần nhất
    (vd. không có đoạn "Điểm c" thì lấy đoạn "Khoản 1"). Trả [] nếu không xác định duy nhất."""
    if not path:
        return []
    for depth in range(len(canonical_path(path)), 0, -1):
        found = [
            c
            for c in chunks.values()
            if c.doc_id == target_doc_id and path_matches(c, _cut_path(path, depth))
        ]
        if len(found) == 1:
            return found
        if found:
            return []  # nhiều đoạn cùng vị trí: không đoán
    return []


_LEVEL_ORDER = ("chương", "mục", "tiểu_mục", "điều", "khoản", "điểm", "tiết")


def _strip_row_levels(path: Any) -> Any:
    """Bỏ cấp "Số thứ tự N" (dòng trong biểu/phụ lục): vị trí chuẩn dừng ở điều/khoản/điểm chứa biểu."""
    if not isinstance(path, dict):
        return path
    out: dict[str, Any] = {}
    for level, node in path.items():
        if isinstance(node, dict) and str(node.get("nhãn", "")).casefold().startswith("số thứ tự"):
            continue
        out[level] = _strip_row_levels(node) if isinstance(node, dict) else node
    return out


def _nest_flat_path(path: dict[str, Any] | None) -> dict[str, Any] | None:
    """LLM đôi khi trả các cấp ngang hàng ({"điều": …, "khoản": …}) thay vì lồng nhau: lồng lại theo thứ tự cấp."""
    if not isinstance(path, dict) or len(path) < 2 or not set(path) <= set(_LEVEL_ORDER):
        return path
    if not all(isinstance(v, dict) and isinstance(v.get("nhãn"), str) for v in path.values()):
        return path
    nested: dict[str, Any] = {}
    cursor = nested
    for level in _LEVEL_ORDER:
        if level in path:
            cursor[level] = {k: v for k, v in path[level].items() if k == "nhãn" or k == "tiêu_đề"}
            cursor = cursor[level]
    return nested


def _complete_from_sources(
    change: ExtractedChange,
    chunks: dict[str, ScoredDocumentChunk],
    target_number: str | None = None,
) -> ExtractedChange:
    """Fill literal spans using a unique cited directive and matching target provision."""
    if (
        nested := _nest_flat_path(_strip_row_levels(change.target_hierarchy_path))
    ) != change.target_hierarchy_path:
        change = change.model_copy(update={"target_hierarchy_path": nested})
    sources = [
        chunks[cid]
        for cid in change.source_chunk_ids
        if cid in chunks and chunks[cid].doc_id == change.source_doc_id
    ]
    if not sources:
        return change
    update: dict[str, Any] = {}
    paths = {
        json.dumps(path, ensure_ascii=False, sort_keys=True): path
        for chunk in sources
        if (
            path := directive_path(
                chunk, target_number, repeal=change.action == ChangeAction.BAI_BO
            )
        )
        is not None
    }
    if len(paths) == 1:
        inferred = next(iter(paths.values()))
        inferred_labels = canonical_path(inferred)
        existing_labels = canonical_path(change.target_hierarchy_path)
        # A heading naming only an Article must not erase a more specific,
        # compatible clause/point identified in its body.
        existing_provision = tuple(
            label.casefold()
            for label in existing_labels
            if label.casefold().startswith(("điều ", "khoản ", "điểm "))
        )
        inferred_provision = tuple(label.casefold() for label in inferred_labels)
        # A bare heading can identify the article while leaving its affected clauses unnamed.
        heading_only = (
            len(sources) == 1
            and not change.old_text
            and not change.new_text
            and amendment_summary_path(sources[0]) is not None
        )
        if heading_only or existing_provision[: len(inferred_provision)] != inferred_provision:
            update["target_hierarchy_path"] = inferred
    if change.action == ChangeAction.BAI_BO and target_number and len(sources) == 1:
        listed = repeal_list_article_path(sources[0], target_number)
        if listed is not None:
            update["target_hierarchy_path"] = listed
    if len(sources) == 1 and len(paths) == 1:
        inferred = next(iter(paths.values()))
        labels = [label.casefold() for label in canonical_path(inferred)]
        head = sources[0].content_text.lstrip().casefold()
        # Chỉ thị ghi rõ cả điều (không có khoản/điểm) thì không để LLM thêm khoản/điểm lấy từ vị trí đoạn:
        # "Bổ sung 01 khoản tại Điều 4", hoặc "Điều 1 Quyết định số … hết hiệu lực".
        if len(labels) == 1 and (
            re.match(
                r"bổ sung\s+\d+\s+(?:khoản|điểm)\s+(?:tại|vào)\s+" + re.escape(labels[0]), head
            )
            or (change.action == ChangeAction.BAI_BO and head.startswith(labels[0] + " "))
        ):
            update["target_hierarchy_path"] = inferred
    path = update.get("target_hierarchy_path", change.target_hierarchy_path)
    targets = _target_provisions(chunks, change.target_doc_id, path)
    citations = list(change.source_chunk_ids)
    substitutions = {value for c in sources if (value := substitution_text(c)) is not None}
    if len(substitutions) == 1 and change.action not in _TEXT_OPTIONAL_ACTIONS:
        phrase_old, phrase_new = next(iter(substitutions))
        update["new_text"] = phrase_new
        # old_text là nội dung điều khoản của văn bản BỊ SỬA chứa cụm từ bị thay (nếu tìm được duy nhất), không chỉ cụm từ.
        holders = [c for c in targets if _quoted_in(phrase_old, _norm(c.content_text))]
        if len(holders) == 1:
            update["old_text"] = holders[0].content_text
            if holders[0].chunk_id not in citations:
                citations.append(holders[0].chunk_id)
        else:
            update["old_text"] = phrase_old
    else:
        # Keep a supplied excerpt only if it belongs to the resolved target.
        old = change.old_text
        matching = [c for c in targets if old and _quoted_in(old, _norm(c.content_text))]
        if (
            len(targets) == 1
        ):  # old_text là nội dung điều khoản của văn bản BỊ SỬA, tra theo vị trí (không dùng LLM)
            update["old_text"] = targets[0].content_text
            matching = targets
        if len(matching) == 1 and matching[0].chunk_id not in citations:
            citations.append(matching[0].chunk_id)
        if change.action not in _TEXT_OPTIONAL_ACTIONS:
            replacements = {text for c in sources if (text := replacement_text(c)) is not None}
            if len(replacements) == 1:
                update["new_text"] = next(iter(replacements))
            elif not replacements:
                # Không có new_text (LLM bỏ trống hoặc bị loại vì không nguyên văn): vẫn ghép được khi đoạn mở "“1a. … như sau:"
                # có đúng một đoạn đóng ngay sau.
                continued = {
                    chunk.chunk_id: match
                    for chunk in sources
                    if (
                        match := continued_replacement(
                            chunk, chunks.values(), change.new_text or None
                        )
                    )
                    is not None
                }
                if len(continued) == 1:
                    opener_id, (update["new_text"], continuation_id) = next(iter(continued.items()))
                    if continuation_id in citations:
                        citations.remove(continuation_id)
                    citations.insert(citations.index(opener_id) + 1, continuation_id)
        if "new_text" not in update and change.action not in _TEXT_OPTIONAL_ACTIONS:
            unclosed = {text for c in sources if (text := unclosed_replacement_text(c)) is not None}
            if len(unclosed) == 1:
                update["new_text"] = next(iter(unclosed))
    update["source_chunk_ids"] = citations
    return change.model_copy(update=update)


def _quoted_in(value: str, haystack: str) -> bool:
    """Trích dẫn bám nguồn: có nguyên văn, hoặc mọi đoạn nối bằng dấu "..." đều có nguyên văn (LLM hay rút gọn bằng "...")."""
    if _norm(value) in haystack:
        return True
    parts = [_norm(p) for p in _ELLIPSIS.split(value)]
    parts = [p for p in parts if p]
    return len(parts) > 1 and all(len(p) >= 8 and p in haystack for p in parts)


def _recover_citation(
    item: ExtractedChange, chunks: dict[str, ScoredDocumentChunk]
) -> ExtractedChange:
    """LLM đôi khi trả JSON hỏng làm mất `source_chunk_ids`: điền lại khi `new_text` (hoặc `old_text`) có nguyên văn
    trong đúng một đoạn của văn bản tác động."""
    if item.source_chunk_ids:
        return item
    for text in (item.new_text, item.old_text):
        excerpt = _norm(text or "")[:80]
        if len(excerpt) < 30:
            continue
        hits = [
            c.chunk_id
            for c in chunks.values()
            if c.doc_id == item.source_doc_id and excerpt in _norm(c.content_text)
        ]
        if len(hits) == 1:
            return item.model_copy(update={"source_chunk_ids": hits})
    return item


def _repeal_paths(chunk: ScoredDocumentChunk, target_number: str | None) -> list[dict[str, Any]]:
    paths = repealed_article_paths(chunk) or repealed_clause_paths(chunk)
    if not paths and target_number:
        paths = repealed_chapter_paths(chunk, target_number)
    return (
        paths
        or repealed_single_article_path(chunk, target_number)
        or repealed_listed_paths(chunk, target_number)
    )


def _strip_container(path: dict[str, Any] | None) -> dict[str, Any] | None:
    """Vị trí do LLM trả có thể bọc Điều trong "Chương"/"Mục" của văn bản tác động; vị trí bị sửa bắt đầu từ Điều."""
    while isinstance(path, dict) and set(path) <= {"chương", "mục"} and len(path) == 1:
        inner = next(iter(path.values()))
        if not isinstance(inner, dict):
            break
        child = {k: v for k, v in inner.items() if k not in ("nhãn", "tiêu_đề")}
        if not child:
            break
        path = child
    return path


_CHUNK_SEQ = re.compile(r"_(\d+)_[0-9a-f]+$")


def _drop_continuations(
    changes: list[Change], source: str, chunks: list[ScoredDocumentChunk], target_number: str | None
) -> list[Change]:
    """Đoạn nối tiếp của một chỉ thị ("a) ...", "b) ..." của nội dung mới) không tự có chỉ thị. Thay đổi chỉ dựa trên đoạn
    như vậy mà vị trí là con của vị trí chỉ thị tường minh đứng ngay trước thì thuộc về chỉ thị đó: bỏ nó (thay đổi cha
    do chỉ thị tường minh đảm nhiệm)."""

    def seq(chunk: ScoredDocumentChunk) -> int:
        match = _CHUNK_SEQ.search(chunk.chunk_id)
        return int(match[1]) if match else -1

    own = sorted((c for c in chunks if c.doc_id == source and seq(c) >= 0), key=seq)
    explicit = {c.chunk_id: directive_path(c, target_number) for c in own}
    by_id = {c.chunk_id: c for c in own}
    kept: list[Change] = []
    for change in changes:
        cited = [by_id[cid] for cid in change.source_chunk_ids if cid in by_id]
        labels = tuple(x.casefold() for x in canonical_path(change.target_hierarchy_path))
        if not cited or not labels or any(explicit[c.chunk_id] is not None for c in cited):
            kept.append(change)
            continue
        parent_ok = False
        for chunk in cited:
            earlier = [c for c in own if seq(c) < seq(chunk) and explicit[c.chunk_id] is not None]
            if not earlier:
                continue
            parent = tuple(x.casefold() for x in canonical_path(explicit[earlier[-1].chunk_id]))
            if len(parent) < len(labels) and labels[: len(parent)] == parent:
                parent_ok = True
        if not parent_ok:
            kept.append(change)
    return kept


def _modified_at_path(
    item: ExtractedChange, chunks: dict[str, ScoredDocumentChunk], target_number: str | None
) -> dict[str, Any] | None:
    """Chỉ thị dạng "<nội dung> được sửa đổi tại [điểm c] khoản N Điều M của <văn bản bị tác động>": vị trí bị sửa là
    Điều M/Khoản N (điểm c) của văn bản bị tác động, không phải vị trí của nội dung được nhắc."""
    if not target_number or len(item.source_chunk_ids) != 1:
        return None
    chunk = chunks.get(item.source_chunk_ids[0])
    if chunk is None or chunk.doc_id != item.source_doc_id:
        return None
    number = re.escape(_norm(target_number))
    match = re.search(
        rf"được sửa đổi(?:,\s*bổ sung)?\s+tại\s+(?:điểm\s+(?P<point>[a-zđ]\d?)\s+)?khoản\s+(?P<clause>\d+[a-z]?)\s+"
        rf"điều\s+(?P<article>\d+[a-z]?)\s+(?:của\s+)?[^\d]{{0,40}}?(?:số\s+)?{number}(?![\w/-])",
        _norm(chunk.content_text),
    )
    if match is None:
        return None
    clause: dict[str, Any] = {"nhãn": f"Khoản {match['clause']}"}
    if match["point"]:
        clause["điểm"] = {"nhãn": f"Điểm {match['point']}"}
    return {"điều": {"nhãn": f"Điều {match['article']}", "khoản": clause}}


# "Ủy ban nhân dân ban hành Quyết định bãi bỏ/sửa đổi ..." (phần ban hành nằm cuối đoạn mở đầu) là chỉ thị.
_ISSUE_DIRECTIVE = re.compile(
    r"ban hành\s+(?:quyết định|nghị quyết|nghị định|thông tư|luật)?\s*"
    r"(?:sửa đổi|bổ sung|bãi bỏ|thay thế|đính chính|hủy bỏ|đình chỉ|tạm ngừng)\b"
)
_ACTION_WORD = re.compile(
    r"sửa đổi|bổ sung|bãi bỏ|\bbỏ\b|thay thế|thay cụm|thay từ|\bthay\b|thay đổi|hiệu lực|đình chỉ|tạm ngừng|tạm dừng|"
    r"hủy bỏ|đính chính"
)


def _hierarchy_text(chunk: ScoredDocumentChunk) -> str:
    return json.dumps(chunk.hierarchy_path or {}, ensure_ascii=False)


# Câu dẫn chiếu ("theo quy định tại ... được sửa đổi, bổ sung bởi ...") không có từ chỉ thị nào thì không phải thay đổi.
_REFERENCE_ONLY = re.compile(r"được sửa đổi|sửa đổi(?:, bổ sung)? (?:bởi|tại)")
_DIRECTIVE = re.compile(
    r"như sau|hết hiệu lực|thay cụm|thay từ|và thay thế|ban hành\s+(?:quyết định|nghị quyết|nghị định|thông tư|luật)?\s*"
    r"(?:sửa đổi|bổ sung|bãi bỏ|thay thế|đính chính|hủy bỏ|đình chỉ|tạm ngừng)\b|"
    r"(?:^|[\n.;:“\"]\s*)(?:điều\s+\d+[a-z]?\.\s*)?(?:sửa đổi|bổ sung|bãi bỏ|bỏ|thay thế|hủy bỏ|đình chỉ|tạm ngừng|thay|đính chính)\b"
)


def _validate(
    change: ExtractedChange,
    pairs: dict[tuple[str, str], RelationshipNode],
    chunks: dict[str, ScoredDocumentChunk],
    target_number: str | None = None,
    source_number: str | None = None,
) -> tuple[Change | None, Diagnostic | None]:
    ids = [change.source_doc_id, change.target_doc_id]
    node = pairs.get((change.source_doc_id, change.target_doc_id))
    if node is None:
        return None, _diag("unknown_pair", "cặp văn bản không có cạnh hiệu lực pháp lý đã xét", ids)
    if change.action.value != node.relationship.value:
        return None, _diag(
            "action_mismatch",
            f"hành động {change.action.value} khác loại quan hệ {node.relationship.value}",
            ids,
        )
    unknown = [c for c in change.source_chunk_ids if c not in chunks]
    if unknown or not change.source_chunk_ids:
        return None, _diag(
            "unknown_chunk", "căn cứ không phải đoạn có trong ngữ cảnh", ids + unknown
        )
    cited = [chunks[c] for c in change.source_chunk_ids]
    if not any(c.doc_id == change.source_doc_id for c in cited):
        return None, _diag(
            "source_not_in_amending_document", "không có đoạn nào của văn bản tác động", ids
        )
    haystack = _norm(" ".join(c.content_text for c in cited))
    source_text = _norm(" ".join(c.content_text for c in cited if c.doc_id == change.source_doc_id))
    own_chunks = [c for c in cited if c.doc_id == change.source_doc_id]
    if not any(
        _ACTION_WORD.search(_norm(c.content_text + " " + _hierarchy_text(c))) for c in own_chunks
    ):
        return None, _diag(
            "no_action_in_source",
            "đoạn căn cứ không nêu hành động thay đổi nào (chỉ dẫn chiếu)",
            ids,
        )
    names_source = bool(source_number) and _norm(source_number or "") in source_text
    if (
        _REFERENCE_ONLY.search(source_text)
        and not _DIRECTIVE.search(source_text)
        and not names_source
    ):
        return None, _diag(
            "reference_only",
            "đoạn căn cứ chỉ dẫn chiếu văn bản đã sửa đổi, không phải chỉ thị thay đổi",
            ids,
        )
    if (
        target_number
        and change.action == ChangeAction.THAY_THE
        and not change.target_hierarchy_path
        and re.search(
            rf"\bnghị quyết này có hiệu lực[^.;]+\bvà thay thế nghị quyết số\s+"
            rf"{re.escape(_norm(target_number))}(?=\s|[,.;]|$)",
            source_text,
        )
    ):
        return Change(
            action=ChangeAction.THAY_THE,
            target_hierarchy_path=None,
            old_text=None,
            new_text=None,
            source_chunk_ids=list(change.source_chunk_ids),
        ), None
    if (
        target_number
        and change.action == ChangeAction.SUA_DOI_BO_SUNG
        and len(cited) == 1
        and "quy định tại" in source_text
    ):
        number = rf"(?<![\w/]){re.escape(_norm(target_number))}(?![\w/-])"
        clause = r"khoản\s+\d+[a-z]?"
        historical = (
            rf"\bđược sửa đổi(?:,\s*bổ sung)?\s+bởi\s+"
            rf"(?:{clause}(?:,\s*{clause})*\s+)?(?:điều\s+\d+[a-z]?\s+)?nghị định\s+(?:số\s+)?{number}"
        )
        if re.search(historical, source_text) and not re.search(
            number, re.sub(historical, "", source_text)
        ):
            return None, _diag(
                "historical_reference", "đoạn căn cứ chỉ dẫn chiếu lần sửa đổi trước đó", ids
            )
    if target_number and change.action == ChangeAction.SUA_DOI_BO_SUNG and len(own_chunks) == 1:
        # Chỉ thị nêu đích danh văn bản khác ("… của Luật Dược số 105/2016/QH13 …") và không hề nhắc số hiệu văn bản bị sửa
        # của cặp này: LLM gán nhầm cặp.
        def squash(s: str) -> str:
            return re.sub(r"\s+", "", s)

        directive_line = re.split(r"[“\"\n]|\bnhư sau\b", source_text, maxsplit=1)[0]
        named = re.search(
            r"\bcủa\s+(?:luật|bộ luật|nghị định|thông tư|nghị quyết|quyết định|pháp lệnh)[^.:;“\"\n]{0,160}?\bsố\s+"
            r"(\d+/[\w\-/ ]+?)(?=[\s,;:.]|$)",
            directive_line,
        )
        if (
            named
            and squash(_norm(target_number)) not in squash(source_text)
            and squash(named[1]) != squash(_norm(target_number))
        ):
            return None, _diag(
                "other_target",
                "chỉ thị nêu đích danh một văn bản khác với văn bản bị sửa của cặp",
                ids,
            )
        # "Sửa đổi điểm h khoản 2 Điều 12 của Luật A đã được sửa đổi, bổ sung theo Luật B như sau": B chỉ là lịch sử
        # sửa đổi của A, đối tượng bị sửa là A; B không phải văn bản bị sửa.
        number = rf"(?<![\w/]){re.escape(_norm(target_number))}(?![\w/-])"
        history = re.search(r"\bđã được sửa đổi[^:“\"]*?(?=\s+như sau|\s*[:“\"]|$)", source_text)
        if (
            history
            and re.search(number, history[0])
            and not re.search(
                number, source_text[: history.start()] + " " + source_text[history.end() :]
            )
        ):
            return None, _diag(
                "historical_reference",
                "số hiệu chỉ nằm trong lịch sử sửa đổi của văn bản khác",
                ids,
            )
    texts = {"old_text": change.old_text, "new_text": change.new_text}
    cleaned = {k: (v.strip() if v and v.strip() else None) for k, v in texts.items()}
    dropped = False
    for key, value in cleaned.items():
        evidence_text = source_text if key == "new_text" else haystack
        if value is None or _quoted_in(value, evidence_text):
            continue
        if change.action in _TEXT_OPTIONAL_ACTIONS:
            cleaned[key] = (
                None  # hành động không cần văn bản: giữ thay đổi, bỏ phần trích không bám nguồn
            )
            dropped = True
            continue
        return None, _diag("text_not_in_source", "văn bản trích không có trong đoạn căn cứ", ids)
    return (
        Change(
            action=ChangeAction(change.action),
            target_hierarchy_path=change.target_hierarchy_path,
            old_text=cleaned["old_text"],
            new_text=cleaned["new_text"],
            source_chunk_ids=list(change.source_chunk_ids),
        ),
        _diag("text_dropped", "văn bản trích không bám nguồn nên bị bỏ; giữ thay đổi", ids)
        if dropped
        else None,
    )


def _build_nodes(
    nodes: list[RelationshipNode], parent: str, accepted: dict[tuple[str, str], list[Change]]
) -> list[ChangeNode]:
    return [
        ChangeNode(
            document_id=n.document_id,
            relationship=n.relationship,
            name=n.name,
            category=n.category,
            changes_document=n.changes_document,
            changes=accepted.get(_pair_key(n, parent), []) if _is_legal(n) else [],
            affected_by=_build_nodes(n.affected_by, n.document_id, accepted),
            direction=n.direction,
        )
        for n in nodes
    ]


async def analyze_evidence(
    context: RetrievalContext,
    llm: LlmClient,
    *,
    max_batches: int = DEFAULT_MAX_BATCHES,
) -> LegalEvidenceResult:
    diagnostics: list[Diagnostic] = []
    pairs: dict[tuple[str, str], RelationshipNode] = {}
    for tree in context.relationship_trees:
        _collect_pairs(tree.affected_by, tree.document_id, pairs)

    chunk_by_id = {c.chunk_id: c for c in context.document_chunks}
    chunk_doc = {cid: c.doc_id for cid, c in chunk_by_id.items()}
    real_docs = {_norm(d.id) for d in context.documents} | {_norm(d) for d in chunk_doc.values()}
    number_doc = {_norm(d.so_ky_hieu): d.id for d in context.documents if d.so_ky_hieu}
    docs_with_chunks = {c.doc_id for c in context.document_chunks}
    askable: dict[tuple[str, str], RelationshipNode] = {}
    for (source, target), node in pairs.items():
        if source in docs_with_chunks:
            askable[(source, target)] = node
        else:
            diagnostics.append(
                _diag(
                    "source_not_hydrated",
                    "có cạnh hiệu lực pháp lý nhưng chưa có nội dung văn bản tác động",
                    [source, target],
                )
            )

    # Chỉ hỏi cặp mà văn bản tác động có đoạn bằng chứng (nhắc số hiệu văn bản bị tác động hoặc có hành động sửa đổi);
    # nếu không cặp nào có thì giữ nguyên tất cả để không bỏ trống.
    number_of = {d.id: _compact(d.so_ky_hieu) for d in context.documents if d.so_ky_hieu}
    score: dict[tuple[str, str], int] = {}
    for source, target in askable:
        targets = {number_of[target]} if target in number_of else set()
        score[(source, target)] = max(
            (_evidence_score(c, targets) for c in context.document_chunks if c.doc_id == source),
            default=0,
        )
    if any(score.values()):
        for pair in [p for p, v in score.items() if v == 0]:
            diagnostics.append(
                _diag(
                    "pair_without_evidence",
                    "văn bản tác động không có đoạn bằng chứng cho cặp này; không hỏi LLM",
                    list(pair),
                )
            )
            del askable[pair]

    accepted: dict[tuple[str, str], list[Change]] = {}
    seen: dict[
        tuple[str, str, str, tuple[str, ...], str | None, str | None, tuple[str, ...]], Change
    ] = {}

    async def ask(batch: dict[tuple[str, str], RelationshipNode], covered: set[str]) -> set[str]:
        """Một lần gọi LLM cho một nhóm cặp, với ngân sách đoạn trích riêng (không chia chung cho mọi cặp)."""
        involved = {d for pair in batch for d in pair}
        # Đoạn của văn bản TÁC ĐỘNG đứng trước, và trong đó đoạn bằng chứng (nhắc số hiệu / có hành động) đứng đầu:
        # nếu ngân sách ký tự cạn thì cắt đoạn ít liên quan, không cắt mất đoạn chứa hành động sửa đổi.
        sources = {source for source, _ in batch}
        target_numbers = {number_of[t] for _, t in batch if t in number_of}
        relevant = sorted(
            (
                c
                for c in context.document_chunks
                if c.doc_id in involved and not (c.doc_id in sources and c.chunk_id in covered)
            ),
            key=lambda c: (
                c.doc_id not in sources,
                -(_evidence_score(c, target_numbers) if c.doc_id in sources else 0),
            ),
        )
        pair_lines = "\n".join(
            f"- {source} -> {target}, quan hệ {node.relationship.value}"
            + f"; số hiệu nguồn={next((d.so_ky_hieu for d in context.documents if d.id == source), None)}"
            + f"; số hiệu đích={next((d.so_ky_hieu for d in context.documents if d.id == target), None)}"
            for (source, target), node in batch.items()
        )
        rendered, included = _render(relevant)
        prompt = _PROMPT.format(pairs=pair_lines, chunks=rendered)
        try:
            extracted = await llm.generate_structured(prompt, ExtractedChanges)
        except ValueError:  # đầu ra LLM không khớp schema: không có thay đổi nào được xác nhận
            diagnostics.append(
                _diag(
                    "extraction_unparsable",
                    "LLM trả về dữ liệu không đúng cấu trúc; không có thay đổi nào được ghi nhận",
                    sorted(involved),
                )
            )
            extracted = ExtractedChanges(changes=[])
        candidates: list[ExtractedChange] = []
        for raw in extracted.changes:
            item = _repair_pair(raw, batch, chunk_doc, number_doc, real_docs)
            item = _recover_citation(item, chunk_by_id)
            if item.target_hierarchy_path:
                item = item.model_copy(
                    update={"target_hierarchy_path": _strip_container(item.target_hierarchy_path)}
                )
            override = _modified_at_path(
                item,
                chunk_by_id,
                next((d.so_ky_hieu for d in context.documents if d.id == item.target_doc_id), None),
            )
            if override is not None:
                candidates.append(item.model_copy(update={"target_hierarchy_path": override}))
                continue
            if item.action == ChangeAction.BAI_BO:
                target_number = next(
                    (d.so_ky_hieu for d in context.documents if d.id == item.target_doc_id), None
                )
                cited = [chunk_by_id[c] for c in item.source_chunk_ids if c in chunk_by_id]
                chunk = cited[0] if len(item.source_chunk_ids) == 1 and cited else None
                paths = (
                    _repeal_paths(chunk, target_number)
                    if chunk and chunk.doc_id == item.source_doc_id
                    else []
                )
                if (
                    not paths
                    and target_number
                    and not any(c.doc_id == item.source_doc_id for c in cited)
                ):
                    # LLM dẫn nhầm đoạn của văn bản bị bãi bỏ: lấy chỉ thị từ đoạn của văn bản tác động nếu duy nhất.
                    found = [
                        (c, p)
                        for c in context.document_chunks
                        if c.doc_id == item.source_doc_id
                        and target_number in c.content_text
                        and "bãi bỏ" in c.content_text.casefold()
                        and (p := _repeal_paths(c, target_number))
                    ]
                    if len(found) == 1:
                        chunk, paths = found[0]
                        item = item.model_copy(update={"source_chunk_ids": [chunk.chunk_id]})
                if paths:
                    candidates.extend(
                        item.model_copy(
                            update={
                                "target_hierarchy_path": path,
                                "old_text": None,
                                "new_text": None,
                            }
                        )
                        for path in paths
                    )
                    continue
            candidates.append(item)
        for item in candidates:
            original = item
            target_number = next(
                (d.so_ky_hieu for d in context.documents if d.id == item.target_doc_id), None
            )
            source_number = next(
                (d.so_ky_hieu for d in context.documents if d.id == item.source_doc_id), None
            )
            # Do not repair an unknown pair/action or fabricated source citation.
            if (
                (item.source_doc_id, item.target_doc_id) in batch
                and item.action.value
                == batch[(item.source_doc_id, item.target_doc_id)].relationship.value
                and item.source_chunk_ids
                and all(cid in chunk_by_id for cid in item.source_chunk_ids)
            ):
                item = _complete_from_sources(item, chunk_by_id, target_number)
            change, problem = _validate(item, batch, chunk_by_id, target_number, source_number)
            if change is None and item != original:
                fallback, fallback_problem = _validate(
                    original, batch, chunk_by_id, target_number, source_number
                )
                if fallback is not None:
                    change, problem = fallback, fallback_problem
            if change is None and problem is not None and problem.code == "text_not_in_source":
                # Cặp, hành động và đoạn căn cứ đều hợp lệ nhưng văn bản LLM trích không có nguyên văn: bỏ phần trích đó,
                # để code tự điền lại từ chỉ thị nguồn (nếu có); không điền được thì để trống thay vì mất cả thay đổi.
                stripped = (
                    _complete_from_sources(
                        original.model_copy(update={"old_text": None, "new_text": None}),
                        chunk_by_id,
                        target_number,
                    )
                    if original.source_chunk_ids
                    and all(cid in chunk_by_id for cid in original.source_chunk_ids)
                    else None
                )
                if stripped is not None:
                    retry, retry_problem = _validate(
                        stripped, batch, chunk_by_id, target_number, source_number
                    )
                    if retry is not None:
                        change = retry
                        problem = retry_problem or _diag(
                            "text_dropped",
                            "văn bản trích không bám nguồn nên bị bỏ; giữ thay đổi",
                            [original.source_doc_id, original.target_doc_id],
                        )
            if problem is not None:
                diagnostics.append(problem)
            if change is None:
                continue
            path = canonical_path(change.target_hierarchy_path)
            key = (
                item.source_doc_id,
                item.target_doc_id,
                change.action.value,
                path,
                change.old_text,
                change.new_text,
                () if path else tuple(sorted(change.source_chunk_ids)),
            )
            if key in seen:
                prior = seen[key]
                prior.source_chunk_ids = list(
                    dict.fromkeys(prior.source_chunk_ids + change.source_chunk_ids)
                )
            else:
                seen[key] = change
                accepted.setdefault((item.source_doc_id, item.target_doc_id), []).append(change)
        return included

    if askable and max_batches > 0:
        covered = await ask(askable, set())
        for _ in range(max_batches - 1):
            pending = {
                (source, target): node
                for (source, target), node in askable.items()
                if any(
                    c.doc_id == source
                    and c.chunk_id not in covered
                    and _evidence_score(c, {number_of.get(target, "")})
                    for c in context.document_chunks
                )
            }
            if not pending:
                break
            covered.update(await ask(pending, covered))

        # Recover explicit changes whose heading names the target and whose
        # article is absent from the model's accepted changes.
        for (source, target), node in askable.items():
            if node.relationship.value != ChangeAction.SUA_DOI_BO_SUNG.value:
                continue
            target_number = next((d.so_ky_hieu for d in context.documents if d.id == target), None)
            if not target_number:
                continue
            changes = _drop_continuations(
                accepted.get((source, target), []), source, context.document_chunks, target_number
            )
            if not changes:
                # Văn bản tác động chỉ có đoạn tiêu đề (không có hierarchy) ghi rõ "Sửa đổi, bổ sung ..." và nêu số hiệu
                # văn bản bị tác động: đó là sửa đổi toàn văn bản.
                number = rf"(?<![\w/]){re.escape(_norm(target_number))}(?![\w/-])"
                for chunk in context.document_chunks:
                    if chunk.doc_id != source:
                        continue
                    title = _norm(re.sub(r"<[^>]+>", " ", chunk.content_text))
                    # Đoạn có vị trí (khoản của điều luật tác động) chỉ nhận khi cả đoạn đúng là câu dẫn
                    # "Sửa đổi, bổ sung một số điều của <văn bản> số <số hiệu> như sau:".
                    intro_only = re.fullmatch(
                        rf"sửa đổi(?:, bổ sung)? một số điều của [^:.]*?\bsố\s+{number}\s+như sau\s*:?\s*",
                        title,
                    )
                    if chunk.hierarchy_path and not intro_only:
                        continue
                    if title.startswith("sửa đổi") and re.search(number, title):
                        accepted[(source, target)] = [
                            Change(
                                action=ChangeAction.SUA_DOI_BO_SUNG,
                                target_hierarchy_path=None,
                                old_text=None,
                                new_text=None,
                                source_chunk_ids=[chunk.chunk_id],
                            )
                        ]
                        break
                if (source, target) in accepted:
                    continue
            covered_labels = {
                label.casefold()
                for change in changes
                for label in canonical_path(change.target_hierarchy_path)
            }
            summary_re = re.compile(
                r"sửa đổi(?:, bổ sung)? một số (?:điểm, )?(?:khoản|điều)(?: của)? điều (\d+[a-z]?) (?:của )?"
                r"(?:văn bản|thông tư|nghị định|nghị quyết|quyết định|luật)\s+(?:số\s+)?"
                + re.escape(_norm(target_number))
                + r"(?![\w/-])"
            )
            for chunk in context.document_chunks:
                if chunk.doc_id != source:
                    continue
                if (named := summary_re.match(_norm(chunk.content_text))) is not None:
                    label = f"Điều {named[1]}"
                    exact_paths = {
                        tuple(x.casefold() for x in canonical_path(c.target_hierarchy_path))
                        for c in changes
                    }
                    if (label.casefold(),) not in exact_paths:
                        changes.append(
                            Change(
                                action=ChangeAction.SUA_DOI_BO_SUNG,
                                target_hierarchy_path={"điều": {"nhãn": label}},
                                old_text=None,
                                new_text=None,
                                source_chunk_ids=[chunk.chunk_id],
                            )
                        )
                        covered_labels.add(label.casefold())
                    continue
                if not names_target_in_heading(chunk, target_number):
                    continue
                path = amendment_summary_path(chunk)
                new_text = None
                if path is None:
                    addition = unnumbered_clause_addition(chunk)
                    if addition is None:
                        continue
                    path, new_text = addition
                (article,) = canonical_path(path)
                if article.casefold() not in covered_labels:
                    changes.append(
                        Change(
                            action=ChangeAction.SUA_DOI_BO_SUNG,
                            target_hierarchy_path=path,
                            old_text=None,
                            new_text=new_text,
                            source_chunk_ids=[chunk.chunk_id],
                        )
                    )
                    covered_labels.add(article.casefold())
            # Chỉ thị tường minh (có vị trí và nội dung thay thế) mà LLM bỏ sót: dựng lại bằng code, rồi cho qua cùng
            # các bước hoàn thiện/kiểm tra như thay đổi do LLM trả.
            have = {
                (
                    tuple(
                        label.casefold() for label in canonical_path(change.target_hierarchy_path)
                    ),
                    cid,
                )
                for change in changes
                for cid in change.source_chunk_ids
            }
            for chunk in context.document_chunks:
                if chunk.doc_id != source:
                    continue
                path = directive_path(chunk, target_number)
                if path is None:
                    continue
                labels = tuple(label.casefold() for label in canonical_path(path))
                if (labels, chunk.chunk_id) in have:
                    continue
                candidate = ExtractedChange(
                    source_doc_id=source,
                    target_doc_id=target,
                    action=ChangeAction.SUA_DOI_BO_SUNG,
                    target_hierarchy_path=path,
                    source_chunk_ids=[chunk.chunk_id],
                )
                source_number = next(
                    (d.so_ky_hieu for d in context.documents if d.id == source), None
                )
                candidate = _complete_from_sources(candidate, chunk_by_id, target_number)
                change, _problem = _validate(
                    candidate, askable, chunk_by_id, target_number, source_number
                )
                if change is not None:
                    changes.append(change)
                    have.add((labels, chunk.chunk_id))
            if changes:
                accepted[(source, target)] = changes

    # Chỉ thị tường minh có vị trí mà LLM bỏ sót (bãi bỏ có vị trí; chỉ thị không ghi Điều thì lấy Điều từ tiêu đề đứng
    # trước): dựng lại bằng code, rồi cho qua cùng các bước hoàn thiện/kiểm tra như thay đổi do LLM trả.
    for (source, target), node in askable.items():
        action = node.relationship.value
        if action not in (ChangeAction.SUA_DOI_BO_SUNG.value, ChangeAction.BAI_BO.value):
            continue
        target_number = next((d.so_ky_hieu for d in context.documents if d.id == target), None)
        source_number = next((d.so_ky_hieu for d in context.documents if d.id == source), None)
        changes = accepted.get((source, target), [])
        have = {
            (tuple(x.casefold() for x in canonical_path(c.target_hierarchy_path)), cid)
            for c in changes
            for cid in c.source_chunk_ids
        }
        own = sorted(
            (
                c
                for c in context.document_chunks
                if c.doc_id == source and _CHUNK_SEQ.search(c.chunk_id)
            ),
            key=lambda c: int(cast(re.Match[str], _CHUNK_SEQ.search(c.chunk_id))[1]),
        )
        current_article: str | None = None
        for chunk in own:
            header = article_header(chunk)
            if header is not None:
                current_article = header
                continue
            path = explicit_locator_path(chunk, target_number)
            if path is None and action == ChangeAction.SUA_DOI_BO_SUNG.value and current_article:
                path = directive_path(chunk, target_number, default_article=current_article)
            if path is None:
                continue
            labels = tuple(x.casefold() for x in canonical_path(path))
            if (labels, chunk.chunk_id) in have:
                continue
            candidate = ExtractedChange(
                source_doc_id=source,
                target_doc_id=target,
                action=ChangeAction(action),
                target_hierarchy_path=path,
                source_chunk_ids=[chunk.chunk_id],
            )
            candidate = _complete_from_sources(candidate, chunk_by_id, target_number)
            change, _problem = _validate(
                candidate, askable, chunk_by_id, target_number, source_number
            )
            if change is not None:
                changes.append(change)
                have.add((labels, chunk.chunk_id))
        if changes:
            accepted[(source, target)] = changes

    # Dòng đính chính tường minh ("Đính chính [điểm X] [khoản N] Điều M"): vị trí lấy thẳng từ câu chỉ thị.
    correction_re = re.compile(
        r"đính chính(?: thông tin chỉ dẫn sau)?\s+(?:điểm\s+(?P<point>[a-zđ]\d?)\s+)?(?:khoản\s+(?P<clause>\d+)\s+)?"
        r"điều\s+(?P<article>\d+[a-z]?)(?:\s*[.;:](?:\s|$)|$)"
    )
    for (source, target), node in askable.items():
        if node.relationship.value != ChangeAction.DINH_CHINH.value:
            continue
        changes = accepted.get((source, target), [])
        exact_paths = {
            tuple(x.casefold() for x in canonical_path(c.target_hierarchy_path)) for c in changes
        }
        for chunk in context.document_chunks:
            match = (
                correction_re.match(_norm(chunk.content_text)) if chunk.doc_id == source else None
            )
            if match is None:
                continue
            article_node: dict[str, Any] = {"nhãn": f"Điều {match['article']}"}
            cursor = article_node
            for key, label in (
                ("khoản", match["clause"] and f"Khoản {match['clause']}"),
                ("điểm", match["point"] and f"Điểm {match['point']}"),
            ):
                if label:
                    cursor[key] = {"nhãn": label}
                    cursor = cursor[key]
            path = {"điều": article_node}
            key_labels = tuple(x.casefold() for x in canonical_path(path))
            if key_labels not in exact_paths:
                changes.append(
                    Change(
                        action=ChangeAction.DINH_CHINH,
                        target_hierarchy_path=path,
                        old_text=None,
                        new_text=None,
                        source_chunk_ids=[chunk.chunk_id],
                    )
                )
                exact_paths.add(key_labels)
        if changes:
            accepted[(source, target)] = changes

    trees = [
        DocumentChangeTree(
            document_id=t.document_id,
            affected_by=_build_nodes(t.affected_by, t.document_id, accepted),
        )
        for t in context.relationship_trees
    ]
    return LegalEvidenceResult(
        changes=DocumentChangeResult(document_change_trees=trees), diagnostics=diagnostics
    )
