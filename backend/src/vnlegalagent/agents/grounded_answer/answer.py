from __future__ import annotations

import json
import re
import unicodedata
from difflib import SequenceMatcher
from typing import Any

from pydantic import BaseModel, Field, field_validator

from vnlegalagent.agents.temporal_validity_engine import canonical_path
from vnlegalagent.contracts.agents import (
    Citation,
    GroundedAnswerRequest,
    GroundedLegalAnswer,
    RejectedClaim,
    ScoredDocumentChunk,
    SupportedClaim,
)
from vnlegalagent.ports.llm import LlmClient, LlmOutputError

# ~6.000 token đầu vào (ngân sách) với ước lượng 3 ký tự/token, chừa chỗ cho chỉ dẫn.
DEFAULT_MAX_PROMPT_CHARS = 16_000
# Tổng độ dài prompt: ước lượng token của LLM client là len//3 + 1 và trần là 6000 token
# (config.Limits.max_input_tokens), nên prompt không được dài hơn 17.996 ký tự.
DEFAULT_MAX_TOTAL_CHARS = 17_500

_PROMPT = """Bạn là trợ lý pháp luật. Chỉ dựa vào các đoạn dưới đây, không dùng kiến thức ngoài.
Ngày áp dụng: {as_of}
Câu hỏi: {query}

Các đoạn văn bản (mỗi đoạn có mã trong ngoặc vuông):
{chunks}

Hiệu lực tại ngày áp dụng (do hệ thống xác định, không được thay đổi):
{validity}

Thông tin các văn bản (ngày ban hành, ngày CÓ HIỆU LỰC, trạng thái; do hệ thống xác định):
{doc_info}

Văn bản tác động đã tìm thấy (sửa đổi, bổ sung, thay thế, bãi bỏ; do hệ thống xác định):
{changes}

Yêu cầu: viết `answer` ngắn gọn bằng tiếng Việt và liệt kê `claims`.
Nếu văn bản chưa có hiệu lực hoặc đã hết hiệu lực tại ngày áp dụng, phải nêu rõ.
Khi có "nội dung hiệu lực" cho một đơn vị, dùng nội dung đó thay vì đoạn gốc đã bị sửa.
Mỗi claim gồm `claim_id`, `claim`,
`chunk_ids` (mã các đoạn làm căn cứ) và `quote` (trích NGUYÊN VĂN một cụm từ trong đoạn đó).
Nếu các đoạn không đủ căn cứ, trả `claims` rỗng.
Câu hỏi dạng "Theo văn bản A, Điều/khoản X quy định như thế nào": nếu có đoạn của văn bản khác sửa đổi, bổ sung
Điều/khoản X đó (hoặc "nội dung hiệu lực"), hãy chép đúng nội dung SAU SỬA ĐỔI của X làm câu trả lời chính, nêu số hiệu
văn bản sửa đổi; không mô tả chung chung về cả văn bản và không dừng ở nội dung gốc.
Câu hỏi hỏi một con số/mức/thời hạn: nêu MỘT đáp án chính theo văn bản còn hiệu lực đúng phạm vi (địa phương, đối tượng)
và ngày áp dụng; không liệt kê lẫn các mức của văn bản khác, chỉ nhắc văn bản khác khi nó chưa/hết hiệu lực.
Câu hỏi hỏi "gồm những gì", "những trường hợp/đối tượng/hồ sơ nào": liệt kê ĐỦ TẤT CẢ các mục có trong các đoạn, theo thứ tự
trong đoạn, không tóm tắt gộp và không bỏ mục nào.
Trả lời ĐẦY ĐỦ những gì câu hỏi cần: nêu số hiệu văn bản liên quan, ngày có hiệu lực/ngày ban hành
và con số, thời hạn, mức nếu đoạn văn có. Đoạn nói văn bản nào sửa đổi, thay thế, bãi bỏ văn bản
được hỏi cũng LÀ căn cứ trực tiếp cho câu hỏi về sửa đổi, bãi bỏ: hãy trả lời, đừng từ chối.
Mục "Hiệu lực" nêu trạng thái từng văn bản kèm số hiệu. Mỗi lần câu `answer` nhắc tới một văn bản
(kể cả văn bản bị sửa đổi, thay thế, bãi bỏ) có trạng thái khác "còn hiệu lực" thì phải nêu rõ trạng thái
đó bằng đúng cách gọi trong mục (ví dụ "hết hiệu lực toàn bộ", "chưa có hiệu lực", "hết hiệu lực một phần").
Ngày có hiệu lực KHÁC ngày ban hành và KHÁC ngày áp dụng: khi nói một văn bản sửa đổi, thay thế, bãi bỏ văn bản khác,
nêu "có hiệu lực từ <ngày>" lấy đúng từ mục "Thông tin các văn bản", không dùng ngày ban hành hay ngày áp dụng thay cho nó.
Trạng thái của một văn bản nêu theo đúng mục "Hiệu lực" cấp văn bản (ví dụ "hết hiệu lực một phần"); không tự gán
"hết hiệu lực toàn bộ" cho cả văn bản chỉ vì một điều/khoản của nó bị bãi bỏ.
Câu hỏi hỏi văn bản nào sửa đổi/thay thế/bãi bỏ văn bản X, hoặc văn bản Y sửa đổi/bãi bỏ những gì: mục "Văn bản tác động đã
tìm thấy" là danh sách đầy đủ do hệ thống xác định; liệt kê ĐỦ MỌI dòng liên quan (mỗi văn bản tác động, điều/khoản bị tác
động, ngày có hiệu lực, hành động), không bỏ sót dòng nào. Mỗi claim vẫn phải dẫn đoạn và quote nguyên văn từ các đoạn trích.
Mục "Văn bản tác động" và "Thông tin các văn bản" chỉ để bổ sung ngày/trạng thái, KHÔNG thay cho căn cứ: chỉ nêu một sửa đổi,
bãi bỏ, thay thế khi có đoạn trích nói rõ điều đó (có quote). Nếu câu hỏi hỏi nội dung/điều khoản cụ thể bị sửa đổi, bãi bỏ
mà các đoạn trích không chứa nội dung đó (chỉ có dòng trong hai mục trên), trả `claims` rỗng, không suy ra từ hai mục này.
Câu hỏi về nhiều văn bản/nhiều điều khoản (sửa đổi, đối chiếu, tổng hợp): tạo MỘT claim riêng cho MỖI đoạn trích nói về một
văn bản hoặc một điều/khoản khác nhau, `chunk_ids` là đúng đoạn đó và `quote` chép nguyên văn từ chính đoạn đó (không dùng "...").
Khi nhiều đoạn cùng nội dung ở các văn bản khác nhau (ví dụ mỗi tỉnh một quyết định), mỗi văn bản cần claim riêng.
Cách viết bắt buộc: ngay sau số hiệu của MỖI văn bản bị sửa đổi/thay thế/bãi bỏ trong `answer`, thêm trạng thái của nó trong
ngoặc đơn, CHÉP ĐÚNG từ mục "Hiệu lực" (không tự đoán; văn bản đi sửa đổi/bãi bỏ cũng theo mục đó), ví dụ "Nghị quyết 16/2025/NQ-HĐND (hết hiệu lực toàn bộ)"; văn bản còn hiệu lực ghi "(còn hiệu lực)".
Không nêu ngày có hiệu lực/hết hiệu lực nào mà các đoạn trích không chứa hoặc mục "Thông tin các văn bản" không ghi.
Chỉ trả `claims` rỗng khi các đoạn hoàn toàn không đề cập điều được hỏi hoặc nói rằng chưa có quy định.
Mỗi đoạn có "vị trí" (Điều > Khoản > Điểm). Đoạn đánh dấu ★ nằm ĐÚNG vị trí Điều/khoản/điểm mà câu hỏi nêu: hãy trả lời
bằng nội dung của các đoạn ★ này và chỉ nêu nội dung đó, không thêm các khoản/điều khác của văn bản (trừ khi mục "Văn bản
tác động" hoặc "nội dung hiệu lực" cho thấy vị trí đó đã bị sửa đổi: khi ấy dùng nội dung sau sửa đổi).
"""


class DraftClaim(BaseModel):
    claim_id: str
    claim: str
    chunk_ids: list[str] = Field(default_factory=list)
    quote: str = ""

    @field_validator("chunk_ids", mode="before")
    @classmethod
    def _coerce_chunk_ids(cls, v: object) -> object:
        """Model hay trả chuỗi "[id1, id2]" hoặc "id1" thay vì danh sách -> tách thành danh sách."""
        if isinstance(v, str):
            return [p.strip(" []'\"") for p in v.split(",") if p.strip(" []'\"")]
        return v


class AnswerDraft(BaseModel):
    answer: str
    claims: list[DraftClaim] = Field(default_factory=list)


_MARKUP = re.compile(r"<[^>]+>|\|")


def _norm(text: str) -> str:
    """Chuẩn hoá để so quote với nguồn; bảng HTML và dấu `|` (LLM hay vẽ lại bảng) không tính."""
    plain = _MARKUP.sub(" ", text)
    return " ".join(unicodedata.normalize("NFC", plain).casefold().split())


# Câu trích lệch nhẹ (chép sai đoạn cuối, đổi một con số...) vẫn dùng được nếu còn đoạn dài khớp
# NGUYÊN VĂN: khi đó trích dẫn lưu lại chính là đoạn khớp đó, nên vẫn chắc chắn có trong nguồn.
_MIN_REPAIRED_CHARS = 30
_MIN_REPAIRED_RATIO = 0.5


_MAX_DRAFT_ATTEMPTS = 2
_MIN_RETRY_CHUNK_CHARS = 1_500


_EMBEDDED_CLAIMS = re.compile(r"Claims?\s*:\s*(?=\[)", re.IGNORECASE)


def _recover_embedded_claims(draft: AnswerDraft) -> AnswerDraft:
    """Mô hình nhỏ đôi khi trả `claims` rỗng và viết "Claims: [...]" ngay trong `answer`.
    Tách mảng JSON đó ra thành claim thật (bước kiểm chứng quote vẫn áp dụng như thường)."""
    if draft.claims:
        return draft
    m = _EMBEDDED_CLAIMS.search(draft.answer)
    if m is None:
        return draft
    try:
        raw, _ = json.JSONDecoder().raw_decode(draft.answer[m.end() :])
        claims = [DraftClaim.model_validate(c) for c in raw]
    except (ValueError, TypeError):
        return draft
    if not claims:
        return draft
    return AnswerDraft(answer=draft.answer[: m.start()].rstrip(), claims=claims)


_LONG_ANSWER_NO_CLAIMS = 1_500
_REFUSAL = re.compile(
    r"không đủ|không có|không tìm thấy|chưa có|không quy định|không nêu|không đề cập", re.IGNORECASE
)


def _is_repetitive(text: str) -> bool:
    """Mô hình sinh lặp: cùng một câu/mục xuất hiện từ 3 lần trở lên (vd. "(24)(25)(26) Trong năm, ...")."""
    parts = re.split(r"\(\d+\)|[;\n]|\.\s", text)
    counts: dict[str, int] = {}
    for part in parts:
        key = _collapse(part).casefold()
        if len(key) >= 30:
            counts[key] = counts.get(key, 0) + 1
    return any(n >= 3 for n in counts.values())


def _looks_malformed(draft: AnswerDraft) -> bool:
    """`claims` rỗng nhưng `answer` còn chứa dữ liệu claim thô hoặc bị lặp: bản nháp hỏng, đáng hỏi lại."""
    return not draft.claims and bool(
        (
            draft.answer.strip() and not _REFUSAL.search(draft.answer)
        )  # nêu nội dung mà không có claim nào dẫn nguồn
        or _EMBEDDED_CLAIMS.search(draft.answer)
        or '"claim_id"' in draft.answer
        or _is_repetitive(draft.answer)
        or len(draft.answer)
        > _LONG_ANSWER_NO_CLAIMS  # "không đủ căn cứ" hợp lệ thì ngắn; dài mà không claim là hỏng
    )


# Lần hỏi lại KHÔNG cắt bớt đoạn trích (cắt là mất ngữ cảnh); chỉ thêm nhắc để prompt khác bản trước.
_RETRY_NOTE = """
LƯU Ý (lần trả lời lại): lần trước đầu ra bị lỗi. Viết `answer` ngắn gọn, KHÔNG lặp lại câu/mục nào.
Đặt mọi claim vào trường `claims` (không viết "Claims:" trong `answer`), mỗi claim phải có `chunk_ids`
và `quote` là một cụm từ chép NGUYÊN VĂN từ đoạn đó (không diễn đạt lại, không tóm tắt).
"""


def _collapse(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


_QUOTE_CHARS = str.maketrans({"“": "'", "”": "'", "‘": "'", "’": "'", '"': "'"})
_ELLIPSIS = re.compile(r"\.{3,}|…")


def _fold(text: str) -> str:
    """Bỏ dấu tiếng Việt, GIỮ NGUYÊN độ dài (văn bản đã ở dạng NFC) để ánh xạ vị trí về nguồn."""
    return "".join("d" if ch == "đ" else unicodedata.normalize("NFD", ch)[0] for ch in text)


def _repair_quote(quote: str, texts: list[str]) -> str | None:
    """Như `_longest_match`; không khớp thì so lại sau khi bỏ dấu (model đôi khi chép quote không dấu).
    Cả hai cách đều trả về đoạn cắt NGUYÊN VĂN, có dấu, từ nguồn."""
    return _longest_match(quote, texts) or _longest_match(quote, texts, fold=True)


def _longest_match(quote: str, texts: list[str], *, fold: bool = False) -> str | None:
    """Đoạn dài nhất của `quote` khớp nguyên văn (không phân biệt hoa thường) trong một nguồn.

    Quote có dấu "..." được tách thành các đoạn riêng (mỗi đoạn xét độc lập); các loại nháy được coi như nhau
    khi so (cùng độ dài nên vị trí không lệch). Kết quả luôn là đoạn cắt NGUYÊN VĂN từ nguồn."""
    best_overall = ""
    for seg in _ELLIPSIS.split(quote):
        q = _collapse(seg).strip()
        if not q:
            continue
        qn = q.translate(_QUOTE_CHARS).lower()
        if fold:
            qn = _fold(qn)
        best = ""
        for text in texts:
            t = _collapse(text)
            tn = t.translate(_QUOTE_CHARS).lower()
            if fold:
                tn = _fold(tn)
            if len(qn) != len(q) or len(tn) != len(t):
                continue  # chữ đặc biệt đổi độ dài khi hạ chữ: không ánh xạ được vị trí, bỏ qua
            m = SequenceMatcher(None, qn, tn, autojunk=False).find_longest_match(
                0, len(qn), 0, len(tn)
            )
            if m.size > len(best):
                best = t[m.b : m.b + m.size]
        best = best.strip()
        if len(best) >= max(_MIN_REPAIRED_CHARS, _MIN_REPAIRED_RATIO * len(q)) and len(best) > len(
            best_overall
        ):
            best_overall = best
    return best_overall or None


_ASKED_POSITION = re.compile(
    r"(?:điểm\s+([a-zđ])\b)?[\s,]*(?:khoản\s+(\d+))?[\s,]*\bđiều\s+(\d+[a-z]?)\b", re.IGNORECASE
)
_POSITION_LABEL = re.compile(r"^(điều|khoản|điểm)\s", re.IGNORECASE)


def _position_labels(chunk: ScoredDocumentChunk) -> tuple[str, ...]:
    """Nhãn từ Điều trở xuống của đoạn (bỏ Chương/Mục), ví dụ ("Điều 6", "Khoản 2", "Điểm a")."""
    return tuple(x for x in canonical_path(chunk.hierarchy_path) if _POSITION_LABEL.match(x))


def _asked_position(query: str) -> tuple[str, ...] | None:
    """Điều/khoản/điểm mà câu hỏi nêu đích danh ("Điểm a, Khoản 1, Điều 4"); None nếu không nêu."""
    m = _ASKED_POSITION.search(query)
    if not m or not m.group(3):
        return None
    point, clause, article = m.group(1), m.group(2), m.group(3)
    labels = [f"Điều {article}"]
    if clause:
        labels.append(f"Khoản {clause}")
        if point:
            labels.append(f"Điểm {point.lower()}")
    return tuple(labels)


def _matches_position(chunk: ScoredDocumentChunk, asked: tuple[str, ...]) -> bool:
    """Đoạn nằm đúng vị trí được hỏi hoặc là con của nó (so cả chuỗi tổ tiên, không so riêng nhãn lá)."""
    have = tuple(x.lower() for x in _position_labels(chunk))
    want = tuple(x.lower() for x in asked)
    return len(have) >= len(want) and have[: len(want)] == want


def _focus_on_position(
    chunks: list[ScoredDocumentChunk], asked: tuple[str, ...]
) -> list[ScoredDocumentChunk]:
    """Câu hỏi nêu đích danh Điều/khoản/điểm: với mỗi văn bản CÓ đoạn đúng vị trí đó, chỉ giữ đoạn đó (và con),
    cùng các đoạn cha (câu dẫn của khoản/điều) rồi đặt lên đầu. Các khoản lân cận cùng văn bản làm LLM
    trích nhầm hoặc liệt kê thừa. Văn bản không có đoạn khớp (vd. văn bản sửa đổi) giữ nguyên."""
    want = tuple(x.lower() for x in asked)
    hit_docs = {c.doc_id for c in chunks if _matches_position(c, asked)}

    def keep(c: ScoredDocumentChunk) -> bool:
        if c.doc_id not in hit_docs or _matches_position(c, asked):
            return True
        have = tuple(x.lower() for x in _position_labels(c))
        return bool(have) and have == want[: len(have)]  # đoạn cha của vị trí được hỏi

    kept = [c for c in chunks if keep(c)]
    return sorted(kept, key=lambda c: not _matches_position(c, asked))


def _render_chunks(
    chunks: list[ScoredDocumentChunk],
    budget: int,
    names: dict[str, str] | None = None,
    asked: tuple[str, ...] | None = None,
) -> str:
    lines: list[str] = []
    used = 0
    for c in chunks:
        label = f"{names[c.doc_id]}, id {c.doc_id}" if names and names.get(c.doc_id) else c.doc_id
        where = " > ".join(_position_labels(c))
        if where:
            label += f"; vị trí: {where}"
        mark = "★ " if asked and _matches_position(c, asked) else ""
        line = f"{mark}[{c.chunk_id}] (văn bản {label}) {c.content_text}"
        if used + len(line) > budget and lines:
            break
        line = line[: max(budget, 200)]  # một đoạn quá dài cũng không được vượt trần
        lines.append(line)
        used += len(line)
    return "\n".join(lines)


_STATUS_VI = {
    "CHUA_CO_HIEU_LUC": "chưa có hiệu lực",
    "CON_HIEU_LUC": "còn hiệu lực",
    "HET_HIEU_LUC_MOT_PHAN": "hết hiệu lực một phần",
    "HET_HIEU_LUC_TOAN_BO": "hết hiệu lực toàn bộ",
    "TAM_NGUNG_HIEU_LUC": "tạm ngưng hiệu lực",
    "KHONG_XAC_DINH": "chưa xác định được hiệu lực",
}


def _status(value: Any) -> str:
    code = getattr(value, "value", value)
    return f"{_STATUS_VI.get(code, code)} ({code})"


def _doc_names(request: GroundedAnswerRequest) -> dict[str, str]:
    return {d.id: d.so_ky_hieu for d in request.retrieval_context.documents if d.so_ky_hieu}


def _render_validity(request: GroundedAnswerRequest) -> str:
    v = request.validity_decision
    names = _doc_names(request)

    def who(doc_id: str) -> str:
        return f"{names[doc_id]} (id {doc_id})" if doc_id in names else doc_id

    lines = [f"- văn bản {who(r.doc_id)}: {_status(r.status)}" for r in v.document_results]
    for h in v.hierarchy_results:
        labels = " / ".join(canonical_path(h.hierarchy_path)) or "toàn văn"
        text = f'; nội dung hiệu lực: "{h.effective_text}"' if h.effective_text else ""
        src = ", ".join(h.applied_source_chunk_ids)
        lines.append(f"- {who(h.doc_id)} / {labels}: {_status(h.status)}{text} (căn cứ: {src})")
    lines += [f"- xung đột ({who(c.doc_id)}): {c.reason}" for c in v.conflicts]
    lines += [
        f"- thiếu ngày ({who(m.doc_id)}): {', '.join(m.missing_fields)}"
        for m in v.missing_effective_dates
    ]
    if not lines:
        return "chưa đánh giá hiệu lực"
    not_in_force = [r for r in v.document_results if r.status.value != "CON_HIEU_LUC"]
    if not_in_force:
        lines.insert(
            0,
            "CHÚ Ý — các văn bản sau KHÔNG ở trạng thái còn hiệu lực, phải nêu rõ khi nhắc tới: "
            + "; ".join(
                f"{who(r.doc_id)} = {_STATUS_VI.get(r.status.value, r.status.value)}"
                for r in not_in_force
            ),
        )
    return "\n".join(lines)


_ACTION_VI = {
    "BAI_BO": "bãi bỏ", "DINH_CHI_THI_HANH": "đình chỉ thi hành", "DINH_CHINH": "đính chính",
    "SUA_DOI_BO_SUNG": "sửa đổi, bổ sung", "TAM_NGUNG_HIEU_LUC": "tạm ngưng hiệu lực",
    "THAY_THE": "thay thế", "BO_SUNG": "bổ sung", "HOP_NHAT": "hợp nhất",
}  # fmt: skip
_MAX_INFO_LINES = 14
_MAX_CHANGE_LINES = 24
_MAX_TARGETS_PER_NODE = 6


def _vn_date(d: Any) -> str:
    return d.strftime("%d/%m/%Y") if d else "chưa rõ"


def _render_doc_info(request: GroundedAnswerRequest) -> str:
    """Mỗi văn bản một dòng: số hiệu, ngày ban hành, ngày có hiệu lực, trạng thái tại ngày áp dụng."""
    status = {r.doc_id: r.status.value for r in request.validity_decision.document_results}
    lines: list[str] = []
    for d in request.retrieval_context.documents:
        if not d.so_ky_hieu:
            continue
        st = _STATUS_VI.get(status.get(d.id, ""), "chưa đánh giá")
        end = f"; hết hiệu lực từ {_vn_date(d.ngay_het_hieu_luc)}" if d.ngay_het_hieu_luc else ""
        lines.append(
            f"- {d.so_ky_hieu}: ban hành {_vn_date(d.ngay_ban_hanh)}; CÓ HIỆU LỰC TỪ {_vn_date(d.ngay_co_hieu_luc)}{end}; {st}"
        )
        if len(lines) >= _MAX_INFO_LINES:
            break
    return "\n".join(lines) or "không có"


def _render_changes(request: GroundedAnswerRequest) -> str:
    """Danh sách xác định các văn bản tác động (từ cây thay đổi): ai tác động lên ai, hành động, điều/khoản, ngày hiệu lực."""
    docs = {d.id: d for d in request.retrieval_context.documents}

    def name(doc_id: str) -> str:
        d = docs.get(doc_id)
        return d.so_ky_hieu if d and d.so_ky_hieu else doc_id

    def eff(doc_id: str) -> str:
        d = docs.get(doc_id)
        return (
            f" (có hiệu lực từ {_vn_date(d.ngay_co_hieu_luc)})" if d and d.ngay_co_hieu_luc else ""
        )

    lines: list[str] = []
    seen: set[tuple[Any, ...]] = set()

    def walk(target: str, nodes: Any, depth: int) -> None:
        for n in nodes:
            if n.category.value != "LEGAL_EFFECT":
                continue
            acts = list(
                dict.fromkeys(_ACTION_VI.get(c.action.value, c.action.value) for c in n.changes)
            ) or [_ACTION_VI.get(n.relationship.value, n.relationship.value)]
            paths = list(
                dict.fromkeys(
                    " > ".join(canonical_path(c.target_hierarchy_path)) or "toàn văn"
                    for c in n.changes
                )
            )
            where = "; ".join(paths[:_MAX_TARGETS_PER_NODE]) + (
                " ..." if len(paths) > _MAX_TARGETS_PER_NODE else ""
            )
            if n.direction == "outgoing":  # văn bản cha (target) tác động lên nút
                actor, victim = name(target), name(n.document_id)
                actor_eff = eff(target)
            else:
                actor, victim = name(n.document_id), name(target)
                actor_eff = eff(n.document_id)
            key = (actor, victim, tuple(acts), where)
            if key not in seen:
                seen.add(key)
                lines.append(
                    f"- {actor}{actor_eff} {', '.join(acts)} {victim}"
                    + (f": {where}" if where else "")
                )
            if depth < 2:
                walk(n.document_id, n.affected_by, depth + 1)

    for tree in request.document_changes.document_change_trees:
        walk(tree.document_id, tree.affected_by, 1)
    if len(lines) > _MAX_CHANGE_LINES:
        lines = [*lines[:_MAX_CHANGE_LINES], f"- ... và {len(lines) - _MAX_CHANGE_LINES} dòng khác"]
    return "\n".join(lines) or "không tìm thấy văn bản tác động"


_NOT_USABLE = {"CHUA_CO_HIEU_LUC", "HET_HIEU_LUC_TOAN_BO"}


def _in_force_chunks(request: GroundedAnswerRequest) -> list[ScoredDocumentChunk]:
    """Bỏ đoạn của văn bản chưa có hiệu lực / hết hiệu lực toàn bộ tại ngày áp dụng khỏi căn cứ trả lời
    (model hay lấy nhầm nội dung của văn bản chưa hiệu lực). Trạng thái vẫn nằm trong mục "Hiệu lực".
    Nếu loại hết thì giữ nguyên để còn nêu được trạng thái."""
    chunks = request.retrieval_context.document_chunks
    bad = {
        r.doc_id
        for r in request.validity_decision.document_results
        if r.status.value in _NOT_USABLE
    }
    # Văn bản CHƯA có hiệu lực mà câu hỏi nêu đích danh thì nội dung của nó là căn cứ duy nhất để trả lời
    # (vd. "Luật số 24/2026/QH16 sửa đổi... gì?" hỏi ngày trước khi luật có hiệu lực); văn bản hết hiệu lực
    # vẫn bị loại vì đã có văn bản thay thế trong ngữ cảnh.
    upcoming = {
        r.doc_id
        for r in request.validity_decision.document_results
        if r.status.value == "CHUA_CO_HIEU_LUC"
    }
    bad -= upcoming & _named_in_query(request)
    kept = [c for c in chunks if c.doc_id not in bad]
    return kept or chunks


def _named_in_query(request: GroundedAnswerRequest) -> set[str]:
    """Văn bản mà câu hỏi nêu đích danh số hiệu (vd. "Luật số 24/2026/QH16 sửa đổi... gì?")."""
    q = re.sub(r"\s+", "", unicodedata.normalize("NFC", request.query)).lower()
    return {
        d.id for d in request.retrieval_context.documents
        if d.so_ky_hieu and re.sub(r"\s+", "", unicodedata.normalize("NFC", d.so_ky_hieu)).lower() in q
    }  # fmt: skip


def _empty(
    request: GroundedAnswerRequest, rejected: list[RejectedClaim] | None = None
) -> GroundedLegalAnswer:
    return GroundedLegalAnswer(
        answer=None, as_of_date=request.as_of_date, supported_claims=[], citations=[],
        rejected_claims=rejected or [],
    )  # fmt: skip


def _ground_claims(
    draft: AnswerDraft,
    by_id: dict[str, ScoredDocumentChunk],
    names: dict[str, str] | None = None,
) -> tuple[list[SupportedClaim], list[Citation], list[RejectedClaim]]:
    """Giữ lại claim có nguồn và trích dẫn khớp nguyên văn; claim còn lại bị loại kèm lý do.

    `names`: mã văn bản -> số hiệu, để hiểu nguồn mà model ghi bằng số hiệu."""
    supported: list[SupportedClaim] = []
    citations: list[Citation] = []
    rejected: list[RejectedClaim] = []

    by_doc: dict[str, list[str]] = {}
    for cid, ch in by_id.items():
        by_doc.setdefault(ch.doc_id, []).append(cid)
    by_number: dict[str, list[str]] = {}
    for doc_id, number in (names or {}).items():
        by_number.setdefault(_norm(number), []).extend(by_doc.get(doc_id, []))

    def resolve_label(ref: str, quote: str) -> list[str]:
        """Nguồn ghi theo nhãn trong prompt ("189/2025/NĐ-CP", "id 179347; vị trí: Điều 8"): chỉ nhận những đoạn
        của văn bản đó CHỨA nguyên văn `quote`; không đoạn nào chứa thì coi như nguồn lạ."""
        head = re.split(r"[,;]", ref, maxsplit=1)[0].strip()
        head = re.sub(r"^(?:văn bản|id)\s+", "", head, flags=re.IGNORECASE)
        wanted = _norm(quote)
        pool = by_doc.get(head) or by_number.get(_norm(head), [])
        return [c for c in pool if wanted and wanted in _norm(by_id[c].content_text)]

    def resolve(ref: str, quote: str) -> list[str]:
        """Model hay ghi mã văn bản (hoặc mã đoạn cụt) thay vì mã đoạn: đổi về các đoạn có thật.
        Claim vẫn phải có `quote` khớp nguyên văn trong các đoạn đó nên không nới lỏng việc kiểm nguồn."""
        ref = ref.strip(" []'\"")
        if ref in by_id:
            return [ref]
        if ref in by_doc:
            return by_doc[ref]
        if len(ref) >= 8:
            hits = [c for c in by_id if c.startswith(ref)]
            if len(hits) == 1:
                return hits
        return resolve_label(ref, quote)

    for claim in draft.claims:
        resolved: list[str] = []
        unresolved: list[str] = []
        for ref in claim.chunk_ids:
            got = resolve(ref, claim.quote)
            resolved.extend(got) if got else unresolved.append(ref)
        claim = claim.model_copy(update={"chunk_ids": list(dict.fromkeys(resolved)) + unresolved})
        docs = list(dict.fromkeys(by_id[c].doc_id for c in claim.chunk_ids if c in by_id))

        def reject(reason: str, claim: DraftClaim = claim, docs: list[str] = docs) -> None:
            rejected.append(
                RejectedClaim(
                    claim_id=claim.claim_id, claim=claim.claim, reason=reason, doc_ids=docs,
                    source_chunk_ids=claim.chunk_ids,
                )
            )  # fmt: skip

        if not claim.chunk_ids:
            reject("no_source")
            continue
        unknown = [c for c in claim.chunk_ids if c not in by_id]
        if unknown:
            reject(f"unknown_chunk: {', '.join(unknown)}")
            continue
        quote = _norm(claim.quote)
        source = next(
            (c for c in claim.chunk_ids if quote and quote in _norm(by_id[c].content_text)), None
        )
        shown_quote = claim.quote.strip()
        if source is None and quote:
            repaired = _repair_quote(claim.quote, [by_id[c].content_text for c in claim.chunk_ids])
            if repaired is not None:
                source = next(
                    c for c in claim.chunk_ids if _norm(repaired) in _norm(by_id[c].content_text)
                )
                shown_quote = repaired
        if source is None:
            reject("quote_not_found")
            continue
        supported.append(
            SupportedClaim(
                claim_id=claim.claim_id,
                claim=claim.claim,
                doc_ids=docs,
                source_chunk_ids=claim.chunk_ids,
            )
        )
        citations.append(
            Citation(
                citation_id=f"cit-{len(citations) + 1}", doc_id=by_id[source].doc_id,
                chunk_id=source, quote=shown_quote,
            )
        )  # fmt: skip
    return supported, citations, rejected


_IN_FORCE_NOTE = re.compile(
    r"\s*\(\s*còn hiệu lực(?:\s+từ\s+(?:ngày\s+)?[\d/\-]+)?\s*\)", re.IGNORECASE
)
_EFFECTIVE_DATE_SENTENCE = re.compile(
    r"\s*\(?\s*Ngày có hiệu lực(?:\s*:|\s+từ(?:\s+ngày)?)?\s*\d{1,2}/\d{1,2}/\d{4}\s*\)?\s*\.?",
    re.IGNORECASE,
)


def _strip_in_force_notes(answer: str, request: GroundedAnswerRequest) -> str:
    """Bỏ chú thích "(còn hiệu lực)" và câu "Ngày có hiệu lực: ..." khỏi `answer`: với văn bản đang có hiệu lực
    chúng không trả lời câu hỏi, chỉ làm câu dài thêm. Giữ nguyên khi câu hỏi hỏi về hiệu lực; trạng thái của văn bản
    KHÔNG còn hiệu lực vẫn được giữ (và `_append_missing_status` bổ sung nếu thiếu)."""
    if not answer or "hiệu lực" in request.query.lower():
        return answer
    out = _EFFECTIVE_DATE_SENTENCE.sub("", _IN_FORCE_NOTE.sub("", answer))
    return out.strip() or answer


def _append_missing_status(answer: str, request: GroundedAnswerRequest) -> str:
    """Văn bản không còn hiệu lực mà `answer` nhắc tới nhưng chưa nêu trạng thái: thêm một câu tất định."""
    if not answer:
        return answer
    text = _norm(answer)
    squashed = re.sub(r"\s+", "", text)
    docs = {d.id: d for d in request.retrieval_context.documents}
    notes = []
    for r in request.validity_decision.document_results:
        code = r.status.value
        doc = docs.get(r.doc_id)
        if code == "CON_HIEU_LUC" or not doc or not doc.so_ky_hieu:
            continue
        so = re.sub(r"\s+", "", _norm(doc.so_ky_hieu))
        label = _STATUS_VI.get(code)
        if label and so in squashed and label not in text:
            notes.append(f"{doc.so_ky_hieu} {label}")
    if not notes:
        return answer
    return f"{answer.rstrip()} Trạng thái hiệu lực tại ngày áp dụng: " + "; ".join(notes) + "."


# --- Chia việc (map -> reduce) cho câu hỏi cần nhiều nguồn -----------------------------------------
# Mô hình nhỏ dẫn thiếu đoạn khi một prompt phải gom 6+ nguồn. Bước "map": mỗi nhóm vài đoạn một lượt, mỗi
# đoạn liên quan một claim (quote vẫn kiểm nguyên văn). Bước "reduce": viết `answer` từ các claim đã kiểm.
# Ngân sách mỗi câu hỏi là 10 lượt LLM nên chỉ dùng tối đa _MAP_BATCHES + 1 lượt.
_MULTI_SOURCE_QUERY = re.compile(
    r"sửa đổi|bãi bỏ|thay thế|đối chiếu|so sánh|lập bảng|tổng hợp|những văn bản|văn bản nào|các văn bản",
    re.IGNORECASE,
)
_MAP_BATCH_SIZE = 6
_MAP_BATCHES = 2
_MAP_CHUNK_CHARS = 1_800
_MIN_CHUNKS_FOR_MAP = 3

_MAP_PROMPT = """Bạn là trợ lý pháp luật. Chỉ dựa vào các đoạn dưới đây, không dùng kiến thức ngoài.
Ngày áp dụng: {as_of}
Câu hỏi: {query}

Các đoạn trích:
{chunks}

Với MỖI đoạn có nội dung liên quan trực tiếp tới câu hỏi (sửa đổi/bãi bỏ/thay thế, hoặc quy định về điều được hỏi), tạo một
mục trong `notes`: `chunk_id` (đúng mã đoạn trong ngoặc vuông), `claim` (một câu nêu số hiệu văn bản và nội dung đoạn đó),
`quote` (chép NGUYÊN VĂN một cụm 40-200 ký tự từ chính đoạn đó, không dùng "...", không đổi dấu nháy). Bỏ qua đoạn không liên quan.
Nếu không đoạn nào liên quan, trả `notes` rỗng.
"""

_REDUCE_PROMPT = """Bạn là trợ lý pháp luật. Chỉ dựa vào các căn cứ đã kiểm chứng dưới đây, không dùng kiến thức ngoài.
Ngày áp dụng: {as_of}
Câu hỏi: {query}

Hiệu lực (do hệ thống xác định):
{validity}

Thông tin các văn bản (ngày ban hành, ngày CÓ HIỆU LỰC, trạng thái):
{doc_info}

Văn bản tác động đã tìm thấy:
{changes}

Căn cứ đã kiểm chứng (mỗi dòng một đoạn trích):
{claims}

Viết `answer` ngắn gọn bằng tiếng Việt, trả lời ĐẦY ĐỦ câu hỏi: nêu MỌI văn bản và điều/khoản có trong các căn cứ, theo từng
văn bản, không bỏ dòng nào. Mỗi lần nhắc một văn bản, nêu số hiệu; văn bản không còn hiệu lực thì ghi trạng thái trong ngoặc,
CHÉP ĐÚNG từ mục "Hiệu lực". Ngày có hiệu lực lấy từ mục "Thông tin các văn bản", không dùng ngày ban hành thay thế.
Chỉ nêu điều có trong các mục trên.
"""


class MapNote(BaseModel):
    chunk_id: str = ""
    claim: str = ""
    quote: str = ""


class MapOut(BaseModel):
    notes: list[MapNote] = Field(default_factory=list)


class ReduceOut(BaseModel):
    answer: str


def _map_order(
    request: GroundedAnswerRequest, chunks: list[ScoredDocumentChunk]
) -> list[ScoredDocumentChunk]:
    """Đoạn của văn bản được nêu đích danh trong câu hỏi lên trước; còn lại giữ thứ tự truy hồi."""
    named = _named_in_query(request)
    return sorted(chunks, key=lambda c: c.doc_id not in named)  # sắp xếp ổn định


async def _answer_map_reduce(
    request: GroundedAnswerRequest, llm: LlmClient, chunks: list[ScoredDocumentChunk]
) -> GroundedLegalAnswer | None:
    """None khi không có claim nào được kiểm chứng: người gọi quay về cách một lượt."""
    import asyncio

    as_of = request.as_of_date.isoformat() if request.as_of_date else "không nêu"
    names = _doc_names(request)
    ordered = _map_order(request, chunks)[: _MAP_BATCH_SIZE * _MAP_BATCHES]
    clipped = [
        c.model_copy(update={"content_text": c.content_text[:_MAP_CHUNK_CHARS]}) for c in ordered
    ]
    batches = [clipped[i : i + _MAP_BATCH_SIZE] for i in range(0, len(clipped), _MAP_BATCH_SIZE)]

    async def run(batch: list[ScoredDocumentChunk]) -> list[MapNote]:
        prompt = _MAP_PROMPT.format(
            as_of=as_of, query=request.query, chunks=_render_chunks(batch, 10_000, names)
        )
        try:
            return (await llm.generate_structured(prompt, MapOut)).notes
        except LlmOutputError:
            return []

    notes = [n for part in await asyncio.gather(*(run(b) for b in batches)) for n in part]
    by_id = {c.chunk_id: c for c in chunks}
    draft = AnswerDraft(
        answer="",
        claims=[
            DraftClaim(claim_id=str(i + 1), claim=n.claim, chunk_ids=[n.chunk_id], quote=n.quote)
            for i, n in enumerate(notes)
            if n.claim.strip()
        ],
    )
    supported, citations, rejected = _ground_claims(draft, by_id, _doc_names(request))
    if not supported:
        return None
    lines = "\n".join(
        f"- [{s.source_chunk_ids[0]}] {s.claim}" for s in supported if s.source_chunk_ids
    )
    prompt = _REDUCE_PROMPT.format(
        as_of=as_of,
        query=request.query,
        validity=_render_validity(request),
        doc_info=_render_doc_info(request),
        changes=_render_changes(request),
        claims=lines,
    )
    try:
        text = (await llm.generate_structured(prompt, ReduceOut)).answer.strip()
    except LlmOutputError:
        return None
    if not text:
        return None
    return GroundedLegalAnswer(
        answer=_append_missing_status(_strip_in_force_notes(text, request), request),
        as_of_date=request.as_of_date,
        supported_claims=supported,
        citations=citations,
        rejected_claims=rejected,
    )


async def answer_question(
    request: GroundedAnswerRequest,
    llm: LlmClient,
    *,
    max_prompt_chars: int = DEFAULT_MAX_PROMPT_CHARS,
    max_total_chars: int = DEFAULT_MAX_TOTAL_CHARS,
) -> GroundedLegalAnswer:
    chunks = _in_force_chunks(request)
    if not chunks:
        return _empty(request)  # không có bằng chứng: không gọi LLM, không bịa

    if len(chunks) >= _MIN_CHUNKS_FOR_MAP and _MULTI_SOURCE_QUERY.search(request.query):
        mapped = await _answer_map_reduce(request, llm, chunks)
        if mapped is not None:
            return mapped

    as_of = request.as_of_date.isoformat() if request.as_of_date else "không nêu"
    validity = _render_validity(request)
    doc_info = _render_doc_info(request)
    changes = _render_changes(request)

    asked = _asked_position(request.query)
    if asked:
        chunks = _focus_on_position(chunks, asked)

    def build(chunk_budget: int) -> str:
        return _PROMPT.format(
            as_of=as_of,
            query=request.query,
            chunks=_render_chunks(chunks, chunk_budget, _doc_names(request), asked),
            validity=validity,
            doc_info=doc_info,
            changes=changes,
        )

    budget = max_prompt_chars
    prompt = build(budget)
    # phần cố định (hướng dẫn, câu hỏi, hiệu lực) cũng tính vào trần: co dần phần đoạn trích.
    while len(prompt) > max_total_chars and budget > 200:
        budget = max(budget - (len(prompt) - max_total_chars) - 50, 200)
        prompt = build(budget)
    by_id = {c.chunk_id: c for c in chunks}
    # Bản nháp hỏng (claim không dẫn nguồn, văn bản méo/lặp do mô hình sinh lỗi) làm mọi claim bị
    # loại. LLM chạy ở nhiệt độ 0 nên hỏi lại NGUYÊN prompt luôn ra cùng kết quả: lần hai dùng
    # prompt gọn hơn (một nửa phần đoạn trích) trước khi chấp nhận "không đủ căn cứ".
    for attempt in range(_MAX_DRAFT_ATTEMPTS):
        if attempt:
            # còn trần token: thu gọn như cũ; không trần (budget rất lớn): giữ nguyên toàn bộ đoạn trích
            smaller = budget if budget >= 10**8 else max(budget // 2, _MIN_RETRY_CHUNK_CHARS)
            prompt = build(smaller) + _RETRY_NOTE
        try:
            draft = _recover_embedded_claims(await llm.generate_structured(prompt, AnswerDraft))
        except LlmOutputError:
            # đầu ra cụt/sai schema (thường do sinh dài hoặc lặp): hỏi lại với nhắc "viết ngắn gọn" thay vì bỏ cả câu
            if attempt + 1 >= _MAX_DRAFT_ATTEMPTS:
                raise
            continue
        supported, citations, rejected = _ground_claims(draft, by_id, _doc_names(request))
        if supported or (not draft.claims and not _looks_malformed(draft)):
            break

    return GroundedLegalAnswer(
        answer=_append_missing_status(_strip_in_force_notes(draft.answer, request), request)
        if supported
        else None,
        as_of_date=request.as_of_date,
        supported_claims=supported,
        citations=citations,
        rejected_claims=rejected,
    )


_VERIFY_PROMPT = """Kiểm tra câu trả lời pháp luật có đúng căn cứ không.
Câu hỏi: {query}
Câu trả lời: {answer}

Các đoạn được dùng làm căn cứ:
{chunks}

Trả về JSON `direct`: true CHỈ KHI các đoạn trên là quy định nói TRỰC TIẾP về đúng vấn đề câu
hỏi hỏi (cùng đối tượng, cùng nội dung), đủ để trả lời. Trả false khi đoạn chỉ chứa từ khóa
trùng nhưng bàn về vấn đề khác (vd. thời hạn tính giá đất không phải thời hạn sử dụng đất),
khi đoạn là biểu mẫu/tờ khai/bảng trống chứ không phải quy định, hoặc chỉ liên quan gián tiếp.
`reason`: một câu giải thích.
"""


class AnswerVerdict(BaseModel):
    direct: bool
    reason: str = ""


async def answer_is_direct(
    request: GroundedAnswerRequest, answer: GroundedLegalAnswer, llm: LlmClient
) -> bool:
    """Kiểm tra lần hai: các đoạn được trích có trả lời TRỰC TIẾP câu hỏi không (chống trả lời
    nhờ đoạn trùng từ khóa). Chỉ gọi khi mức chắc chắn thấp."""
    if answer.answer is None:
        return True
    by_id = {c.chunk_id: c for c in request.retrieval_context.document_chunks}
    cited = list(dict.fromkeys(c.chunk_id for c in answer.citations))
    chunks = "\n".join(f"[{i}] {by_id[i].content_text[:1500]}" for i in cited if i in by_id)
    prompt = _VERIFY_PROMPT.format(query=request.query, answer=answer.answer, chunks=chunks)
    verdict = await llm.generate_structured(prompt, AnswerVerdict)
    return verdict.direct
