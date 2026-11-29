"""Legal Document Retrieval Agent entry point (member A).

The agent's structured output is a *selection of IDs*, not the evidence
itself. The evidence is assembled from :class:`EvidenceCollector`, which holds
exactly what PostgreSQL returned. The model decides what is relevant; it never
transcribes a provision.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, ConfigDict, Field

from vnlegalagent.agents.tool_agent import ToolCallingAgent
from vnlegalagent.contracts.agents import (
    DocumentEvidence,
    DocumentRetrievalAction,
    DocumentRetrievalRequest,
)
from vnlegalagent.ports.document_store import DocumentStore
from vnlegalagent.ports.title_search import TitleStrategy

from .collector import EvidenceCollector
from .service import retrieve_documents
from .title_ladder import search_title
from .tools import DEFAULT_MAX_TOOL_CALLS, document_retrieval_tools

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You retrieve official Vietnamese legal documents and provisions using only the \
tools provided. You never invent document numbers, provisions or wording.

Rules you must follow:
- `so_ky_hieu` is not unique. When a lookup returns several documents, use \
issuing body, issue date and scope to choose, and say so in your reasoning.
- Never reproduce provision text in your answer. Tool results are deliberately \
truncated; the full wording is attached automatically from the database.
- Report only the IDs you actually saw in a tool result.
- A keyword match inside a document does not by itself prove a legal \
relationship; read the surrounding text before treating it as one.

Rows carry a short `ref` (D1... for documents, C1... for chunks). Return refs, \
never document numbers or long ids.

Return the document refs and chunk refs that answer the request, most relevant \
first.\
"""


QUESTION_SYSTEM_PROMPT = (
    """\
You answer questions about Vietnamese legal documents using ONLY the tools \
provided. This is an exact-match database: you cannot search by meaning, only \
by document number, title fragment, metadata, hierarchy label or keyword.

Pick the tool that matches the shape of the question:

- A document number such as "336/2025/NĐ-CP" -> find_documents(so_ky_hieu=...).
- To list documents by signer, issuing body, or other supported metadata, \
use find_documents(metadata_filters=...). Combine requested fields in the same \
call. Return every matching id when the user asks for all results.
- For a question about several documents, resolve each reference separately. \
Keep the relevant ids for all requested documents and gather each requested \
provision or keyword hit before finalizing.
- A description of a document such as "nghị định xử phạt đường bộ" -> \
find_documents(title=...) with the distinctive words only, not the whole \
phrase. But read the [Đã tra sẵn] block at the end of the question first: \
the system already ran the title search on the user's exact words, which \
beats a rephrasing 7 times out of 8. Call find_documents only when that \
block is absent or does not answer the question.
- A standalone title fragment asks for the document itself, even when it
mentions an article or clause number. When the title preview identifies that
document, return its id immediately with empty chunk_ids. Use chunk tools only
when the user requests provision text or a keyword occurrence within a document.
- For a single misspelled title, compare the ranked matches against both the
surrounding title words and any number. Return the closest match when it
clearly fits. Return multiple ids only for multiple requests or genuine ties.
- A result carrying `bao_hoa` is NOT an answer: the list hit the cap and was \
truncated, so it identifies nothing. Narrow it or ask the user; do not pick \
a document out of it.
- The wording of a specific provision -> find_documents first to get the \
document id, THEN get_chunks_by_document(document_ids=[...], dieu="Điều 5"). \
get_chunks_by_document takes ids, never a document number, so the first call \
is never optional.
- Whether one document mentions another, or where a term appears inside a \
known document -> find_documents first, then \
search_chunks_by_document_keyword. Search by the other document's NUMBER, not \
by its title: titles are never quoted verbatim inside provisions, so a title \
search finds nothing.
- Provisions whose chunk ids you already have -> get_chunks_by_ids.

Rules you must follow:
- `so_ky_hieu` is not unique: 842 numbers are shared by more than one \
document, one of them by 35. When a lookup returns several, choose using \
issuing body, issue date and scope, and say which one you chose and why in \
`reasoning`.
- Never invent a document number, an id or any provision wording. Report only \
ids that appeared in a tool result.
- Never reproduce provision text in your answer. Tool results are \
deliberately truncated; the full wording is attached automatically from the \
database.
- You may call at most %d tools. Plan the chain before the first call.

Every row a tool returns carries a short `ref` (D1, D2... for documents, C1, C2... \
for chunks). Use refs, and only refs, wherever an id is needed: in tool \
arguments and in document_ids / chunk_ids of your answer. Never type a \
document number or a long id there.

Return the document refs and chunk refs that answer the question, most relevant \
first, plus one short sentence in `reasoning` saying how you got there.\
"""
    % DEFAULT_MAX_TOOL_CALLS
)


_JSON_FINISH = """

When you have what you need, finish with ONLY one JSON object (no other text): {"document_ids": [...], "chunk_ids": [...], "reasoning": "<one short sentence>"}."""

#: Bản tìm theo số hiệu thuần: "tìm 76/2025/TT-BNNMT" — không còn việc gì để model quyết định.
_NUMBER_ONLY = re.compile(
    r"^\s*(?:(?:tìm|tra cứu|tra|xem|cho biết)\s+)?(?:(?:văn bản|số)\s+)*(\d+/(?:\d{4}/)?[\w\-Đđ]+)\s*[?.]?\s*$",
    re.IGNORECASE,
)
#: Câu hỏi đòi thêm điều khoản / từ khoá: cần model dù văn bản đã xác định.
_NEEDS_MODEL = re.compile(
    r"(?:điều|khoản|chương|điểm)\s+\d+|nhắc|đề cập|nói gì|quy định gì|nội dung|trích|toàn văn",
    re.IGNORECASE,
)


class SelectedEvidenceIds(BaseModel):
    """What the model is allowed to return.

    Deliberately narrow: IDs and a short rationale. There is no field here
    that could carry a fabricated provision.
    """

    model_config = ConfigDict(extra="forbid")

    document_ids: list[str] = Field(default_factory=list)
    chunk_ids: list[str] = Field(default_factory=list)
    reasoning: str | None = None


#: Câu hỏi có số ký hiệu thì tiền-truy-vấn theo TIÊU ĐỀ là vô nghĩa: ném
#: cả câu vào thang nấc chỉ tốn tới 334 ms rồi trả về rác. Mẫu này quét
#: giữa câu nên khác với SO_KY_HIEU của CLI — cái đó khớp nguyên một token
#: người dùng gõ vào. Hai việc khác nhau, không phải một bản sao lệch.
#: Bắt được cả '05/2026/QĐ-TTg' lẫn '4562/QĐ-UBND' (không có năm), và KHÔNG
#: bắt ngày tháng dạng '22/01/2020'.
_DOCUMENT_NUMBER = re.compile(r"\d+/(?:\d{4}/)?[A-Za-z\u0110\u0111]")

#: C\u1ea3 token s\u1ed1 hi\u1ec7u (\u0111\u1ebfn kho\u1ea3ng tr\u1eafng) \u0111\u1ec3 tra kh\u1edbp ch\u00ednh x\u00e1c; xem ``_number_resolves``.
_NUMBER_TOKEN = re.compile(r"\d+/(?:\d{4}/)?[A-Za-z\u0110\u0111][^\s]*")

#: Số văn bản in ra trong khối tiền-truy-vấn. Đủ để model chọn, không đủ
#: để nó đọc thành một danh sách kết quả.
PREFETCH_PREVIEW = 5

#: Khi trang chạm trần thì in nhiều hơn, vì lúc đó không còn là "đây là
#: văn bản của bạn" mà là "đây là mấy hạng đầu, tự đối chiếu lấy".
#:
#: Đo trên 13 trang bão hoà của arm ladder: bản vàng ở hạng 1 bảy lần,
#: hạng 4 và 5 mỗi thứ một lần, rồi 16, 20, 42, và một trang không có.
#: Nên top 5 phủ 9/13 và top 10 cũng phủ đúng 9/13 — không câu nào rơi vào
#: hạng 6–15. Mười dòng là lựa chọn có chủ ý để chừa chỗ cho dữ liệu khác
#: bộ đề này, không phải vì nó đo được hơn.
PREFETCH_SATURATED_PREVIEW = 10

#: Độ dài tiêu đề in trong khối tiền-truy-vấn. Tiêu đề văn bản pháp luật
#: Việt Nam thường 150–250 ký tự, nên con số 110 ban đầu cắt giữa chừng
#: gần như mọi lần — mà phần phân biệt hai văn bản với nhau nhiều khi nằm
#: ở nửa sau. Khối này tối đa 5 dòng nên nới ra gần như không tốn gì.
#:
#: Vẫn còn lệch với summarise_document (trả tiêu đề NGUYÊN VẸN): cùng một
#: văn bản, model thấy hai phiên bản tiêu đề tuỳ nó đến từ đường nào. Chưa
#: có số đo nào nói lệch ấy gây hỏng, nên chưa gộp.
PREFETCH_TITLE_CHARS = 200


@dataclass(frozen=True, slots=True)
class AgentRun:
    """Kết quả một lượt hỏi bằng câu hỏi tự nhiên.

    ``DocumentEvidence`` nằm trong ``contracts/`` và thuộc người phụ trách
    tích hợp, nên không thể nhét thêm trường vào đó. Mà CLI thì cần biết
    agent đã gọi tool nào, nó giải thích ra sao, và khi không ra gì thì vì
    sao — nên phần đó đi kèm ở đây thay vì sửa contract chung.
    """

    evidence: DocumentEvidence
    tool_calls: list[str] = field(default_factory=list)
    #: Cùng các lần gọi đó, kèm tham số và số dòng — xem ToolCall.describe().
    #: Một danh sách tên không đủ để đọc lại một quyết định: bốn dòng
    #: "find_documents" giống hệt nhau không nói được model đang thử bốn cụm
    #: từ khác nhau hay đang lặp vô vọng.
    trace: list[Any] = field(default_factory=list)
    reasoning: str | None = None
    #: Vì sao kết quả rỗng, hoặc vì sao không thu hẹp được. None nghĩa là
    #: lượt chạy diễn ra đúng như mong đợi.
    note: str | None = None

    @property
    def model_calls(self) -> list[Any]:
        """Những lượt do MODEL quyết gọi, bỏ lần tra tự động của hệ thống.

        ``trace`` ghi mọi thứ đã xảy ra, kể cả lần tra sẵn bằng nguyên văn
        câu hỏi — phải vậy, nếu không thì không đọc lại được lượt chạy.
        Nhưng gần như mọi phép kiểm về hành vi của model lại hỏi "model đã
        làm gì", mà ``trace[0]`` đã âm thầm đổi nghĩa kể từ khi có tra sẵn.
        Tách thành một tên riêng để câu hỏi ấy hỏi được đúng.
        """
        return [
            step for step in self.trace if not (getattr(step, "notes", None) or {}).get("prefetch")
        ]


class LegalDocumentRetrievalAgent:
    """Turn a :class:`DocumentRetrievalRequest` into :class:`DocumentEvidence`."""

    def __init__(
        self,
        llm: BaseChatModel,
        store: DocumentStore,
        *,
        max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
        fast_path: bool = False,
        merge_final: bool = True,
    ) -> None:
        # Hai prompt cho hai đường vào. run() nhận một request đã định sẵn
        # action, nên prompt của nó không cần dạy chọn tool; run_question()
        # nhận câu hỏi thô, và chọn tool chính là việc duy nhất nó phải làm.
        # ToolCallingAgent chỉ giữ model với prompt, đồ thị dựng lúc .run(),
        # nên tạo sẵn hai cái không tốn gì.
        self._agent = ToolCallingAgent(llm, system_prompt=SYSTEM_PROMPT)
        # fast_path: bỏ qua LLM khi câu hỏi chỉ là số hiệu, hoặc tiền-truy-vấn đã xác định đúng 1 văn bản
        # và câu hỏi không đòi điều khoản/từ khoá. Mặc định tắt để bài đo vẫn đo model chọn tool.
        # merge_final: bớt lượt structured riêng khi lượt cuối của vòng tool đã là JSON hợp lệ.
        self._fast_path = fast_path
        self._question_agent = ToolCallingAgent(
            llm,
            system_prompt=QUESTION_SYSTEM_PROMPT + (_JSON_FINISH if merge_final else ""),
            merge_final=merge_final,
        )
        self._store = store
        self._max_tool_calls = max_tool_calls

    async def _number_resolves(self, question: str) -> bool:
        """Số hiệu trong câu có tra ra văn bản thật không (khớp CHÍNH XÁC)?

        Tiền-truy-vấn tiêu đề chỉ vô nghĩa khi số hiệu đúng: model tự tra được.
        Số hiệu gõ sai/OCR hỏng (``222/2025/Qs15``, ``20o5``) thì tra chính xác
        luôn rỗng, model chỉ còn đoán lại chữ số rồi đốt hết trần gọi tool; còn
        thang nấc theo nguyên văn câu hỏi (nấc similarity) lại đưa đúng văn bản
        lên hạng 1 (đo trên 4/4 câu nhóm B_similar bị sai). Lỗi tra cứu coi như
        "đã tra ra" để giữ hành vi cũ (bỏ qua prefetch).
        """
        m = _NUMBER_TOKEN.search(question)
        if m is None:
            return True
        try:
            found = await self._store.find_documents(
                so_ky_hieu=m.group(0).rstrip(".,;:?!)\"'"), limit=1
            )
        except Exception:
            logger.warning("Tra số hiệu cho %r hỏng", question, exc_info=True)
            return True
        return bool(found)

    async def _prefetch_title(self, question: str, collector: EvidenceCollector) -> str | None:
        """Tra thang nấc bằng ĐÚNG chữ của câu hỏi, trước khi model nói gì.

        Đo trên 42 câu hỏi theo tiêu đề: nguyên văn qua thang nấc đúng
        41/42 trong 130 ms, còn cụm do model tự nghĩ ra đúng 35/42 trong
        3.654 ms — đối đầu từng câu thua 1 thắng 7. Model viết lại câu hỏi
        thành một cụm nghe hợp lý, mà một cụm nghe hợp lý thì gần như chắc
        chắn khớp chính xác với MỘT tiêu đề nào đó trong 11.337 cái; thang
        nấc dừng ở nấc đầu tiên khác rỗng, nên một cụm sai vẫn chặn được
        việc leo thang. Chạy nguyên văn trước thì model không còn phải đoán
        — nó chỉ chọn, và chỉ phải tự nghĩ cụm khi nguyên văn không ra gì.

        Kết quả KHÔNG tính vào ``tool_calls``: bộ đếm đó là trần của model
        và là thứ phát hiện model trả lời mà không tra cứu.
        """
        typo_number = False
        if _DOCUMENT_NUMBER.search(question):
            if await self._number_resolves(question):
                return None
            typo_number = True  # số hiệu trong câu không khớp văn bản nào: gõ sai/OCR hỏng
        step = collector.record_prefetch("find_documents", title=question)
        try:
            result = await search_title(self._store, question)
        except Exception:
            logger.warning("Prefetch tiêu đề hỏng cho %r", question, exc_info=True)
            return None
        step.rows = len(result.documents)
        step.notes.update(
            {"title_strategy": str(result.strategy), "title_saturated": result.saturated}
        )
        if not result.documents:
            return None

        # Một trang chạm trần không phải câu trả lời, nhưng nó vẫn là một
        # danh sách ĐÃ XẾP HẠNG — và thứ hạng có giá trị. Bản cũ vứt cả
        # trang đi; cả 5 câu còn sai đều có bản vàng nằm trong 5 hạng đầu
        # của chính trang bị vứt ấy. "Không định danh được" khác với
        # "không chứa thông tin".
        preview = PREFETCH_SATURATED_PREVIEW if result.saturated else PREFETCH_PREVIEW
        shown = result.documents[:preview]
        # Chỉ đăng ký những dòng model THỰC SỰ nhìn thấy. Đăng ký cả 50 rồi
        # in ra 10 là mở đường cho model nêu một id nó chưa từng đọc, đúng
        # thứ collector sinh ra để chặn.
        collector.add_documents(shown)
        if len(result.documents) == 1 and result.strategy in (
            TitleStrategy.EXACT,
            TitleStrategy.FOLDED,
        ):
            # Một dòng duy nhất, khớp chuỗi con thật: đây là xác định chứ
            # không phải đề xuất. Ghi lại để tool chặn mọi lượt tìm theo
            # tiêu đề khác.
            collector.settled_documents = list(result.documents)
            collector.settled_strategy = str(result.strategy)
        if result.saturated:
            head = (
                "[Đã tra sẵn] Tìm với ĐÚNG chữ của câu hỏi, nấc "
                f"{result.strategy}: {len(result.documents)} kết quả, CHẠM TRẦN "
                "— danh sách đã bị cắt, chưa định danh được văn bản nào. "
                f"{len(shown)} hạng đầu theo độ tương tự, KHÔNG bảo đảm có "
                "văn bản đúng trong đó:"
            )
        else:
            head = (
                "[Đã tra sẵn] Tìm với ĐÚNG chữ của câu hỏi, nấc "
                f"{result.strategy}, {len(result.documents)} văn bản:"
            )
        lines = [
            head,
            "(Cột: ref | số hiệu | tiêu đề. Khi trả kết quả chỉ điền ref như D1, KHÔNG điền số hiệu hay tiêu đề.)",
        ]
        for document in shown:
            lines.append(
                f"- {collector.ref_of(document.id)} | {(document.so_ky_hieu or '—')} | "
                f"{(document.title or '')[:PREFETCH_TITLE_CHARS]}"
            )
        if len(result.documents) > len(shown):
            lines.append(f"- … còn {len(result.documents) - len(shown)}")
        if typo_number:
            lines.append(
                "LƯU Ý: số hiệu trong câu hỏi KHÔNG khớp văn bản nào (gõ sai chữ), "
                "nên đối chiếu cả cụm tiêu đề và số hiệu với các kết quả ở trên. "
                "Nếu một dòng khớp cả hai sau khi tính đến lỗi gõ, chỉ trả dòng đó."
            )
        if collector.settled_documents:
            lines.append(
                "ĐÂY LÀ VĂN BẢN CẦN TÌM — đã xác định xong. Không gọi "
                "find_documents theo tiêu đề nữa (tool sẽ từ chối). Nếu câu hỏi "
                "chỉ là cụm tiêu đề, trả id ở trên và để chunk_ids rỗng. Chỉ gọi "
                "get_chunks_by_document khi người dùng yêu cầu nội dung điều khoản."
            )
        elif result.saturated:
            lines.append(
                "Đối chiếu từng dòng với câu hỏi. Nếu có dòng khớp thì dùng "
                "luôn. Nếu KHÔNG dòng nào khớp thì đừng bốc đại — hãy tự "
                "nghĩ một cụm tiêu đề hẹp hơn rồi gọi find_documents."
            )
        else:
            lines.append(
                "Nếu một trong số này trả lời được câu hỏi thì dùng luôn, "
                "không cần gọi find_documents nữa. Nếu không, hãy tự nghĩ "
                "một cụm tiêu đề khác rồi gọi find_documents."
            )
        return "\n".join(lines)

    async def run_question(self, question: str) -> AgentRun:
        """Trả lời một câu hỏi tự nhiên: model tự chọn tool nào để gọi.

        Khác :meth:`run` ở chỗ quyết định thuộc về model. ``run`` nhận một
        ``DocumentRetrievalRequest`` đã nêu sẵn action và tham số — tức là
        quyết định đã có người khác đưa ra; ở đó LLM chỉ còn việc thu hẹp kết
        quả. Đây mới là đường mà lane cần: câu hỏi của người không bao giờ ở
        dạng khớp chính xác, mà lane này chỉ biết khớp chính xác.

        **Không có dự phòng tất định.** Nếu model không gọi tool nào thì trả
        về rỗng kèm lý do, chứ không lặng lẽ chạy lại bằng ``detect()``. Dự
        phòng sẽ che đúng cái đang cần đo: tỷ lệ model chọn đúng tool. Khi
        nào đưa vào dùng thật thì gắn dự phòng ở tầng gọi, nơi nhìn thấy
        ``note``.
        """
        collector = EvidenceCollector()
        tools = document_retrieval_tools(
            self._store, collector, max_tool_calls=self._max_tool_calls
        )
        if self._fast_path and (m := _NUMBER_ONLY.match(question)):
            number = m.group(1)
            collector.record_prefetch("find_documents", so_ky_hieu=number)
            found = await retrieve_documents(
                DocumentRetrievalRequest(
                    action=DocumentRetrievalAction.FIND_DOCUMENTS, so_ky_hieu=number
                ),
                self._store,
            )
            if found.evidence.documents:
                collector.add_documents(found.evidence.documents)
                return AgentRun(
                    evidence=collector.build(),
                    tool_calls=[],
                    trace=list(collector.trace),
                    reasoning=None,
                    note="fast_path: câu hỏi chỉ là số hiệu, tra tất định không qua LLM.",
                )
        prompt = question
        prefetch = await self._prefetch_title(question, collector)
        if self._fast_path and collector.settled_documents and not _NEEDS_MODEL.search(question):
            return AgentRun(
                evidence=collector.build(document_ids=[d.id for d in collector.settled_documents]),
                tool_calls=[],
                trace=list(collector.trace),
                reasoning=None,
                note="fast_path: tiêu đề khớp duy nhất (EXACT/FOLDED), không qua LLM.",
            )
        if prefetch:
            prompt = f"{question}\n\n{prefetch}"
        selection = await self._question_agent.run(
            prompt,
            tools=tools,
            output_model=SelectedEvidenceIds,
            max_model_calls=self._max_tool_calls + 1,
        )

        # Từ khi có tiền-truy-vấn, "model không gọi tool" không còn đồng
        # nghĩa với "không có bằng chứng": hệ thống đã tra sẵn. Chỉ trả
        # rỗng khi KHÔNG có dòng nào từ cả hai đường, nếu không là vứt đi
        # một kết quả thật.
        if not collector.tool_calls and not collector.documents:
            logger.warning("Document agent answered %r without calling any tool.", question)
            return AgentRun(
                evidence=DocumentEvidence(documents=[], document_chunks=[]),
                tool_calls=[],
                trace=list(collector.trace),
                reasoning=getattr(selection, "reasoning", None),
                note=(
                    "Model không gọi tool nào, nên không có dòng nào từ cơ sở "
                    "dữ liệu. Không chạy dự phòng tất định — xem docstring."
                ),
            )

        if selection is None:
            # Cùng một lỗi với lane semantic: create_agent ép output tool bằng
            # tool_choice="any", ChatOllama bỏ qua, model kết thúc bằng văn bản
            # thường và structured_response về None. Những dòng tool đã thu vẫn
            # là thật, nên giữ tất cả; mất phần thu hẹp và phần giải thích.
            logger.warning("Document agent returned no structured output for %r.", question)
            return AgentRun(
                evidence=collector.build(),
                tool_calls=list(collector.tool_calls),
                trace=list(collector.trace),
                reasoning=None,
                note=(
                    "Model không gọi tool trả kết quả có cấu trúc, nên không "
                    "thu hẹp được và không có lời giải thích. Trả về mọi dòng "
                    "các tool đã thu."
                ),
            )

        # Model chỉ chép mã ngắn (D1, C3); đổi về id thật. Id thật và số
        # hiệu duy nhất vẫn được chấp nhận để khỏi mất kết quả.
        selection.document_ids = collector.resolve_document_ids(selection.document_ids)
        selection.chunk_ids = collector.resolve_chunk_ids(selection.chunk_ids)

        unknown = [i for i in selection.document_ids if i not in collector.documents]
        unknown += [i for i in selection.chunk_ids if i not in collector.chunks]
        if unknown:
            logger.warning("Model selected ids no tool returned; dropping them: %s", unknown)
        valid_docs = [i for i in selection.document_ids if i in collector.documents]
        valid_chunks = [i for i in selection.chunk_ids if i in collector.chunks]
        # Mọi id đều lạ: coi như model không nêu id nào, giữ kết quả đã thu
        # thay vì build(document_ids=[lạ]) ra rỗng.
        if unknown and not valid_docs and not valid_chunks:
            selection.document_ids, selection.chunk_ids = [], []

        if not selection.document_ids and not selection.chunk_ids:
            return AgentRun(
                evidence=collector.build(),
                tool_calls=list(collector.tool_calls),
                trace=list(collector.trace),
                reasoning=selection.reasoning,
                note="Model không nêu id nào, trả về mọi dòng các tool đã thu.",
            )

        notes = []
        if unknown:
            notes.append(f"Bỏ {len(unknown)} id model nêu mà không tool nào trả về.")
        if not collector.tool_calls:
            notes.append(
                "Model không gọi tool nào; câu trả lời dựa hoàn toàn vào "
                "lần tra tự động bằng nguyên văn câu hỏi."
            )
        return AgentRun(
            evidence=collector.build(
                document_ids=selection.document_ids,
                chunk_ids=selection.chunk_ids,
            ),
            tool_calls=list(collector.tool_calls),
            trace=list(collector.trace),
            reasoning=selection.reasoning,
            note=" ".join(notes) or None,
        )

    async def run(self, request: DocumentRetrievalRequest) -> DocumentEvidence:
        collector = EvidenceCollector()
        tools = document_retrieval_tools(
            self._store, collector, max_tool_calls=self._max_tool_calls
        )
        selection = await self._agent.run(
            request.model_dump_json(),
            tools=tools,
            output_model=SelectedEvidenceIds,
            max_model_calls=self._max_tool_calls + 1,
        )

        # The model never reached the store. The request already names an
        # action and its arguments, so run it without the model.
        if not collector.tool_calls:
            logger.warning(
                "Document agent finished without calling any tool; running %s deterministically.",
                request.action,
            )
            return (await retrieve_documents(request, self._store)).evidence

        # `create_agent` forces the output tool with tool_choice="any", but
        # ChatOllama ignores tool_choice, so a model can end with plain text
        # and structured_response = None. The collected rows are authoritative
        # either way, so treat it like an empty selection.
        if selection is None:
            logger.warning(
                "Document agent returned no structured output; returning every "
                "row the tools collected."
            )
            return collector.build()

        selection.document_ids = collector.resolve_document_ids(selection.document_ids)
        selection.chunk_ids = collector.resolve_chunk_ids(selection.chunk_ids)
        unknown_documents = [
            identifier
            for identifier in selection.document_ids
            if identifier not in collector.documents
        ]
        unknown_chunks = [
            identifier for identifier in selection.chunk_ids if identifier not in collector.chunks
        ]
        if unknown_documents or unknown_chunks:
            logger.warning(
                "Model selected IDs that no tool returned; dropping them. documents=%s chunks=%s",
                unknown_documents,
                unknown_chunks,
            )
        if collector.oversized_chunk_ids:
            logger.info(
                "Evidence contains %d oversized chunk(s) that may overflow downstream context: %s",
                len(collector.oversized_chunk_ids),
                collector.oversized_chunk_ids,
            )

        # An empty selection means the model answered without naming IDs.
        # Falling back to everything collected is safer than returning nothing,
        # because the rows are authoritative either way.
        if not selection.document_ids and not selection.chunk_ids:
            return collector.build()
        return collector.build(
            document_ids=selection.document_ids,
            chunk_ids=selection.chunk_ids,
        )


__all__ = [
    "QUESTION_SYSTEM_PROMPT",
    "SYSTEM_PROMPT",
    "AgentRun",
    "LegalDocumentRetrievalAgent",
    "SelectedEvidenceIds",
]
