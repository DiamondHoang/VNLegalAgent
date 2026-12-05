"""Test agent 2: Legal Document Retrieval Agent, trên tập RIÊNG dataset/agent-tests/legal_document_retrieval.json (84 câu).

Tập sinh từ văn bản thật trong kho, mỗi câu chỉ chọn văn bản có `so_ky_hieu` duy nhất nên đáp án tra lại được.
Sáu nhóm x 14: A số ký hiệu, B tiêu đề (exact/folded/similar), C Điều, D từ khóa.

Chạy:  cd backend && ../.venv/Scripts/python.exe scripts/agents/test_legal_document_retrieval.py
Cấu hình từ .env (không có tham số dòng lệnh):
  LEGAL_DOCUMENT_RETRIEVAL_MODE   deterministic | ladder | agent
      deterministic  regex đoán kiểu truy vấn rồi chạy thẳng `retrieve_documents` (mốc so sánh, không LLM)
      ladder         tìm tiêu đề bằng thang nấc EXACT -> FOLDED (bỏ dấu) -> SIMILARITY (trigram); không LLM, chỉ nhóm B
      agent          LLM tự chọn công cụ trong 5 tool (LegalDocumentRetrievalAgent), có tra sẵn tiêu đề
  khóa/model NVIDIA_*/NVIDIA_AGENT_* (chỉ mode agent), POSTGRES_* (cần kho đầy đủ POSTGRES_DB=vnla_full,
  migration 001_title_search.sql cho nấc FOLDED/SIMILARITY), TEST_CONCURRENCY (mode agent), TEST_LIMIT.
Metrics: document-set precision/recall/F1, exact match, metadata filters and values, chunks, tool calls.
Kết quả: results/agent-tests/legal_document_retrieval/{trace.jsonl,result.json,report.md,run.log} (mỗi lần chạy ghi đè kết quả cũ).
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import AgentTest, run_all

from vnlegalagent.agents.legal_document_retrieval import retrieve_documents
from vnlegalagent.agents.legal_document_retrieval.title_ladder import search_title
from vnlegalagent.config import Settings
from vnlegalagent.contracts.agents import DocumentRetrievalAction, DocumentRetrievalRequest
from vnlegalagent.infrastructure.postgres import PostgresStore, create_pool

QUESTION_TIMEOUT = (
    600  # giây/câu: một câu treo (LLM có lúc treo hàng phút) không làm kẹt cả lượt chạy
)
CHUNK_ID = re.compile(r"^\S+_\d{6}_[0-9a-f]{12}$")
SO_KY_HIEU = re.compile(r"^'?[\w.\-]+/[\w./\-]+$")
DOCUMENT_ID = re.compile(r"^(?:\d+|[0-9a-f]{8}-[0-9a-f-]{20,}|[a-z]+_\d+)$", re.I)


def detect(text: str) -> tuple[DocumentRetrievalAction, dict]:
    """Đoán kiểu tra cứu từ chuỗi gõ vào (cụ thể nhất trước)."""
    v = text.strip()
    if CHUNK_ID.match(v):
        return DocumentRetrievalAction.GET_CHUNKS_BY_IDS, {"chunk_ids": [v]}
    if " " not in v and SO_KY_HIEU.match(v):
        return DocumentRetrievalAction.FIND_DOCUMENTS, {"so_ky_hieu": v}
    if " " not in v and DOCUMENT_ID.match(v):
        return DocumentRetrievalAction.GET_DOCUMENTS_BY_IDS, {"document_ids": [v]}
    return DocumentRetrievalAction.FIND_DOCUMENTS, {"title": v}


_USAGE: contextvars.ContextVar[Any] = contextvars.ContextVar("usage", default=None)
_EVENTS: contextvars.ContextVar[Any] = contextvars.ContextVar("events", default=None)


class _Proxy:
    """Trạng thái riêng từng câu (mỗi asyncio task một bản) để chạy song song không lẫn trace/token."""

    def __init__(self, var, factory):
        self._var, self._factory = var, factory

    def _get(self):
        v = self._var.get()
        if v is None:
            v = self._factory()
            self._var.set(v)
        return v

    def reset(self):
        self._var.set(self._factory())

    def __getattr__(self, name):
        return getattr(self._get(), name)

    def __getitem__(self, k):
        return self._get()[k]

    def __setitem__(self, k, v):
        self._get()[k] = v

    def __iter__(self):
        return iter(self._get())

    def keys(self):
        return self._get().keys()


USAGE = _Proxy(
    _USAGE, lambda: {"input_tokens": 0, "output_tokens": 0, "llm_calls": 0}
)  # token cả câu
EVENTS = _Proxy(_EVENTS, list)  # trace hội thoại LLM/tool của câu đang chạy (mode agent)


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _snip(text, n):
    s = text if isinstance(text, str) else json.dumps(_jsonable(text), ensure_ascii=False)
    return s if len(s) <= n else s[:n] + f"... (+{len(s) - n} ký tự)"


def _trace_handler():
    from langchain_core.callbacks import BaseCallbackHandler

    class Trace(BaseCallbackHandler):
        def __init__(self):
            self.t0: dict = {}

        def on_chat_model_start(self, serialized, messages, *, run_id, **kw):
            self.t0[run_id] = time.perf_counter()

        def on_llm_start(self, serialized, prompts, *, run_id, **kw):
            self.t0[run_id] = time.perf_counter()

        def on_llm_end(self, response, *, run_id=None, **kw):
            ms = round((time.perf_counter() - self.t0.pop(run_id, time.perf_counter())) * 1000)
            for gen in response.generations[0]:
                msg = getattr(gen, "message", None)
                um = getattr(msg, "usage_metadata", None) or {}
                tin, tout = um.get("input_tokens"), um.get("output_tokens")
                if tin is None:  # nhà cung cấp trả usage trong llm_output
                    tu = (response.llm_output or {}).get("token_usage") or {}
                    tin, tout = tu.get("prompt_tokens"), tu.get("completion_tokens")
                USAGE["input_tokens"] += tin or 0
                USAGE["output_tokens"] += tout or 0
                USAGE["llm_calls"] += 1
                EVENTS.append({"type": "llm", "ms": ms, "input_tokens": tin, "output_tokens": tout,
                               "finish_reason": (getattr(msg, "response_metadata", None) or {}).get("finish_reason"),
                               "content": _snip(getattr(msg, "content", gen.text) or "", 1500),
                               "tool_calls": _jsonable(getattr(msg, "tool_calls", []) or [])})  # fmt: skip

        def on_tool_start(self, serialized, input_str, **kw):
            EVENTS.append(
                {
                    "type": "tool_call",
                    "name": (serialized or {}).get("name"),
                    "input": _snip(input_str, 500),
                }
            )

        def on_tool_end(self, output, **kw):
            EVENTS.append(
                {"type": "tool_result", "output": _snip(getattr(output, "content", output), 1500)}
            )

        def on_tool_error(self, error, **kw):
            EVENTS.append({"type": "tool_error", "error": _snip(str(error), 500)})

        def on_llm_error(self, error, **kw):
            EVENTS.append(
                {"type": "llm_error", "error": _snip(f"{type(error).__name__}: {error}", 500)}
            )

    return Trace()


def _call(name, arguments, rows, notes=None):
    return {
        "name": name,
        "arguments": _jsonable(arguments),
        "rows": rows,
        "refused": False,
        "notes": _jsonable(notes or {}),
    }


async def run_deterministic(store, q: str) -> dict:
    action, args = detect(q)
    res = await retrieve_documents(DocumentRetrievalRequest(action=action, **args), store)
    ev = res.evidence
    tools = [action.value.lower()]
    return {"documents": ev.documents, "chunks": ev.document_chunks, "tools": tools, "notes": {},
            "calls": [_call(tools[0], args, len(ev.documents))]}  # fmt: skip


async def run_ladder(store, q: str) -> dict:
    r = await search_title(store, q)
    notes = {"title_strategy": str(r.strategy), "title_note": r.as_note()}
    return {"documents": r.documents, "chunks": [], "tools": ["find_documents"], "notes": notes,
            "calls": [_call("find_documents", {"title": q}, len(r.documents), notes)]}  # fmt: skip


def make_agent_runner(settings: Settings, limiter=None):
    """Agent gọi công cụ: LLM tự chọn trong 5 tool, có tra sẵn tiêu đề bằng nguyên văn câu hỏi. Model NVIDIA theo .env.

    `limiter`: bộ hạn mức RPM dùng chung với các bước LLM khác (e2e truyền của runtime); None thì tạo riêng.
    """
    from vnlegalagent.agents.legal_document_retrieval.agent import LegalDocumentRetrievalAgent
    from vnlegalagent.infrastructure.llm import build_rate_limiter
    from vnlegalagent.infrastructure.llm.rate_limited_chat import build_agent_chat

    model = build_agent_chat(
        settings, limiter or build_rate_limiter(settings.limits, settings),
        callbacks=[_trace_handler()],
        extra_body=(
            {"chat_template_kwargs": {"enable_thinking": False}} if settings.nvidia_reasoning_effort == "off"
            else {"reasoning_effort": settings.nvidia_reasoning_effort} if settings.nvidia_reasoning_effort else None
        ),  # "off": tắt thinking như infrastructure/llm/openai_compat.py
    )  # fmt: skip
    agent_ref: dict = {}

    async def run(store, q: str) -> dict:
        agent = agent_ref.setdefault("a", LegalDocumentRetrievalAgent(model, store))
        EVENTS.reset()
        USAGE.reset()
        res = await agent.run_question(q)
        notes: dict = {}
        calls = []
        for s in res.trace:
            notes.update(getattr(s, "notes", {}) or {})
            calls.append({"name": s.name, "arguments": _jsonable(s.arguments), "rows": s.rows,
                          "refused": bool(s.refused), "notes": _jsonable(s.notes)})  # fmt: skip
        return {"documents": res.evidence.documents, "chunks": res.evidence.document_chunks,
                "tools": list(res.tool_calls), "notes": notes, "calls": calls,
                "reasoning": res.reasoning, "note": res.note, "events": list(EVENTS), "usage": dict(USAGE)}  # fmt: skip

    return run


def _doc_metrics(rows: list[dict]) -> dict:
    return {
        key: round(sum(r.get(key, 0) for r in rows) / max(len(rows), 1), 4)
        for key in ("precision", "recall", "f1", "exact_set", "n_documents")
    }


def score(entry: dict, out: dict) -> dict:
    calls = out["calls"]
    model_calls = [
        c for c in calls if not c.get("refused") and not c.get("notes", {}).get("prefetch")
    ]
    effective = [c["name"] for c in model_calls]
    if "expect_rung" in entry and "find_documents" not in effective:
        # A successful title prefetch supplies the document lookup even if
        # the model subsequently calls a different tool.
        effective.extend(
            c["name"]
            for c in calls
            if c.get("notes", {}).get("prefetch") and c.get("rows") and not c.get("refused")
        )
    documents = {d.id: d.model_dump(mode="json") for d in out["documents"]}
    expected = set(entry["expect_doc_ids"])
    hits = len(expected & documents.keys())
    row = {
        "doc_ok": hits == len(expected),
        "exact_set": expected == documents.keys(),
        "precision": hits / len(documents) if documents else 0.0,
        "recall": hits / len(expected),
        "f1": 2 * hits / (len(expected) + len(documents)),
        "tool_ok": not (Counter(entry["expected_tools"]) - Counter(effective)),
        "n_documents": len(documents),
        "n_chunks": len(out["chunks"]),
        "tools": out["tools"],
        "tools_effective": effective,
        "calls": calls,
        "model_tool_calls": len(model_calls) if "events" in out else None,
        "model_tool_rounds": sum(bool(event.get("tool_calls")) for event in out["events"])
        if "events" in out
        else None,
        "tool_refusals": sum(bool(c.get("refused")) for c in calls),
        "returned_documents": list(documents.values()),
        "missing_doc_ids": sorted(expected - documents.keys()),
        "extra_doc_ids": sorted(documents.keys() - expected),
    }
    if filters := entry.get("expect_filters"):
        row["filters_ok"] = any(
            c["name"] == "find_documents" and c["arguments"].get("metadata_filters") == filters
            for c in model_calls
        )
    if metadata := entry.get("expect_metadata"):
        row["metadata_ok"] = all(
            doc_id in documents
            and all(documents[doc_id][field] == value for field, value in fields.items())
            for doc_id, fields in metadata.items()
        )
    if checks := entry.get("expect_chunks"):
        row["chunk_ok"] = all(
            any(
                c.doc_id == check["doc_id"]
                and (
                    "dieu" not in check
                    or f'"{check["dieu"]}"'
                    in json.dumps(c.hierarchy_path or {}, ensure_ascii=False)
                )
                and (
                    "keyword" not in check
                    or check["keyword"].casefold() in (c.content_text or "").casefold()
                )
                for c in out["chunks"]
            )
            for check in checks
        )
    row["returned_chunks"] = [
        {"chunk_id": c.chunk_id, "doc_id": c.doc_id, "hierarchy": json.dumps(c.hierarchy_path or {}, ensure_ascii=False)[:200],
         "text": (c.content_text or "")[:200]} for c in out["chunks"][:30]
    ]  # fmt: skip
    row["n_chunks_returned_total"] = len(out["chunks"])
    for k in ("reasoning", "note", "events", "usage"):
        if out.get(k) is not None:
            row[k] = out[k]
    row["expected"] = {k: entry[k] for k in entry if k.startswith("expect_")}
    row["question"] = entry["question"]
    if "expect_rung" in entry:
        got = out["notes"].get("title_strategy")
        row["rung"] = got
        row["rung_ok"] = got == entry["expect_rung"]
    row["case_ok"] = all(
        row.get(key, True)
        for key in ("exact_set", "tool_ok", "filters_ok", "metadata_ok", "chunk_ok", "rung_ok")
    )
    return row


async def main(mode: str):
    settings = Settings()
    t = AgentTest(
        "legal_document_retrieval",
        uses_llm=(mode == "agent"),
        dataset_ext="json",
        key="id",
        settings=settings,
        variant=mode,
    )
    t.knobs = {
        "LEGAL_DOCUMENT_RETRIEVAL_MODE": mode,
        "POSTGRES_DB": settings.postgres_db,
        "TEST_CONCURRENCY": t.concurrency,
    }
    if settings.postgres_db == "vnla":
        sys.exit(
            "Đặt POSTGRES_DB=vnla_full trong .env (corpus đầy đủ; bộ 84 câu lấy văn bản từ đó)."
        )
    entries = json.loads(t.dataset_path.read_text(encoding="utf-8"))["entries"]
    if mode == "ladder":
        entries = [e for e in entries if "expect_rung" in e]  # thang nấc chỉ chạy trên tiêu đề
    if t.limit:
        entries = entries[: t.limit]

    pool = await create_pool(settings.postgres_dsn)
    store = PostgresStore(pool)
    runner = {"deterministic": run_deterministic, "ladder": run_ladder}.get(
        mode
    ) or make_agent_runner(settings)
    state: dict[str, dict] = dict(t.prev)
    todo = [e for e in entries if e["id"] not in state]
    sem = asyncio.Semaphore(t.concurrency if mode == "agent" else 1)
    done = 0

    async def one(e: dict) -> None:
        nonlocal done
        async with sem:
            EVENTS.reset()
            USAGE.reset()
            t0 = time.perf_counter()
            try:
                row = score(
                    e, await asyncio.wait_for(runner(store, e["question"]), QUESTION_TIMEOUT)
                )
                row["error"] = None
            except Exception as exc:
                row = {"doc_ok": False, "tool_ok": False, "error": f"{type(exc).__name__}: {str(exc)[:160]}",
                       "question": e["question"], "expected": {k: e[k] for k in e if k.startswith("expect_")},
                       "events": list(EVENTS), "usage": dict(USAGE)}  # fmt: skip
            row["id"] = e["id"]
            row["group"] = e["group"]
            row["ms"] = round((time.perf_counter() - t0) * 1000, 1)
            state[e["id"]] = row
            t.write_case(row)
            done += 1
            t.log(
                f"[{done}/{len(todo)}] {'o' if row['doc_ok'] else '.'} {e['id']} {row['ms']:.0f} ms"
            )

    try:
        await asyncio.gather(*(one(e) for e in todo))
    finally:
        await pool.close()

    rows = [state[e["id"]] for e in entries if e["id"] in state]
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)

    def block(rs: list[dict]) -> dict:
        out = {"n": len(rs), "doc_ok": sum(bool(r["doc_ok"]) for r in rs), "tool_ok": sum(bool(r["tool_ok"]) for r in rs),
               "avg_ms": round(sum(r.get("ms", 0) for r in rs) / len(rs)) if rs else 0, **_doc_metrics(rs)}  # fmt: skip
        out["case_ok"] = sum(r.get("case_ok", False) for r in rs)
        for metric in ("model_tool_calls", "model_tool_rounds", "tool_refusals"):
            values = [r[metric] for r in rs if r.get(metric) is not None]
            if values:
                out[f"avg_{metric}"] = round(sum(values) / len(values), 2)
        for criterion in ("rung_ok", "filters_ok", "metadata_ok", "chunk_ok"):
            applicable = [r[criterion] for r in rs if criterion in r]
            if applicable:
                out[criterion] = sum(applicable)
                out[f"{criterion}_n"] = len(applicable)
        return out

    summary = {
        "mode": mode,
        "all": block(rows),
        "groups": {k: block(v) for k, v in sorted(groups.items())},
    }
    t.finish(summary, rows)
    return t


if __name__ == "__main__":
    asyncio.run(run_all("legal_document_retrieval", ["deterministic", "ladder", "agent"], main))
