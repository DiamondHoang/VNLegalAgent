"""Chấm agent so với đường tất định trên bộ đối chứng.

Hai chế độ, cùng một bộ câu hỏi, cùng một cơ sở dữ liệu:

``deterministic``  detect() đoán kiểu truy vấn bằng regex rồi chạy thẳng SQL.
                   Đây là đường đang dùng, và là mốc so sánh.
``agent``          LLM tự chọn tool trong 5 tool.

Ba con số được báo, và chúng đo ba thứ khác nhau::

    chọn đúng tool   agent có gọi đúng (chuỗi) tool mà câu hỏi đòi không
    ra đúng kết quả  văn bản/điều khoản đúng có nằm trong bằng chứng không
    thời gian        mỗi câu mất bao lâu

Tách ba thứ ra vì chúng có thể lệch nhau, và chỗ lệch mới là chỗ đáng sửa.
Chọn đúng tool mà sai kết quả nghĩa là lỗi ở tầng truy vấn. Chọn sai tool mà
vẫn ra đúng nghĩa là câu hỏi quá dễ, bộ đề cần siết.

Lưu sau MỖI câu. 84 câu nhân ~6 giây là tám phút; mất điện giữa chừng mà phải
chạy lại từ đầu thì không ai chạy lần hai.

Chạy::

    cd D:\\VNLegalAgent
    python experiments\\agent_toolchoice\\run_eval.py --mode deterministic
    python experiments\\agent_toolchoice\\run_eval.py --mode agent
    python experiments\\agent_toolchoice\\run_eval.py --report

Script tự thêm ``src/`` vào sys.path nên chạy từ gốc repo là đủ, không cần
đặt PYTHONPATH. ``.env`` cũng tìm được bất kể đứng ở đâu.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))

DEFAULT_SET = os.path.join(HERE, "eval_set.json")
DEFAULT_OUT = os.path.join(HERE, "results.json")


#: os.replace ném PermissionError (WinError 5) trên Windows khi một tiến
#: trình khác đang giữ file đích mở. Hàm này được gọi sau MỖI câu, nên nó
#: tạo rồi thay 84 file JSON liên tiếp trong vài giây — Defender quét file
#: vừa tạo là ca đụng thường gặp nhất. Đợi một nhịp là xong.
SAVE_RETRY_DELAYS = (0.1, 0.2, 0.3, 0.5, 0.8)


def save(path: str, payload: dict) -> None:
    """Ghi nguyên tử, có thử lại.

    Không nuốt lỗi ở lần cuối: nếu thật sự không ghi được thì phải dừng
    hẳn, vì từ đó trở đi mọi câu chấm được đều không còn được lưu.
    """
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    for delay in (*SAVE_RETRY_DELAYS, None):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if delay is None:
                raise
            time.sleep(delay)


#: Trần danh sách của find_documents. Chạm trần nghĩa là còn nữa nhưng bị
#: cắt, tức chưa định danh được gì — xem title_ladder.DEFAULT_LADDER_LIMIT.
LIST_CAP = 50


#: Ghi tên tool là không đủ để chẩn đoán. Một lượt chạy cho ra bốn dòng
#: find_documents giống hệt nhau, và nếu không thấy THAM SỐ thì không có
#: cách nào biết model đang thử bốn cụm khác nhau hay đang lặp một truy
#: vấn vô vọng — mà hai thứ đó đòi hai cách sửa trái ngược. Quan trọng
#: hơn: không thấy tham số thì không biết model có truyền nguyên văn câu
#: hỏi xuống hay đã tự sửa nó trước khi gọi tool.
def calls_of(trace) -> list[dict]:
    """Dấu vết của agent, dạng ghi được xuống JSON."""
    rows = []
    for step in trace:
        rows.append({
            "name": getattr(step, "name", None),
            "arguments": jsonable(getattr(step, "arguments", {}) or {}),
            "rows": getattr(step, "rows", None),
            "refused": bool(getattr(step, "refused", False)),
            "notes": jsonable(getattr(step, "notes", {}) or {}),
        })
    return rows


def jsonable(value):
    """json.dump không có default=; ép mọi thứ lạ về chuỗi tại đây."""
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def score(entry: dict, documents: list, chunks: list, tools: list[str],
          notes: dict, calls: list[dict] | None = None) -> dict:
    """Chấm một câu. Mỗi tiêu chí trả về True/False riêng, không gộp điểm.

    Gộp thành một con số sẽ che mất chuyện một câu có thể chọn đúng tool mà
    ra sai kết quả, hoặc ngược lại — mà đó mới là thông tin dùng được.
    """
    want = entry["expected_tools"]
    # Đúng thứ tự, cho phép chen giữa: model được phép thử thêm, miễn là
    # chuỗi cần thiết có mặt đúng trình tự.
    #
    # Chấm trên chuỗi CÓ KỂ lần tra sẵn, không chỉ lượt model gọi. Từ khi
    # có tiền-truy-vấn, 8/14 câu nhóm exact model không còn gọi
    # find_documents nữa — nó lấy id từ khối tra sẵn rồi đi thẳng sang
    # get_chunks_by_document. Đó đúng là điều cần đạt, nhưng thước cũ chấm
    # thành trượt, nên mọi cải tiến theo hướng này đều hiện ra như bước lùi.
    effective = [c.get("name") for c in (calls or [])] or list(tools)
    it = iter(effective)
    tool_ok = all(any(t == w for t in it) for w in want)

    ids = [getattr(d, "id", None) for d in documents]
    doc_ok = entry["expect_doc_id"] in ids
    doc_rank = ids.index(entry["expect_doc_id"]) + 1 if doc_ok else None

    result = {
        "tool_ok": tool_ok,
        "tools": tools,
        "tools_effective": effective,
        "doc_ok": doc_ok,
        "doc_rank": doc_rank,
        "n_documents": len(documents),
        "n_chunks": len(chunks),
    }

    if "expect_dieu" in entry:
        label = entry["expect_dieu"]
        result["chunk_ok"] = any(
            label in json.dumps(getattr(c, "hierarchy_path", None) or {}, ensure_ascii=False)
            for c in chunks
        )
    if "expect_keyword" in entry:
        kw = entry["expect_keyword"]
        result["chunk_ok"] = any(kw in (getattr(c, "content_text", "") or "") for c in chunks)
    if "expect_rung" in entry:
        got = notes.get("title_strategy")
        result["rung"] = got
        result["rung_ok"] = got == entry["expect_rung"]
    return result


async def run(args) -> None:
    from vnlegalagent.contracts import DocumentRetrievalRequest
    from vnlegalagent.infrastructure.postgres.connection import (
        PostgresSettings, create_connection_pool,
    )
    from vnlegalagent.infrastructure.postgres.document_store import PostgresDocumentStore
    from vnlegalagent.retrieval.document.service import retrieve_documents
    from vnlegalagent.retrieval.document.title_ladder import search_title
    from vnlegalagent.retrieval.document_cli import detect

    entries = json.load(open(args.eval_set, encoding="utf-8"))["entries"]
    if args.mode == "ladder":
        # Arm này đo THANG NẤC, mà thang nấc chỉ chạy trên title. Nhóm A,
        # C, D hỏi bằng số ký hiệu nên không có gì để đo; chấm chúng ở đây
        # sẽ tạo ra ba dòng 0/14 trông rất giống thất bại.
        entries = [e for e in entries if e["group"].startswith("B_")]
    out = args.out
    state = {"modes": {}}
    if os.path.exists(out):
        state = json.load(open(out, encoding="utf-8"))
    state["modes"][args.mode] = runs_of(state, args.mode)
    runs = state["modes"][args.mode]
    while len(runs) < args.repeat:
        runs.append({})

    # Một dòng thiếu trường mà bản harness hiện tại ghi là một dòng không
    # dùng được: báo cáo sẽ lặng lẽ bỏ qua nó. Bỏ đi và chấm lại, nếu
    # không thì xoá results.json bằng tay mới là cách duy nhất đúng và ai
    # quên thì đọc một bảng khuyết mà không biết mình đang đọc gì.
    stale = 0
    plan = []
    for done in runs[: args.repeat]:
        for i in [k for k, r in done.items() if "tools_effective" not in r]:
            done.pop(i)
            stale += 1
        plan.append([e for e in entries if e["id"] not in done])
    if stale:
        print(f"{stale} dòng cũ thiếu trường harness hiện ghi — chấm lại")
    remaining = sum(len(t) for t in plan)
    print(f"chế độ {args.mode}: {args.repeat} lượt, còn {remaining} câu phải chấm")
    if not remaining:
        return

    pool = await create_connection_pool(PostgresSettings.from_env())
    store = PostgresDocumentStore(pool)
    agent = None
    if args.mode == "agent":
        from vnlegalagent.config import LLMSettings
        from vnlegalagent.retrieval.cli import _build_chat_model
        from vnlegalagent.retrieval.document.agent import LegalDocumentRetrievalAgent

        settings = LLMSettings.from_env()
        print(f"LLM {settings.model} ({settings.base_url})")
        agent = LegalDocumentRetrievalAgent(_build_chat_model(settings), store)

    try:
        for attempt, todo in enumerate(plan, start=1):
            if not todo:
                continue
            done = runs[attempt - 1]
            if args.repeat > 1:
                print(f"-- lượt {attempt}/{args.repeat} ({len(todo)} câu)")
            for i, entry in enumerate(todo, start=1):
                started = time.perf_counter()
                try:
                    if args.mode == "ladder":
                        # Câu hỏi xuống NGUYÊN VĂN, không qua LLM, nhưng có
                        # thang nấc. Đây là ô còn trống giữa hai arm kia:
                        # deterministic bỏ thang nấc, agent sửa câu hỏi trước
                        # khi thang nấc kịp chạy.
                        ladder = await search_title(store, entry["question"])
                        documents = ladder.documents
                        chunks = []
                        tools = ["find_documents"]
                        notes = {"title_strategy": str(ladder.strategy),
                                 "title_note": ladder.as_note()}
                        calls = [{
                            "name": "find_documents",
                            "arguments": {"title": entry["question"]},
                            "rows": len(documents),
                            "refused": False,
                            "notes": jsonable(notes),
                        }]
                    elif agent is not None:
                        run_result = await agent.run_question(entry["question"])
                        evidence = run_result.evidence
                        documents = evidence.documents
                        chunks = evidence.document_chunks
                        tools = list(run_result.tool_calls)
                        calls = calls_of(run_result.trace)
                        notes: dict = {}
                        for step in run_result.trace:
                            notes.update(getattr(step, "notes", {}) or {})
                    else:
                        lookup = detect(entry["question"])
                        evidence = await retrieve_documents(
                            DocumentRetrievalRequest(action=lookup.action, **lookup.arguments),
                            store,
                        )
                        documents = evidence.documents
                        chunks = evidence.document_chunks
                        # detect() trả về một ACTION, không phải tên tool của
                        # agent. So "FIND_DOCUMENTS" với "find_documents" sẽ luôn
                        # sai và cột này in 0/84 — một con số trông như thất bại
                        # trong khi thực ra là so nhầm đơn vị. Quy về cùng cách
                        # đặt tên để hai chế độ so được với nhau.
                        tools = [lookup.action.value.lower()]
                        # detect() không đi qua lớp tool nên không có dấu vết;
                        # dựng lại một lượt gọi tương đương để hai chế độ đọc
                        # được bằng cùng một mắt.
                        calls = [{
                            "name": tools[0],
                            "arguments": jsonable(dict(lookup.arguments)),
                            "rows": len(evidence.documents),
                            "refused": False,
                            "notes": {},
                        }]
                        notes = {}
                    row = score(entry, documents, chunks, tools, notes, calls)
                    row["calls"] = calls
                    row["error"] = None
                except Exception as error:  # một câu hỏng không được giết cả lượt
                    row = {"error": f"{type(error).__name__}: {error}",
                           "tool_ok": False, "doc_ok": False}
                row["ms"] = round((time.perf_counter() - started) * 1000, 1)
                row["group"] = entry["group"]
                done[entry["id"]] = row
                save(out, state)
                mark = "o" if row.get("doc_ok") else "."
                print(
                    f"  [{i}/{len(todo)}] {mark} {entry['id']:<22} "
                    f"{row['ms']:>8.0f} ms",
                    flush=True,
                )
    finally:
        await pool.close()
    print(f"\n{out}")


def mean(values) -> float:
    return sum(values) / len(values) if values else 0.0


def first_title_argument(calls) -> str | None:
    """Cụm tiêu đề đầu tiên MODEL gửi xuống tool, nếu có.

    Bỏ qua lần tra sẵn: tham số của nó luôn đúng bằng câu hỏi, nên tính cả
    nó vào thì bảng "model có truyền nguyên văn không" sẽ báo nguyên văn
    100% ở mọi lượt chạy — một con số hoàn hảo và hoàn toàn vô nghĩa.
    """
    for call in calls or []:
        if (call.get("notes") or {}).get("prefetch"):
            continue
        title = (call.get("arguments") or {}).get("title")
        if isinstance(title, str) and title.strip():
            return title
    return None


def runs_of(state: dict, mode: str) -> list[dict]:
    """Các lượt chạy của một chế độ, luôn trả về danh sách.

    Bản đầu lưu một dict phẳng vì chỉ có một lượt. Giữ lại đường đọc cũ thay
    vì bắt xoá results.json: một người chạy xong năm lượt agent rồi bị bắt
    làm lại từ đầu chỉ vì đổi cấu trúc file là mất hai mươi phút vô ích.
    """
    value = state.get("modes", {}).get(mode)
    if value is None:
        return []
    if isinstance(value, dict):
        return [value] if value else []
    return value


def report(args) -> None:
    state = json.load(open(args.out, encoding="utf-8"))
    entries = {e["id"]: e for e in json.load(open(args.eval_set, encoding="utf-8"))["entries"]}
    modes = [m for m in ("deterministic", "ladder", "agent") if runs_of(state, m)]
    if not modes:
        raise SystemExit("chưa có kết quả nào")

    runs = {m: runs_of(state, m) for m in modes}
    last = {m: runs[m][-1] for m in modes}
    groups = sorted({e["group"] for e in entries.values()})
    width = max(len(g) for g in groups) + 2

    # Tỷ lệ dựng thành chuỗi TRƯỚC rồi mới căn lề. Bản đầu viết
    # f"{tool}/{len(rows):>12}" — độ rộng áp lên mẫu số chứ không lên cả phân
    # số, nên các cột dính vào nhau và bảng đọc thành số rác.
    def cell(hits: float, total: int, exact: bool) -> str:
        text = f"{hits:g}/{total}" if exact else f"{hits:.1f}/{total}"
        return text.rjust(13)

    print()
    for m in modes:
        if len(runs[m]) > 1:
            print(f"  {m}: trung bình của {len(runs[m])} lượt")
    head = f"  {'nhóm':<{width}}{'n':>4}"
    for m in modes:
        head += f"{m[:6] + ' tool':>13}{m[:6] + ' đúng':>13}{'ms':>9}"
    print(head)
    print("  " + "-" * (len(head) - 2))

    for g in groups + ["TỔNG"]:
        ids = [i for i, e in entries.items() if g == "TỔNG" or e["group"] == g]
        line = f"  {g:<{width}}{len(ids):>4}"
        for m in modes:
            per_run = []
            for run in runs[m]:
                rows = [r for r in (run.get(i) for i in ids) if r]
                if rows:
                    per_run.append(rows)
            if not per_run:
                line += f"{'-':>13}{'-':>13}{'-':>9}"
                continue
            n = len(per_run[0])
            tool = mean([sum(1 for r in rows if r.get("tool_ok")) for rows in per_run])
            doc = mean([sum(1 for r in rows if r.get("doc_ok")) for rows in per_run])
            ms = mean([sum(r.get("ms", 0) for r in rows) / len(rows) for rows in per_run])
            one = len(per_run) == 1
            line += cell(tool, n, one) + cell(doc, n, one) + f"{ms:>9,.0f}"
        print(line)

    # Dao động giữa các lượt. Một thay đổi 1–2 câu trông như tiến bộ trên
    # bảng trên, nhưng cùng một code chạy lại đã cho lệch tới 2 câu, và có
    # câu tự lật ba lần. Không có cột này thì không cách nào phân biệt một
    # cải tiến thật với một lần tung đồng xu.
    for m in modes:
        if len(runs[m]) < 2:
            continue
        print(f"\n  {m}: số câu ĐÚNG qua từng lượt")
        header = f"    {'nhóm':<{width}}"
        for k in range(len(runs[m])):
            header += f"{'lượt ' + str(k + 1):>9}"
        header += f"{'trung bình':>12}{'min–max':>10}"
        print(header)
        for g in groups + ["TỔNG"]:
            ids = [i for i, e in entries.items() if g == "TỔNG" or e["group"] == g]
            counts = []
            for run in runs[m]:
                rows = [r for r in (run.get(i) for i in ids) if r]
                if rows:
                    counts.append(sum(1 for r in rows if r.get("doc_ok")))
            if not counts:
                continue
            line = f"    {g:<{width}}"
            for c in counts:
                line += f"{c:>9}"
            spread = f"{min(counts)}–{max(counts)}"
            line += f"{mean(counts):>12.1f}{spread:>10}"
            print(line)

    # Các bảng dưới đây đọc LƯỢT CUỐI. Gộp chúng qua nhiều lượt sẽ trộn hai
    # lần chạy khác nhau thành một dấu vết không có thật.
    if any(len(runs[m]) > 1 for m in modes):
        print("\n  (các bảng dưới đây đọc lượt cuối cùng)")

    # Nấc của thang tiêu đề, chỉ có nghĩa ở nhóm B.
    for m in modes:
        rung = collections.Counter()
        for i, e in entries.items():
            r = last[m].get(i)
            if r and "rung" in r:
                rung[f"{e.get('expect_rung')} -> {r.get('rung')}"] += 1
        if rung:
            print(f"\n  nấc thang tiêu đề ({m}) — kỳ vọng -> thực tế:")
            for k, v in sorted(rung.items()):
                print(f"    {k:<34} {v}")

    # Bản vàng nằm ở HẠNG nào, không chỉ "có trong danh sách hay không".
    #
    # Cột "đúng" ở trên là recall@50: bản vàng nằm đâu đó trong 50 dòng
    # trả về là tính đúng. Đo trên dữ liệu thật thì ba câu có bản vàng ở
    # hạng 16, 20 và 42 — người dùng nhìn năm dòng đầu sẽ không thấy. Thước
    # @50 tâng bốc mọi arm như nhau nên so sánh vẫn công bằng, nhưng con số
    # tuyệt đối thì không.
    #
    # Bão hoà tính lại từ n_documents chứ không đọc từ bản ghi: như vậy
    # dòng cũ cũng đọc được, không phải chấm lại cả lượt agent.
    print()
    print("  nhóm B — bản vàng nằm ở hạng nào:")
    print(f"    {'':<16}{'@1':>6}{'@5':>6}{'@50':>6}{'chạm trần':>12}")
    for m in modes:
        rows = [last[m][i] for i, e in entries.items()
                if e["group"].startswith("B_") and i in last[m]]
        if not rows:
            continue
        ranks = [r.get("doc_rank") for r in rows]
        at1 = sum(1 for k in ranks if k == 1)
        at5 = sum(1 for k in ranks if k and k <= 5)
        at50 = sum(1 for k in ranks if k)
        sat = sum(1 for r in rows if (r.get("n_documents") or 0) >= LIST_CAP)
        print(f"    {m:<16}{at1:>6}{at5:>6}{at50:>6}{sat:>12}   (n={len(rows)})")

    # Model có truyền nguyên văn câu hỏi xuống tool không.
    #
    # Thang nấc tiêu đề sinh ra để hấp thụ khuyết tật của câu hỏi: thiếu
    # dấu thì nấc FOLDED lo, đảo từ thì nấc SIMILARITY lo. Nếu model tự
    # sửa câu hỏi trước khi gọi tool thì nó làm trùng việc của thang nấc —
    # và một kết quả EXACT khác rỗng nhưng SAI sẽ chặn luôn việc leo thang,
    # vì thang dừng ở nấc đầu tiên trả về khác rỗng.
    for m in modes:
        tally = collections.Counter()
        rewritten = []
        for i, e in entries.items():
            if not e["group"].startswith("B_"):
                continue
            r = last[m].get(i)
            if not r:
                continue
            if "calls" not in r:
                # Bản ghi từ lần chạy trước khi tham số được lưu. Đếm
                # riêng, không trộn vào kết luận.
                tally["bản ghi cũ — chưa lưu tham số"] += 1
                continue
            sent = first_title_argument(r["calls"])
            if sent is None:
                tally["không gọi tool nào có title"] += 1
                continue
            verbatim = sent.strip() == e["question"].strip()
            key = ("nguyên văn" if verbatim else "đã sửa")
            key += ", đúng" if r.get("doc_ok") else ", SAI"
            tally[key] += 1
            if not verbatim:
                rewritten.append((i, e["question"], sent, r.get("doc_ok"),
                                  r.get("rung"), r.get("n_documents")))
        if not tally:
            continue
        print(f"\n  nhóm B, {m}: model có truyền nguyên văn câu hỏi xuống tool không?")
        for k, v in sorted(tally.items()):
            print(f"    {k:<34} {v}")
        if rewritten:
            print(f"\n    {len(rewritten)} câu model TỰ SỬA trước khi gọi (10 câu đầu):")
            for i, q, sent, ok, rung, ndoc in rewritten[:10]:
                mark = "o" if ok else "."
                print(f"      {mark} {i:<22} hỏi : {q[:44]}")
                print(f"        {'':<22} gửi : {sent[:44]:<46} nấc={rung} n_doc={ndoc}")

    # Câu nào sai, và sai mấy lượt trên mấy. Đây là chỗ phân biệt một lỗi
    # cấu trúc với một lần model đổi ý: sai 4/4 là thứ đáng sửa, sai 1/4 là
    # nhiễu và sửa theo nó là tinh chỉnh vào tiếng ồn.
    m = modes[-1]
    total_runs = len(runs[m])
    fails = collections.Counter()
    for run in runs[m]:
        for i, r in run.items():
            if not r.get("doc_ok"):
                fails[i] += 1
    if fails:
        print(f"\n  {len(fails)} câu SAI ở chế độ {m} ({total_runs} lượt) — từng lượt gọi:")
        for i, k in sorted(fails.items(), key=lambda p: (-p[1], p[0])):
            tag = f"sai {k}/{total_runs}" if total_runs > 1 else ""
            print(f"    {i:<22} {entries[i]['question'][:44]:<46}{tag}")
            r = next((run[i] for run in reversed(runs[m])
                      if i in run and not run[i].get("doc_ok")), None)
            if r is None:
                continue
            if r.get("error"):
                print(f"        lỗi: {r['error'][:90]}")
            for c in (r.get("calls") or []):
                shown = ", ".join(
                    f"{k2}={v!r}" for k2, v in (c.get("arguments") or {}).items()
                )
                tail = "bị trần từ chối" if c.get("refused") else f"{c.get('rows')} dòng"
                if (c.get("notes") or {}).get("prefetch"):
                    tail += "  [tra sẵn, không phải model gọi]"
                strat = (c.get("notes") or {}).get("title_strategy")
                if strat:
                    tail += f", nấc {strat}"
                print(f"        {c.get('name')}({shown[:70]}) -> {tail}")
            if "calls" not in r:
                print("        (bản ghi cũ — chạy lại để có tham số)")
            elif not r["calls"]:
                print("        (model không gọi tool nào)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("deterministic", "ladder", "agent"))
    parser.add_argument("--report", action="store_true")
    parser.add_argument(
        "--repeat", type=int, default=1,
        help="chạy lại N lượt, lưu riêng từng lượt. Chênh 1–2 câu giữa "
             "hai lượt giống hệt nhau là chuyện đã đo được, nên một con "
             "số đơn lẻ không nói được gì về một thay đổi nhỏ.",
    )
    parser.add_argument("--eval-set", default=DEFAULT_SET)
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat phải >= 1")
    if args.report:
        report(args)
    elif args.mode:
        asyncio.run(run(args))
    else:
        parser.error("cần --mode hoặc --report")


if __name__ == "__main__":
    main()
