"""Dựng bộ đối chứng đo xem agent có chọn ĐÚNG tool không.

Mọi câu hỏi ở đây sinh ra từ văn bản THẬT trong kho, nên đáp án không phải do
ai phán mà tra lại được: số ký hiệu, document id, nhãn Điều và từ khoá đều lấy
thẳng từ ``data/export/metadata.json`` và ``data/processed/document_chunks.json``.

=========================================================================
VÌ SAO CHỈ LẤY VĂN BẢN CÓ ``so_ky_hieu`` DUY NHẤT
=========================================================================

842 số ký hiệu bị trùng, một cái trùng tới 35 văn bản. Nếu lấy một cái trùng
làm đáp án thì không chấm được: agent trả về "sai" văn bản vẫn có thể là đúng
theo nghĩa nào đó, và điểm số sẽ đo sự mơ hồ của bộ câu hỏi chứ không đo agent.
Trong 11.337 văn bản có 2.678 cái số ký hiệu duy nhất — thừa sức.

=========================================================================
BỐN NHÓM, ỨNG VỚI BỐN KHẢ NĂNG CỦA LANE
=========================================================================

``A_so_ky_hieu``   "nghị định 336/2025/NĐ-CP"
                   -> find_documents(so_ky_hieu=...)

``B_tieu_de``      "nghị định xử phạt vi phạm hành chính trong hoạt động đường bộ"
                   -> find_documents(title=...)

``C_dieu``         "điều 5 của <văn bản> quy định gì"
                   -> find_documents -> get_chunks_by_document(dieu=...)

``D_tu_khoa``      "<văn bản A> có nhắc tới <số hiệu B> không"
                   -> find_documents -> search_chunks_by_document_keyword

=========================================================================
BA MỨC KHÓ CHO NHÓM B, ĐỂ ĐO THANG TÌM TIÊU ĐỀ
=========================================================================

``exact``     cụm từ cắt nguyên văn từ tiêu đề      -> nấc EXACT phải trả lời
``folded``    cùng cụm đó nhưng bỏ hết dấu          -> nấc FOLDED phải trả lời
``similar``   cùng cụm đó, xáo thứ tự và bỏ bớt từ  -> nấc SIMILARITY phải trả lời

Sinh máy móc từ chính tiêu đề thật, nên đáp án không đổi giữa ba mức — chỉ độ
khó đổi. Đó là cách duy nhất đo được từng nấc mà không phải tự viết tay rồi tự
tin rằng mình viết công bằng.

Chạy::

    python experiments/agent_toolchoice/build_eval_set.py
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import unicodedata

DEFAULT_SEED = 20261012

#: Số hiệu văn bản bất kỳ, dùng để loại cụm tiêu đề chỉ duy nhất nhờ trích dẫn
#: chéo chứ không nhờ nội dung riêng của nó.
CROSS_REF = re.compile(r"\d+\s*/\s*\d{4}\s*/")


def _load_fold():
    """Mượn đúng ``fold()`` mà lane đang dùng, không viết lại.

    Lần đầu tôi tự viết lại hai dòng NFD và nó SAI: ``đ`` không mang dấu kết
    hợp nên NFD để nguyên, trong khi ``unaccent`` của PostgreSQL đổi thành
    ``d``. Câu hỏi "bỏ dấu" sinh ra từ bản sai sẽ không bao giờ khớp nấc
    FOLDED, và bảng điểm sẽ đổ lỗi cho agent vì một lỗi của bộ đề.

    Nạp thẳng theo đường dẫn file: đi qua package sẽ kéo theo contracts/,
    thứ cần Python 3.11+ mà script này không cần.
    """
    import importlib.util
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "..", "..", "src", "vnlegalagent", "infrastructure",
                        "postgres", "title_search.py")
    spec = importlib.util.spec_from_file_location("_title_search", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.fold


fold = _load_fold()


def title_body(title: str) -> str:
    """Bỏ phần "Nghị định số 336/2025/NĐ-CP" ở đầu, giữ phần mô tả nội dung.

    Phần đầu chứa chính số ký hiệu, nên để nguyên thì câu hỏi nhóm B biến
    thành câu hỏi nhóm A và không còn đo được gì về tìm theo tiêu đề.
    """
    body = re.sub(
        r"^(nghị quyết|nghị định|thông tư|quyết định|luật|pháp lệnh|chỉ thị)"
        r"(\s+liên\s+tịch)?(\s+số)?\s+\S+\s*",
        "",
        title.strip(),
        flags=re.IGNORECASE,
    )
    return body.strip(" .")


def distinctive_phrase(body: str, lowered: list[str], width: tuple[int, int] = (6, 11)) -> str | None:
    """Cụm liền mạch ngắn nhất chỉ khớp ĐÚNG MỘT tiêu đề trong kho.

    Lấy 7 từ đầu là sai, và lần đầu tôi đã mắc: tiêu đề văn bản Việt Nam hầu
    hết mở đầu bằng "Sửa đổi, bổ sung một số điều của..." — cụm đó khớp hàng
    nghìn văn bản, nên câu hỏi sinh ra không có đáp án duy nhất và điểm số sẽ
    đo sự mơ hồ của bộ đề chứ không đo agent.

    Trượt cửa sổ và chọn cái đầu tiên đếm được đúng 1. Văn bản nào không có
    cụm nào như vậy thì bỏ, không ép.
    """
    words = body.split()
    for size in range(*width):
        for start in range(len(words) - size + 1):
            phrase = " ".join(words[start : start + size])
            # Rất nhiều tiêu đề chứa số hiệu của văn bản KHÁC ("sửa đổi Thông
            # tư số 96/2020/TT-BTC"). Cụm như vậy đương nhiên duy nhất, nhưng
            # nó biến câu hỏi nhóm B thành nhóm A — và tệ hơn, nó trỏ tới một
            # văn bản khác với đáp án. Loại thẳng.
            if CROSS_REF.search(phrase):
                continue
            needle = phrase.lower()
            if sum(1 for t in lowered if needle in t) == 1:
                return phrase
    return None


def scramble(phrase: str, rng: random.Random) -> str:
    """Bỏ bớt và xáo từ — chỉ nấc SIMILARITY mới cứu nổi."""
    parts = phrase.split()
    keep = [w.strip(",.;:") for w in parts if len(w) > 3]
    if len(keep) < 3:
        keep = [w.strip(",.;:") for w in parts]
    if len(keep) > 5:
        keep = rng.sample(keep, len(keep) - 1)
    rng.shuffle(keep)
    return " ".join(keep)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", default="data/export/metadata.json")
    parser.add_argument("--chunks", default="data/processed/document_chunks.json")
    parser.add_argument("--out", default="experiments/agent_toolchoice/eval_set.json")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--per-group", type=int, default=14)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    meta = json.load(open(args.metadata, encoding="utf-8"))
    counts = collections.Counter(r.get("so_ky_hieu") for r in meta)
    by_id = {r["id"]: r for r in meta}

    # Chỉ văn bản có số ký hiệu duy nhất VÀ tiêu đề đủ dài để cắt cụm.
    pool = [
        r for r in meta
        if counts[r.get("so_ky_hieu")] == 1
        and r.get("title")
        and len(title_body(r["title"]).split()) >= 8
    ]
    print(f"văn bản dùng được làm đáp án: {len(pool):,}")

    # Một lượt duy nhất qua 672.614 chunk, thu hai thứ cho nhóm C và D.
    want = {r["id"] for r in pool}
    dieu_of: dict[str, list[str]] = collections.defaultdict(list)
    mentions: dict[str, set[str]] = collections.defaultdict(set)
    label_re = re.compile(r'"nhãn"\s*:\s*"(Điều \d+)"')
    skh_re = re.compile(r"\b\d{1,3}/20\d{2}/[A-ZĐ][\w\-]*\b")
    n = 0
    with open(args.chunks, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip().rstrip(",")
            if not line or line in "[]":
                continue
            n += 1
            doc_id = line[line.find('"doc_id":"') + 10:]
            doc_id = doc_id[: doc_id.find('"')]
            if doc_id not in want:
                continue
            for label in label_re.findall(line[:400]):
                if label not in dieu_of[doc_id]:
                    dieu_of[doc_id].append(label)
            for skh in skh_re.findall(line):
                if counts.get(skh) == 1 and skh != by_id[doc_id].get("so_ky_hieu"):
                    mentions[doc_id].add(skh)
    print(f"quét {n:,} chunk  ->  {len(dieu_of):,} văn bản có nhãn Điều, "
          f"{len(mentions):,} văn bản nhắc số hiệu khác")

    rng.shuffle(pool)
    entries: list[dict] = []

    def add(group: str, question: str, tools: list[str], **truth) -> None:
        entries.append({
            "id": f"{group}_{len([e for e in entries if e['group'] == group]) + 1:02d}",
            "group": group,
            "question": question,
            "expected_tools": tools,
            **truth,
        })

    # --- A: số ký hiệu -------------------------------------------------
    for r in pool[: args.per_group]:
        add("A_so_ky_hieu", f"tìm {r['so_ky_hieu']}", ["find_documents"],
            expect_doc_id=r["id"], expect_so_ky_hieu=r["so_ky_hieu"])

    # --- B: tiêu đề, ba mức khó ----------------------------------------
    lowered = [(r.get("title") or "").lower() for r in meta]
    folded_titles = [fold(r.get("title") or "") for r in meta]
    chosen: list[tuple[dict, str]] = []
    for r in pool[args.per_group :]:
        if len(chosen) >= args.per_group:
            break
        phrase = distinctive_phrase(title_body(r["title"]), lowered)
        if phrase and sum(1 for t in folded_titles if fold(phrase) in t) == 1:
            chosen.append((r, phrase))
    print(f"văn bản có cụm tiêu đề duy nhất: {len(chosen)}")

    for level in ("exact", "folded", "similar"):
        for r, phrase in chosen:
            text = phrase
            if level == "folded":
                text = fold(phrase)
            elif level == "similar":
                text = scramble(phrase, rng)
            add(f"B_tieu_de_{level}", text, ["find_documents"],
                expect_doc_id=r["id"], expect_so_ky_hieu=r["so_ky_hieu"],
                expect_rung={"exact": "EXACT", "folded": "FOLDED",
                             "similar": "SIMILARITY"}[level],
                source_phrase=phrase)

    # --- C: nguyên văn một Điều ----------------------------------------
    picked = 0
    for r in pool:
        if picked >= args.per_group:
            break
        labels = dieu_of.get(r["id"]) or []
        if len(labels) < 3:
            continue
        label = labels[min(2, len(labels) - 1)]
        add("C_dieu",
            f"{label.lower()} của {r['so_ky_hieu']} quy định gì",
            ["find_documents", "get_chunks_by_document"],
            expect_doc_id=r["id"], expect_so_ky_hieu=r["so_ky_hieu"],
            expect_dieu=label)
        picked += 1

    # --- D: từ khoá trong phạm vi một văn bản --------------------------
    picked = 0
    for r in pool:
        if picked >= args.per_group:
            break
        others = sorted(mentions.get(r["id"]) or [])
        if not others:
            continue
        other = others[0]
        add("D_tu_khoa",
            f"{r['so_ky_hieu']} có nhắc tới {other} không",
            ["find_documents", "search_chunks_by_document_keyword"],
            expect_doc_id=r["id"], expect_so_ky_hieu=r["so_ky_hieu"],
            expect_keyword=other)
        picked += 1

    payload = {
        "_about": (
            "Đáp án lấy thẳng từ kho, không ai phán. Chỉ dùng văn bản có "
            "so_ky_hieu DUY NHẤT (2.678/11.337) để một kết quả 'khác' không thể "
            "vừa đúng vừa sai."
        ),
        "seed": args.seed,
        "counts": dict(collections.Counter(e["group"] for e in entries)),
        "entries": entries,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(payload, open(args.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    print(f"\n{len(entries)} câu  {payload['counts']}")
    print(f"{args.out}\n")
    for g in sorted({e["group"] for e in entries}):
        e = next(x for x in entries if x["group"] == g)
        print(f"  [{g}] {e['question'][:72]}")
        print(f"       -> {' -> '.join(e['expected_tools'])}  |  {e['expect_so_ky_hieu']}")


if __name__ == "__main__":
    main()
