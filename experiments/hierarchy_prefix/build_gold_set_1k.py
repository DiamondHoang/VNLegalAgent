"""Ghép câu hỏi với chunk và LOẠI THẲNG những câu không đo được gì.

Khác build_gold_set.py ở ba chỗ, cả ba đều do quy mô 1.000 câu ép ra:

(1) Hai ngưỡng từ CẢNH BÁO thành LOẠI THẲNG.

    Ở 100 câu, một câu kém chỉ làm nhiễu một chút và còn soi tay được. Ở
    1.000 câu không ai soi tay, nên ngưỡng phải tự quyết. Hai ngưỡng:

    --overlap-percentile (80)  Tỷ lệ từ trong câu hỏi đã có sẵn trong chính
        điều khoản. Đo trên vòng 1+2: nhóm trên 0,70 thì V0 đã xếp hạng 1 sẵn
        93% số câu — chúng rơi vào ô "không đổi" của phép kiểm định cặp và
        không đóng góp thông tin nào, nhưng vẫn ngốn đủ GPU.

        Ngưỡng này là PHÂN VỊ TRONG TỪNG STRATUM, không phải hằng số. Lần đầu
        tôi đặt hằng số 0,45 và nó loại 645/587 câu stratum B — gần như sạch
        cả nhóm. Đo lại mới thấy ngưỡng cố định đang đo ĐỘ DÀI ĐIỀU KHOẢN chứ
        không đo chất lượng câu hỏi: điều khoản 2.000 ký tự thì từ nào trong
        câu hỏi cũng xuất hiện đâu đó trong đó.

        Số đo trên 1.337 câu, so với mức trùng của chính câu hỏi đó với 15
        chunk NGẪU NHIÊN cùng cỡ dài::

            stratum   ký tự TV   trùng gold   trùng ngẫu nhiên   chênh lệch
            A              108        29,6%               8,2%       21,4%
            B              421        67,1%              23,7%       43,4%

        Stratum B trùng gold cao gấp đôi, nhưng chênh lệch so với ngẫu nhiên
        lại CAO HƠN — tức là câu hỏi nhóm B phân biệt được chunk của nó tốt
        hơn, không phải tệ hơn. Cắt theo phân vị trong từng nhóm loại đúng
        phần đuôi "chép lại điều khoản" của mỗi nhóm, mà không phạt một nhóm
        chỉ vì điều khoản của nó dài.

    --max-heading-overlap (0.10)  ĐÂY LÀ NGƯỠNG QUAN TRỌNG NHẤT. Tỷ lệ từ
        trong câu hỏi CHỈ xuất hiện ở tiêu đề phân cấp — không có trong tiêu
        đề văn bản, không có trong content. Đó đúng là phần V2 nhúng thêm mà
        V0 không có. Câu hỏi mang chữ đó thì V2 thắng vì bộ câu hỏi được dựng
        như vậy, chứ không vì V2 tốt hơn, và không phép kiểm định nào phát
        hiện ra.

        Kiểm lại bộ 100 câu cũ bằng chính thước đo này: stratum A có 20/73
        câu vượt 0,15 (trung bình 8,6%), trong khi stratum B chỉ 0/27 (trung
        bình 0,4%). Đúng chiều và đúng nhóm sẽ thổi phồng V2. Kết luận V2 >
        V0 ở vòng 100 câu vì vậy không còn sạch.

(2) Lọc câu hỏi trùng nhau. 10 bên viết độc lập thì va nhau là chuyện tất
    yếu, và hai câu giống hệt trỏ vào hai chunk khác nhau làm hỏng cả hai.

(3) Cân theo stratum ở cuối: giữ các câu có content-overlap THẤP NHẤT cho tới
    đủ hạn mức. Thấp hơn nghĩa là diễn đạt lại nhiều hơn, tức là bài test khó
    hơn và phân biệt được nhiều hơn.

Chạy::

    python experiments/hierarchy_prefix/build_gold_set_1k.py --target-a 650 --target-b 350
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import sys
import unicodedata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from build_gold_set import LABEL_LEAK, find_leaks  # noqa: E402
from variants import walk_levels  # noqa: E402

WORD = re.compile(r"\w+", re.UNICODE)


def fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", (text or "").lower())
    return "".join(c for c in decomposed if unicodedata.category(c) != "Mn")


def words(text: str) -> set[str]:
    return set(WORD.findall(fold(text)))


def normalise(text: str) -> str:
    return re.sub(r"\W+", " ", fold(text)).strip()


def share(question: str, target: str) -> float:
    qw = words(question)
    return len(qw & words(target)) / len(qw) if qw else 1.0


def heading_only_share(question: str, headings: str, doc_title: str, content: str) -> float:
    """Tỷ lệ từ của câu hỏi chỉ có ở tiêu đề phân cấp.

    Trừ đi tiêu đề văn bản vì người hỏi thật cũng biết mình đang tra nghị
    định nào — chữ chung với tiêu đề văn bản là hợp lệ. Trừ đi content vì
    V0 đã có sẵn những chữ đó. Phần còn lại chính là thứ V2 cho không.
    """
    qw = words(question)
    if not qw:
        return 1.0
    exclusive = words(headings) - words(doc_title) - words(content)
    return len(qw & exclusive) / len(qw)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answers", default="experiments/hierarchy_prefix/questions_1k/out_*.json")
    parser.add_argument("--candidates", default="experiments/hierarchy_prefix/out/gold_1k_candidates_full.json")
    parser.add_argument("--out", default="experiments/hierarchy_prefix/out/gold_set_1k.json")
    parser.add_argument("--report", default="experiments/hierarchy_prefix/out/gold_set_1k_rejects.json")
    parser.add_argument("--overlap-percentile", type=float, default=80.0,
                        help="cắt phần đuôi trùng-content cao nhất của TỪNG stratum")
    parser.add_argument("--max-heading-overlap", type=float, default=0.10)
    parser.add_argument("--target-a", type=int, default=650)
    parser.add_argument("--target-b", type=int, default=350)
    args = parser.parse_args()

    cand = {c["chunk_id"]: c for c in json.load(open(args.candidates, encoding="utf-8"))["candidates"]}

    answers: dict[str, str] = {}
    skipped_by_author = 0
    files = sorted(glob.glob(args.answers))
    for path in files:
        payload = json.load(open(path, encoding="utf-8"))
        skipped_by_author += len(payload.get("skipped", {}))
        for chunk_id, question in payload.get("questions", {}).items():
            answers[chunk_id] = question.strip()
    print(f"{len(files)} file trả lời  ->  {len(answers):,} câu, bên viết tự bỏ {skipped_by_author:,}")

    rejects: dict[str, list] = collections.defaultdict(list)
    rows = []
    seen_question: dict[str, str] = {}

    for chunk_id, question in sorted(answers.items()):
        c = cand.get(chunk_id)
        if c is None:
            rejects["chunk_id không có trong danh sách ứng viên"].append(chunk_id)
            continue
        leaks = find_leaks(question)
        if leaks:
            rejects["nhắc vị trí phân cấp"].append({"q": question, "leaks": leaks})
            continue
        key = normalise(question)
        if key in seen_question:
            rejects["câu hỏi trùng câu khác"].append({"q": question, "đụng": seen_question[key]})
            continue

        headings = " ".join(t for _, t in walk_levels(c.get("hierarchy_path")) if t)
        content = c["content_text"]
        co = share(question, content)
        ho = heading_only_share(question, headings, c.get("doc_title", ""), content)

        if ho > args.max_heading_overlap:
            rejects[f"mang chữ riêng của tiêu đề > {args.max_heading_overlap:.0%}"].append(
                {"q": question, "overlap": round(ho, 3)})
            continue

        seen_question[key] = question
        rows.append({
            "_co": co,
            "question": question,
            "question_content_overlap": round(co, 3),
            "question_heading_only_overlap": round(ho, 3),
            "gold_chunk_id": chunk_id,
            "gold_doc_id": c["doc_id"],
            "stratum": c["stratum"],
            "content_chars": c["content_chars"],
            "heading_overlap": c["heading_overlap"],
            "position": c["position"],
            "gold_content_text": content,
        })

    # Ngưỡng trùng-content tính SAU, vì nó là phân vị của chính phân bố này.
    cuts = {}
    for stratum in ("A", "B"):
        vals = sorted(r["_co"] for r in rows if r["stratum"] == stratum)
        if vals:
            cuts[stratum] = vals[min(len(vals) - 1, int(len(vals) * args.overlap_percentile / 100))]
    before = len(rows)
    dropped = [r for r in rows if r["_co"] > cuts.get(r["stratum"], 1.0)]
    rows = [r for r in rows if r["_co"] <= cuts.get(r["stratum"], 1.0)]
    for r in dropped:
        rejects[f"trùng content trên phân vị {args.overlap_percentile:.0f} của stratum"].append(
            {"q": r["question"], "stratum": r["stratum"], "overlap": round(r["_co"], 3)})
    for stratum, cut in sorted(cuts.items()):
        print(f"  ngưỡng trùng-content stratum {stratum}: {cut:.0%} "
              f"(phân vị {args.overlap_percentile:.0f} của chính nhóm đó)")
    for r in rows:
        r.pop("_co", None)

    print(f"\nqua được mọi cổng: {len(rows):,}  (trước cắt phân vị: {before:,})")
    for reason, items in sorted(rejects.items(), key=lambda kv: -len(kv[1])):
        print(f"  loại {len(items):>4}  {reason}")

    # Cân theo stratum, ưu tiên câu diễn đạt lại nhiều nhất.
    kept = []
    for stratum, target in (("A", args.target_a), ("B", args.target_b)):
        pool = sorted((r for r in rows if r["stratum"] == stratum),
                      key=lambda r: r["question_content_overlap"])
        kept.extend(pool[:target])
        print(f"  stratum {stratum}: có {len(pool):,}, lấy {min(target, len(pool)):,}")
    kept.sort(key=lambda r: r["gold_chunk_id"])

    payload = {
        "_about": (
            "Câu hỏi do Claude viết khi CHỈ nhìn thấy content_text và tiêu đề văn bản — "
            "không nhìn hierarchy_path. Mọi câu đều qua bốn cổng máy: không nhắc vị trí "
            "phân cấp, không trùng câu khác, trùng từ với content <= "
            f"trùng từ với content dưới phân vị {args.overlap_percentile:.0f} CỦA TỪNG "
            "stratum (ngưỡng cố định sẽ xoá sạch nhóm điều khoản dài), và mang chữ "
            "riêng của tiêu đề phân cấp <= "
            f"{args.max_heading_overlap:.0%}. Cổng cuối là cổng chống thiên vị cho V2."
        ),
        "gates": {
            "content_overlap_percentile": args.overlap_percentile,
            "content_overlap_cuts": {k: round(v, 3) for k, v in cuts.items()},
            "max_heading_only_overlap": args.max_heading_overlap,
        },
        "counts": dict(collections.Counter(r["stratum"] for r in kept)),
        "entries": kept,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(payload, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump({k: v for k, v in rejects.items()}, open(args.report, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    print(f"\nBỘ CUỐI: {len(kept):,} câu  {payload['counts']}")
    bands = collections.Counter()
    for r in kept:
        v = r["question_content_overlap"]
        bands["0-20%" if v < .2 else "20-40%" if v < .4 else "40-60%" if v < .6 else "60%+"] += 1
    print("trùng từ với content (thấp = bài test khó hơn, phân biệt tốt hơn):")
    for b in ("0-20%", "20-40%", "40-60%", "60%+"):
        print(f"  {b:>7}: {bands[b]:>4}")
    for s in ("A", "B"):
        v = [r["question_heading_only_overlap"] for r in kept if r["stratum"] == s]
        if v:
            print(f"stratum {s}: chữ riêng của tiêu đề trung bình {sum(v)/len(v):.1%} "
                  f"(bộ 100 câu cũ: A 8,6% / B 0,4%)")
    print(f"\n{args.out}\n{args.report}")


if __name__ == "__main__":
    main()
