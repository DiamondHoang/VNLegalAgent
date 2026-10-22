"""Chọn ~2.100 chunk làm ứng viên cho bộ 1.000 câu, và tách đôi dữ liệu.

Vòng 100 câu dùng build_gold_candidates.py với --a-count 45 --b-count 30.
Vòng này cần nhiều hơn một bậc độ lớn, nên ngưỡng được chọn từ phân bố thật
của 5.002 chunk mẫu chứ không đoán::

    chunk có vị trí phân cấp, content duy nhất sau chuẩn hoá, >= 20 ký tự: 3.818

    stratum A      overlap<=0.34   <=0.50   <=0.70
      <=120 ký tự          628      810      891
      <=200 ký tự        1.060    1.431    1.651

    stratum B      >=300 ký tự: 965

Chọn A = <=200 ký tự và heading_overlap <= 0.50. Giữ NGUYÊN ý nghĩa của
stratum A ở vòng trước ("tiêu đề mang thông tin mà content không có"), chỉ nới
giới hạn độ dài. Nới ngưỡng overlap lên 0.70 sẽ lấy thêm được 220 chunk nhưng
làm loãng chính thứ đang đo, nên không làm.

=========================================================================
VÌ SAO SCRIPT NÀY GHI RA HAI FILE
=========================================================================

``*_for_generation.json``   chỉ có chunk_id và content_text.
``*_full.json``             có đủ, gồm hierarchy_path.

Người (hoặc model) viết câu hỏi CHỈ được đọc file thứ nhất. Nếu câu hỏi được
viết khi nhìn thấy hierarchy_path, nó sẽ mang chữ trong tiêu đề — mà tiêu đề
chính là thứ V2 nhúng thêm. V2 khi đó thắng do cách dựng bộ câu hỏi chứ không
do nó tốt hơn, và không có phép kiểm định nào phát hiện ra được.

Tách thành hai file là cách duy nhất biến ràng buộc đó thành chuyện cấu trúc
thay vì một lời dặn.

=========================================================================
LỌC TRÙNG, VÀ VÌ SAO PHẢI CHUẨN HOÁ
=========================================================================

build_gold_set.py từ chối cả bộ nếu content của một đáp án không duy nhất, và
nó so khớp chính xác. Ở quy mô 2.100 ứng viên, một lần vướng là hỏng cả lượt
chạy, nên phải lọc trước — và lọc theo bản ĐÃ CHUẨN HOÁ (bỏ dấu, gộp khoảng
trắng, bỏ dấu câu), vì "Đơn vị sự nghiệp công lập;" và "Đơn vị sự nghiệp công
lập" là hai chuỗi khác nhau nhưng cùng một câu, và không bài kiểm nào chấm
được khi cả hai cùng nằm trong corpus.

Trong 5.002 chunk mẫu: 4.450 duy nhất theo khớp chính xác, chỉ 4.366 duy nhất
sau chuẩn hoá. 84 chunk là khác biệt giữa hai cách đếm.

Chạy::

    python experiments/hierarchy_prefix/build_gold_candidates_1k.py
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import sys
import unicodedata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from build_gold_candidates import heading_overlap  # noqa: E402
from variants import render, walk_levels  # noqa: E402

DEFAULT_SEED = 20261012


def fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", (text or "").lower())
    return "".join(c for c in decomposed if unicodedata.category(c) != "Mn")


def normalise(text: str) -> str:
    """Bản so trùng: bỏ dấu, bỏ dấu câu, gộp khoảng trắng."""
    return re.sub(r"\W+", " ", fold(text)).strip()


def spread(pool: list[dict], count: int, per_doc: int) -> list[dict]:
    """Chia đều theo văn bản, không để một văn bản chiếm hết.

    Vòng ngoài tăng dần hạn mức mỗi văn bản, nên tăng ``count`` luôn cho ra
    tập cha của kết quả với ``count`` nhỏ hơn — bộ câu hỏi lớn hơn bao giờ
    cũng chứa trọn bộ nhỏ hơn, không phải chọn lại từ đầu.
    """
    by_doc: dict[str, list[dict]] = collections.defaultdict(list)
    for row in pool:
        by_doc[row["doc_id"]].append(row)
    picked: list[dict] = []
    for limit in range(1, per_doc + 1):
        for doc_id in sorted(by_doc):
            rows = by_doc[doc_id]
            if len(rows) >= limit and len(picked) < count:
                picked.append(rows[limit - 1])
        if len(picked) >= count:
            break
    return picked[:count]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", default="experiments/hierarchy_prefix/out/sample_chunks.jsonl")
    parser.add_argument("--metadata", default="data/export/metadata.json")
    parser.add_argument("--out-dir", default="experiments/hierarchy_prefix/out")
    parser.add_argument("--prefix", default="gold_1k")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--a-count", type=int, default=1400)
    parser.add_argument("--b-count", type=int, default=700)
    parser.add_argument("--a-max-chars", type=int, default=200)
    parser.add_argument("--a-max-overlap", type=float, default=0.50)
    parser.add_argument("--a-per-doc", type=int, default=30)
    parser.add_argument("--b-min-chars", type=int, default=300)
    parser.add_argument("--b-max-chars", type=int, default=2500)
    parser.add_argument("--b-per-doc", type=int, default=20)
    parser.add_argument("--min-chars", type=int, default=20)
    args = parser.parse_args()

    rows = []
    with open(args.sample, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    # Tiêu đề VĂN BẢN, không phải tiêu đề phân cấp. Người viết câu hỏi được
    # thấy nó, vì một người dân thật cũng biết mình đang tra nghị định nào —
    # và vì V2 KHÔNG nhúng tiêu đề văn bản, chỉ nhúng chương/mục/điều/khoản/
    # điểm. Không có nó thì không thể viết câu hỏi cho những chunk vụn như
    # "Đơn vị sự nghiệp công lập;", mà đó lại đúng là nhóm cần đo nhất.
    titles = {d["id"]: d.get("title") or "" for d in json.load(open(args.metadata, encoding="utf-8"))}

    counts = collections.Counter(normalise(r.get("content_text") or "") for r in rows)
    usable = [
        r
        for r in rows
        if walk_levels(r.get("hierarchy_path"))
        and counts[normalise(r.get("content_text") or "")] == 1
        and len((r.get("content_text") or "").strip()) >= args.min_chars
    ]
    print(f"mẫu {len(rows):,} chunk -> dùng được {len(usable):,} "
          f"(có vị trí, content duy nhất sau chuẩn hoá, >= {args.min_chars} ký tự)")

    length = {r["chunk_id"]: len((r.get("content_text") or "").strip()) for r in usable}
    overlap = {
        r["chunk_id"]: heading_overlap(r.get("hierarchy_path"), r.get("content_text") or "")
        for r in usable
    }

    pool_a = [
        r for r in usable
        if length[r["chunk_id"]] <= args.a_max_chars
        and overlap[r["chunk_id"]] <= args.a_max_overlap
    ]
    pool_b = [
        r for r in usable
        if args.b_min_chars <= length[r["chunk_id"]] <= args.b_max_chars
    ]
    print(f"pool A {len(pool_a):,}   pool B {len(pool_b):,}")

    random.Random(args.seed).shuffle(pool_a)
    random.Random(args.seed + 1).shuffle(pool_b)
    picked_a = spread(pool_a, args.a_count, args.a_per_doc)
    picked_b = spread(pool_b, args.b_count, args.b_per_doc)
    print(f"chọn  A {len(picked_a):,}   B {len(picked_b):,}   "
          f"tổng {len(picked_a) + len(picked_b):,}")

    full = []
    for stratum, picked in (("A", picked_a), ("B", picked_b)):
        for row in picked:
            content = (row.get("content_text") or "").strip()
            full.append({
                "stratum": stratum,
                "chunk_id": row["chunk_id"],
                "doc_id": row["doc_id"],
                "chunk_type": row.get("chunk_type"),
                "content_chars": len(content),
                "heading_overlap": round(overlap[row["chunk_id"]], 3),
                "doc_title": titles.get(row["doc_id"], ""),
                "hierarchy_path": row.get("hierarchy_path"),
                "position": render("V2", row.get("hierarchy_path"), "").strip(),
                "content_text": content,
            })

    os.makedirs(args.out_dir, exist_ok=True)
    full_path = os.path.join(args.out_dir, f"{args.prefix}_candidates_full.json")
    gen_path = os.path.join(args.out_dir, f"{args.prefix}_for_generation.json")

    with open(full_path, "w", encoding="utf-8") as handle:
        json.dump({
            "_about": "Đủ dữ liệu, gồm hierarchy_path. KHÔNG đưa file này cho bên viết câu hỏi.",
            "criteria": {
                "a_max_chars": args.a_max_chars,
                "a_max_overlap": args.a_max_overlap,
                "b_min_chars": args.b_min_chars,
                "b_max_chars": args.b_max_chars,
                "min_chars": args.min_chars,
                "unique_after_normalisation": True,
            },
            "pool_sizes": {"A": len(pool_a), "B": len(pool_b)},
            "candidates": full,
        }, handle, ensure_ascii=False, indent=2)

    # File này là thứ duy nhất bên viết câu hỏi được đọc.
    with open(gen_path, "w", encoding="utf-8") as handle:
        json.dump({
            "_about": (
                "CHỈ có chunk_id, doc_title và content_text. KHÔNG có hierarchy_path, "
                "không có nhãn Điều/Chương/Khoản/Điểm, không có tiêu đề của các tầng "
                "đó. doc_title là tiêu đề VĂN BẢN — V2 không nhúng nó, nên nó an toàn, "
                "và không có nó thì không viết nổi câu hỏi cho các chunk vụn. Câu hỏi "
                "viết khi nhìn thấy tiêu đề phân cấp sẽ mang sẵn chữ mà V2 nhúng thêm, "
                "và khi đó V2 thắng do cách dựng bộ câu hỏi chứ không do nó tốt hơn."
            ),
            "items": [
                {
                    "chunk_id": c["chunk_id"],
                    "doc_title": c["doc_title"],
                    "content_text": c["content_text"],
                }
                for c in full
            ],
        }, handle, ensure_ascii=False, indent=2)

    # Kiểm tra cấu trúc: file sinh không được chứa bất kỳ dấu vết phân cấp nào.
    leaked = json.dumps(json.load(open(gen_path, encoding="utf-8")), ensure_ascii=False)
    for forbidden in ("hierarchy_path", "tiêu_đề", "nhãn", "position", "stratum"):
        assert f'"{forbidden}"' not in leaked, f"file sinh bị lộ khoá {forbidden!r}"

    print(f"\n{full_path}")
    print(f"{gen_path}   <- chỉ file này được đưa cho bên viết câu hỏi")
    by_doc = collections.Counter(c["doc_id"] for c in full)
    print(f"\n{len(by_doc)} văn bản, nhiều nhất {max(by_doc.values())} chunk/văn bản")
    chars = [c["content_chars"] for c in full]
    print(f"độ dài content: trung vị {sorted(chars)[len(chars) // 2]}, "
          f"min {min(chars)}, max {max(chars)}")


if __name__ == "__main__":
    main()
