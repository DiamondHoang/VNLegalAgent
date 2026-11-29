"""Citation Accuracy theo quy tắc (không gọi LLM): so các trích dẫn của hệ thống với đoạn chuẩn (`reference_contexts`).

Chạy:  .venv/Scripts/python.exe backend/scripts/experiments/citation_accuracy.py <run_dir> [<run_dir> ...]
Kết quả: results/grading/citation/<hệ thống>.jsonl (mỗi câu một dòng) + results/grading/citation/summary.md.

Mỗi câu được xếp một trong 5 mức (theo trích dẫn có `chunk_id`, bỏ trùng):
  exact     có trích dẫn và MỌI đoạn được trích đều là đoạn chuẩn
  partial   có ít nhất một đoạn chuẩn nhưng còn đoạn trích thừa/sai
  same_doc  không có đoạn chuẩn nào, nhưng có đoạn thuộc đúng văn bản chuẩn (sai Điều/khoản/điểm)
  wrong     có trích dẫn nhưng không đoạn nào thuộc văn bản chuẩn
  none      không có trích dẫn (gồm cả câu failed/error)
Citation Accuracy = số câu mức `exact` / tổng số câu (mọi câu nằm trong mẫu số).
Bản nới (chỉ để tham khảo) = (exact + partial) / tổng số câu.
Trích dẫn không có `chunk_id` không kiểm chứng được nên tính là đoạn sai.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results" / "grading" / "citation"
LEVELS = ("exact", "partial", "same_doc", "wrong", "none")


def label(run_dir: Path) -> str:
    return "__".join(run_dir.resolve().relative_to(REPO / "results").parts)


def classify(d: dict) -> tuple[str, int]:
    """(mức, số đoạn được trích sau khi bỏ trùng)."""
    cited = list(dict.fromkeys(c.get("chunk_id") or None for c in (d.get("citations") or [])))
    if not cited:
        return "none", 0
    gold_chunks = {c["chunk_id"] for c in d["reference_contexts"]}
    gold_docs = {c["doc_id"] for c in d["reference_contexts"]}
    hits = [c for c in cited if c in gold_chunks]
    if hits:
        return ("exact" if len(hits) == len(cited) else "partial"), len(cited)
    # doc_id của đoạn trích: chunk_id có dạng "<doc_id>_<số>_<hash>"
    same_doc = any(c and c.rsplit("_", 2)[0] in gold_docs for c in cited)
    return ("same_doc" if same_doc else "wrong"), len(cited)


def bootstrap_ci(xs: list[int], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(xs, k=len(xs))) / len(xs) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


def grade_run(run_dir: Path) -> dict:
    rows = []
    for f in sorted(run_dir.glob("*/final.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        level, n_cited = classify(d)
        rows.append(
            {"case_id": d["case_id"], "status": d["status"], "level": level, "n_cited": n_cited}
        )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{label(run_dir)}.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    n = len(rows)
    counts = {lv: sum(r["level"] == lv for r in rows) for lv in LEVELS}
    exact = [int(r["level"] == "exact") for r in rows]
    lo, hi = bootstrap_ci(exact)
    return {
        "label": label(run_dir),
        "n": n,
        "counts": counts,
        "accuracy": counts["exact"] / n,
        "ci": (lo, hi),
        "lenient": (counts["exact"] + counts["partial"]) / n,
        "avg_cited": sum(r["n_cited"] for r in rows) / n,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("run_dirs", nargs="+")
    a = p.parse_args()
    lines = [
        "| Hệ thống | n | Citation Accuracy (exact) | CI 95% | Bản nới (exact+partial) | exact | partial | same_doc | wrong | none | Trích TB/câu |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for rd in a.run_dirs:
        r = grade_run((REPO / rd) if not Path(rd).is_absolute() else Path(rd))
        c = r["counts"]
        lines.append(
            f"| {r['label']} | {r['n']} | {r['accuracy']:.3f} | {r['ci'][0]:.3f}–{r['ci'][1]:.3f} | {r['lenient']:.3f} "
            f"| {c['exact']} | {c['partial']} | {c['same_doc']} | {c['wrong']} | {c['none']} | {r['avg_cited']:.2f} |"
        )
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
