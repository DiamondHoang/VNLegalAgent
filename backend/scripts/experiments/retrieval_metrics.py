"""Context Recall và Hit@k theo quy tắc (không gọi LLM, không cần RAGAS), từ `final.json` của từng câu.

Chạy:  .venv/Scripts/python.exe backend/scripts/experiments/retrieval_metrics.py <run_dir> [<run_dir> ...]
Kết quả: results/grading/retrieval/<hệ thống>.jsonl (mỗi câu một dòng) + results/grading/retrieval/summary.md.

Danh sách đoạn xếp hạng = `retrieved_contexts` theo thứ tự hệ thống trả về (cùng một định nghĩa cho mọi hệ thống):
  - BM25 / Naive / Hybrid RAG: thứ hạng truy xuất (top-20).
  - Agentic RAG: mọi đoạn agent đã đọc, theo thứ tự xuất hiện (không phải một bảng xếp hạng duy nhất).
  - Hệ thống chính (e2e): ngữ cảnh sau khi gộp bằng chứng (xếp theo điểm ngữ nghĩa; đoạn không qua tìm kiếm ngữ nghĩa xếp sau).
Riêng run e2e còn một dòng thứ hai "__hybrid_stage": danh sách xếp hạng lấy từ bước Hybrid Retrieval của e2e
(`03_hybrid_retrieval.json`, top-20 theo thứ hạng), cùng cách đo với Naive/Hybrid RAG nên so sánh được công bằng hơn.
Chỉ số (mọi câu nằm trong mẫu số; câu failed/error tính 0 mọi chỉ số dù đã truy xuất được đoạn nào):
  Context Recall   trung bình theo câu của tỷ lệ nhóm bằng chứng bắt buộc (`required_evidence_groups`) có ít nhất một đoạn
                   được truy xuất (cả danh sách, không cắt top-k); khoảng tin cậy 95% bootstrap theo câu
  Full coverage    tỷ lệ câu mà MỌI nhóm bằng chứng đều được phủ
  Hit@k            tỷ lệ câu có ít nhất một đoạn chuẩn (`reference_contexts`) trong k đoạn đầu; k = 1, 3, 5, 10, 20
  Hit@all          như Hit@k nhưng trên toàn bộ danh sách truy xuất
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
OUT = REPO / "results" / "grading" / "retrieval"
KS = (1, 3, 5, 10, 20)


def label(run_dir: Path) -> str:
    return "__".join(run_dir.resolve().relative_to(REPO / "results").parts)


def hybrid_stage_ranking(case_dir: Path) -> list[str] | None:
    """Thứ hạng của bước Hybrid Retrieval trong e2e; None nếu không phải run e2e."""
    f = case_dir / "03_hybrid_retrieval.json"
    if not f.exists():
        return None
    out = json.loads(f.read_text(encoding="utf-8")).get("output") or {}
    return [m["chunk_id"] for m in sorted(out.get("matches") or [], key=lambda m: m["rank"])]


def groups_or_default(d: dict, ref_ids: set[str]) -> list[list[str]]:
    return d.get("required_evidence_groups") or [[c] for c in sorted(ref_ids)]


def score_case(d: dict, ranked: list[str] | None = None) -> dict:
    if ranked is None:
        ranked = [c["chunk_id"] for c in (d.get("retrieved_contexts") or [])]
    ref_ids = {c["chunk_id"] for c in d["reference_contexts"]}
    groups = groups_or_default(d, ref_ids)
    if d["status"] != "succeeded":  # câu failed/error: tính 0 mọi chỉ số, vẫn nằm trong mẫu số
        n_retrieved, ranked = len(ranked), []
    else:
        n_retrieved = len(ranked)
    seen = set(ranked)
    covered = [any(c in seen for c in g) for g in groups]
    row = {
        "case_id": d["case_id"],
        "status": d["status"],
        "n_retrieved": n_retrieved,
        "context_recall": sum(covered) / len(covered) if covered else None,
        "full_coverage": all(covered) if covered else None,
    }
    first = next((i for i, cid in enumerate(ranked, 1) if cid in ref_ids), None)
    for k in KS:
        row[f"hit@{k}"] = first is not None and first <= k
    row["hit@all"] = first is not None
    return row


def bootstrap_ci(xs: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(xs, k=len(xs))) / len(xs) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def grade_run(run_dir: Path, hybrid_stage: bool = False) -> dict:
    rows = []
    for f in sorted(run_dir.glob("*/final.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        ranked = hybrid_stage_ranking(f.parent) if hybrid_stage else None
        rows.append(score_case(d, ranked))
    name = label(run_dir) + ("__hybrid_stage" if hybrid_stage else "")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    rec = [r["context_recall"] for r in rows if r["context_recall"] is not None]
    lo, hi = bootstrap_ci(rec)
    return {
        "label": name,
        "n": len(rows),
        "recall": mean(rec),
        "ci": (lo, hi),
        "full": mean([float(r["full_coverage"]) for r in rows if r["full_coverage"] is not None]),
        "hits": {k: mean([float(r[f"hit@{k}"]) for r in rows]) for k in (*KS, "all")},
        "avg_retrieved": mean([r["n_retrieved"] for r in rows]),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("run_dirs", nargs="+")
    a = p.parse_args()
    head = [
        "Hệ thống",
        "n",
        "Context Recall",
        "CI 95%",
        "Full coverage",
        *[f"Hit@{k}" for k in KS],
        "Hit@all",
        "Đoạn TB/câu",
    ]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for rd in a.run_dirs:
        run = (REPO / rd) if not Path(rd).is_absolute() else Path(rd)
        variants = [False] + ([True] if next(run.glob("*/03_hybrid_retrieval.json"), None) else [])
        for stage in variants:
            r = grade_run(run, hybrid_stage=stage)
            h = r["hits"]
            lines.append(
                f"| {r['label']} | {r['n']} | {r['recall']:.3f} | {r['ci'][0]:.3f}–{r['ci'][1]:.3f} | {r['full']:.3f} | "
                + " | ".join(f"{h[k]:.3f}" for k in (*KS, "all"))
                + f" | {r['avg_retrieved']:.1f} |"
            )
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
