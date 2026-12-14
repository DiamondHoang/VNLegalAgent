"""Validity Accuracy: trạng thái hiệu lực hệ thống nêu cho văn bản gốc có khớp nhãn `expected_validity` không (quy tắc, không gọi LLM).

Chạy:  .venv/Scripts/python.exe backend/scripts/experiments/validity_accuracy.py <run_dir> [<run_dir> ...]
Nhãn: trường `expected_validity` của E2E_DATASET (mặc định dataset/e2e/e2e_240.jsonl) (gán bằng label_validity.py).
Kết quả: results/grading/validity/rule/<hệ thống>.jsonl + results/grading/validity/rule/summary.md.

Nguồn trạng thái của từng hệ thống (cho văn bản gốc `root_doc_id` của câu):
  validity_result (Temporal Validity Engine)
Chỉ số:
  Accuracy (toàn bộ)  câu không nêu trạng thái, failed hoặc error tính là SAI (mẫu số = số câu)
  Accuracy (câu có nêu)  chỉ tính các câu hệ thống có nêu trạng thái cho văn bản gốc
  Nhóm "thay đổi"        các câu thuộc nhóm *_changed* (văn bản gốc có sửa đổi); nhóm còn lại là "không thay đổi"
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

REPO = Path(__file__).resolve().parents[3]
DATASET = Path(os.environ.get("E2E_DATASET") or REPO / "dataset" / "e2e" / "e2e_240.jsonl")
OUT = REPO / "results" / "grading" / "validity"


def label(run_dir: Path) -> str:
    return "__".join(run_dir.resolve().relative_to(REPO / "results").parts)


def claimed_status(d: dict, root: str) -> str | None:
    return (d.get("validity_result") or {}).get(root)


def grade_run(run_dir: Path, labels: dict[str, dict]) -> dict:
    finals = [
        json.loads(f.read_text(encoding="utf-8")) for f in sorted(run_dir.glob("*/final.json"))
    ]
    field = "validity_result"
    if not finals or any(field not in d for d in finals):
        raise SystemExit(f"{run_dir}: missing {field}. Please rerun the baseline.")
    output = OUT / "rule"
    rows = []
    for d in finals:
        if d["case_id"] not in labels:
            raise SystemExit(f"{d['case_id']} missing from {DATASET}. Check E2E_DATASET.")
        root, gold = next(iter(labels[d["case_id"]].items()))
        got = claimed_status(d, root) if d["status"] == "succeeded" else None
        rows.append(
            {
                "case_id": d["case_id"],
                "category": d["category"],
                "gold": gold,
                "claimed": got,
                "correct": got == gold,
            }
        )
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{label(run_dir)}.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )

    def acc(sub: list[dict]) -> str:
        return (
            f"{sum(r['correct'] for r in sub) / len(sub):.3f} ({sum(r['correct'] for r in sub)}/{len(sub)})"
            if sub
            else "–"
        )

    claimed = [r for r in rows if r["claimed"] is not None]
    changed = [r for r in rows if "changed" in r["category"]]
    unchanged = [r for r in rows if "changed" not in r["category"]]
    wrong = Counter((r["gold"], r["claimed"]) for r in rows if not r["correct"])
    return {
        "label": label(run_dir),
        "all": acc(rows),
        "claimed": acc(claimed),
        "n_claimed": len(claimed),
        "changed": acc(changed),
        "unchanged": acc(unchanged),
        "wrong": wrong,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("run_dirs", nargs="+")
    a = p.parse_args()
    output = OUT / "rule"
    labels = {}
    for line in DATASET.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            if not rec.get("expected_validity"):
                raise SystemExit(
                    f"{rec['sample_id']} chưa có expected_validity: chạy label_validity.py trước"
                )
            labels[rec["sample_id"]] = rec["expected_validity"]
    lines = [
        "| Hệ thống | Accuracy (toàn bộ) | Accuracy (câu có nêu) | Số câu có nêu | Nhóm thay đổi | Nhóm không thay đổi |",
        "|---|---|---|---|---|---|",
    ]
    details = []
    for rd in a.run_dirs:
        run = (REPO / rd) if not Path(rd).is_absolute() else Path(rd)
        r = grade_run(run, labels)
        lines.append(
            f"| {r['label']} | {r['all']} | {r['claimed']} | {r['n_claimed']} | {r['changed']} | {r['unchanged']} |"
        )
        details.append(
            f"- {r['label']}: sai theo (nhãn -> hệ thống nêu): "
            + "; ".join(f"{g}->{c}: {n}" for (g, c), n in r["wrong"].most_common(6))
        )
    output.mkdir(parents=True, exist_ok=True)
    text = "# Validity Accuracy (rule)\n\n" + "\n".join(lines) + "\n\n" + "\n".join(details) + "\n"
    (output / "summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
