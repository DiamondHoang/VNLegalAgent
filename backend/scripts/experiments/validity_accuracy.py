"""Validity Accuracy: trạng thái hiệu lực hệ thống nêu cho văn bản gốc có khớp nhãn `expected_validity` không (quy tắc, không gọi LLM).

Chạy:  .venv/Scripts/python.exe backend/scripts/experiments/validity_accuracy.py <run_dir> [<run_dir> ...]
Nhãn: trường `expected_validity` của dataset/e2e/e2e_240.jsonl (gán bằng label_validity.py).
Kết quả: results/grading/validity/<hệ thống>.jsonl + results/grading/validity/summary.md.

Nguồn trạng thái của từng hệ thống (cho văn bản gốc `root_doc_id` của câu):
  e2e (hệ thống chính)      `validity_result` do Temporal Validity Engine tính
  Agentic RAG (±đồ thị)     `validity_claimed` (doc_id, status) do agent nêu ở bước final
  BM25/Naive/Hybrid RAG     `validity_claimed` (từ run_2 trở đi; run_1 cũ không có trường này nên bị bỏ qua, n/a)
Chỉ số:
  Accuracy (cả 240 câu)  câu không nêu trạng thái, failed hoặc error tính là SAI (mẫu số = số câu)
  Accuracy (câu có nêu)  chỉ tính các câu hệ thống có nêu trạng thái cho văn bản gốc
  Nhóm "thay đổi"        các câu thuộc nhóm *_changed* (văn bản gốc có sửa đổi); nhóm còn lại là "không thay đổi"
"""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

REPO = Path(__file__).resolve().parents[3]
DATASET = REPO / "dataset" / "e2e" / "e2e_240.jsonl"
OUT = REPO / "results" / "grading" / "validity"


def label(run_dir: Path) -> str:
    return "__".join(run_dir.resolve().relative_to(REPO / "results").parts)


#: Model nhỏ đôi khi viết trạng thái bằng tiếng Việt thay vì mã; quy về mã trước khi so (cùng một nghĩa thì không tính sai).
_VI_TO_CODE = {
    "còn hiệu lực": "CON_HIEU_LUC",
    "hết hiệu lực một phần": "HET_HIEU_LUC_MOT_PHAN",
    "hết hiệu lực toàn bộ": "HET_HIEU_LUC_TOAN_BO",
    "hết hiệu lực": "HET_HIEU_LUC_TOAN_BO",
    "chưa có hiệu lực": "CHUA_CO_HIEU_LUC",
    "tạm ngưng hiệu lực": "TAM_NGUNG_HIEU_LUC",
    "tạm ngừng hiệu lực": "TAM_NGUNG_HIEU_LUC",
    "không xác định": "KHONG_XAC_DINH",
}


def normalize_status(value: object) -> str | None:
    if value is None:
        return None
    text = " ".join(unicodedata.normalize("NFC", str(value)).strip().split())
    return _VI_TO_CODE.get(text.lower(), text.upper())


def claimed_status(d: dict, root: str) -> str | None:
    """Trạng thái hệ thống nêu cho văn bản gốc (đã quy về mã); None nếu không nêu."""
    got = d.get("validity_result")
    if isinstance(got, dict) and root in got:
        return normalize_status(got[root])
    for v in d.get("validity_claimed") or []:
        if str(v.get("doc_id", "")).strip() == root:
            return normalize_status(v.get("status"))
    return None


def supports_validity(rows: list[dict]) -> bool:
    return any(("validity_result" in r) or ("validity_claimed" in r) for r in rows)


def grade_run(run_dir: Path, labels: dict[str, dict]) -> dict | None:
    finals = [
        json.loads(f.read_text(encoding="utf-8")) for f in sorted(run_dir.glob("*/final.json"))
    ]
    if not supports_validity(finals):
        return None
    rows = []
    for d in finals:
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
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{label(run_dir)}.jsonl").write_text(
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
        "| Hệ thống | Accuracy (cả 240 câu) | Accuracy (câu có nêu) | Số câu có nêu | Nhóm thay đổi (42 câu) | Nhóm không thay đổi |",
        "|---|---|---|---|---|---|",
    ]
    details = []
    for rd in a.run_dirs:
        run = (REPO / rd) if not Path(rd).is_absolute() else Path(rd)
        r = grade_run(run, labels)
        if r is None:
            lines.append(
                f"| {label(run)} | n/a (hệ thống không xuất trạng thái hiệu lực) | | | | |"
            )
            continue
        lines.append(
            f"| {r['label']} | {r['all']} | {r['claimed']} | {r['n_claimed']} | {r['changed']} | {r['unchanged']} |"
        )
        details.append(
            f"- {r['label']}: sai theo (nhãn -> hệ thống nêu): "
            + "; ".join(f"{g}->{c}: {n}" for (g, c), n in r["wrong"].most_common(6))
        )
    OUT.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + "\n\n" + "\n".join(details) + "\n"
    (OUT / "summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
