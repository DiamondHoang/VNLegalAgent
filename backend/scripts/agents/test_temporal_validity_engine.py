"""Test agent 6: Temporal Validity Engine Agent (không LLM, hàm thuần). Chạy cô lập trên đầu vào chuẩn.

Chạy:  cd backend && ../.venv/Scripts/python.exe scripts/agents/test_temporal_validity_engine.py
Ngày hết hiệu lực là ngày cuối còn hiệu lực.
Cấu hình từ .env: TEST_LIMIT.
Tập test: dataset/agent-tests/temporal_validity_engine.jsonl (200 ca, 4 tầng độ khó x 50: de/vua/kho/rat_kho).
Chỉ số: accuracy trạng thái theo văn bản (chính), macro-F1 theo lớp, ma trận nhầm, chia theo nhóm/mốc ngày;
mức điều khoản (khớp kết quả theo doc_id + đường dẫn điều khoản chuẩn hóa, không theo chunk): áp đúng tập chunk nguồn, đúng trạng thái
(kể cả KHONG_XAC_DINH khi xung đột), đúng effective_text (chỉ chấm khi đáp án có), đúng cờ xung đột; bất biến thứ tự đầu vào.
Kết quả: results/agent-tests/temporal_validity_engine/{trace.jsonl,result.json,report.md,run.log} (mỗi lần chạy ghi đè kết quả cũ).
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import AgentTest

from vnlegalagent.agents.temporal_validity_engine.engine import run_temporal_rule_engine
from vnlegalagent.agents.temporal_validity_engine.paths import canonical_path
from vnlegalagent.contracts.agents import TemporalValidityRequest

LABELS = [
    "CON_HIEU_LUC",
    "CHUA_CO_HIEU_LUC",
    "HET_HIEU_LUC_TOAN_BO",
    "HET_HIEU_LUC_MOT_PHAN",
    "TAM_NGUNG_HIEU_LUC",
    "KHONG_XAC_DINH",
]


def norm(t: str | None) -> str | None:
    return " ".join(t.split()) if t else t


def shuffled(req: dict, rnd: random.Random) -> dict:
    r = json.loads(json.dumps(req))
    rc = r["retrieval_context"]
    for k in ("documents", "document_chunks", "relationship_trees"):
        rnd.shuffle(rc[k])
    return r


def run(case: dict, req: dict | None = None):
    return run_temporal_rule_engine(TemporalValidityRequest.model_validate(req or case["request"]))


def _frac(vals: list[Any]) -> float | None:
    v = [x for x in vals if x is not None]
    return round(sum(v) / len(v), 4) if v else None


def main():
    t = AgentTest("temporal_validity_engine", uses_llm=False, dataset_ext="jsonl", key="case_id")
    cases = t.load_cases()
    rnd = random.Random(1)
    rows: list[dict[str, Any]] = []
    conf: Counter = Counter()
    for c in cases:
        row: dict[str, Any] = {
            "case_id": c["case_id"],
            "kind": c["kind"],
            "tags": c["tags"],
            "docs": {},
            "error": None,
        }
        try:
            out = run(c)
            got = {d.doc_id: d.status.value for d in out.document_results}
            for i, g in c["gold"]["doc_status"].items():
                row["docs"][i] = {"gold": g, "pred": got.get(i)}
                conf[(g, got.get(i))] += 1
            if c["gold"]["hierarchy"]:
                h = c["gold"]["hierarchy"][0]
                res = [x for x in out.hierarchy_results if x.doc_id == h["doc_id"]]
                applied = {c for x in res for c in x.applied_source_chunk_ids}
                gold_path = canonical_path(h["hierarchy_path"])
                hit = [x for x in res if canonical_path(x.hierarchy_path) == gold_path]
                has_conflict = any(cf.doc_id == h["doc_id"] for cf in out.conflicts)
                row["hier"] = {
                    "applied_ok": applied == set(h["applied_source_chunk_ids"]),
                    "path_found": bool(hit),
                    "status_ok": bool(hit) and hit[0].status.value == h["status"],
                    "status_ok_when_applied": (bool(hit) and hit[0].status.value == h["status"])
                    if h["applied"]
                    else None,
                    "text_ok": (norm(hit[0].effective_text) == norm(h["effective_text"]))
                    if (h["effective_text"] and hit)
                    else (None if not h["effective_text"] else False),
                    "conflict_ok": has_conflict == bool(h.get("expect_conflict", False)),
                }
            alt = run(c, shuffled(c["request"], rnd))
            row["order_invariant"] = {
                d.doc_id: d.status.value for d in alt.document_results
            } == got and [(h.doc_id, h.status.value) for h in alt.hierarchy_results] == [
                (h.doc_id, h.status.value) for h in out.hierarchy_results
            ]
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
            row["order_invariant"] = False
        t.write_case(row)
        rows.append(row)
    t.log(f"đã chạy {len(rows)} ca")

    def acc(items: list[dict[str, Any]]) -> dict[str, Any]:
        n = sum(len(r["docs"]) for r in items)
        ok = sum(v["gold"] == v["pred"] for r in items for v in r["docs"].values())
        return {"n_docs": n, "accuracy": round(ok / n, 4) if n else None}

    per_class: dict[str, Any] = {}
    for lab in LABELS:
        tp = conf[(lab, lab)]
        fp = sum(v for (g, p), v in conf.items() if p == lab and g != lab)
        fn = sum(v for (g, p), v in conf.items() if g == lab and p != lab)
        pr, rc = (tp / (tp + fp) if tp + fp else None), (tp / (tp + fn) if tp + fn else None)
        f1 = 2 * pr * rc / (pr + rc) if pr and rc else (0.0 if (tp + fn) else None)
        per_class[lab] = {
            "support": tp + fn,
            "precision": None if pr is None else round(pr, 3),
            "recall": None if rc is None else round(rc, 3),
            "f1": None if f1 is None else round(f1, 3),
        }
    f1s = [v["f1"] for v in per_class.values() if v["f1"] is not None]
    summary: dict[str, Any] = {
        "all": acc(rows),
        "macro_f1": round(sum(f1s) / len(f1s), 4) if f1s else None,
        "per_class": per_class,
        "by_kind": {
            k: acc([r for r in rows if r["kind"] == k]) for k in sorted({r["kind"] for r in rows})
        },
        "boundary_by_point": {
            p: acc([r for r in rows if r["kind"] == "date_boundary" and r["tags"][0] == p])
            for p in ("end-1", "end", "end+1", "start-1", "start", "start+1")
        },
        "confusion": {
            f"{g}->{p}": v for (g, p), v in sorted(conf.items(), key=lambda kv: -kv[1]) if g != p
        },
        "order_invariance": round(sum(r["order_invariant"] for r in rows) / len(rows), 4)
        if rows
        else None,
    }
    hr = [r["hier"] for r in rows if "hier" in r]
    summary["hierarchy"] = {
        "n": len(hr),
        "path_found": round(sum(h["path_found"] for h in hr) / len(hr), 4) if hr else None,
        "applied_set_exact": round(sum(h["applied_ok"] for h in hr) / len(hr), 4) if hr else None,
        "status_acc": round(sum(h["status_ok"] for h in hr) / len(hr), 4) if hr else None,
        "status_acc_when_applied": _frac([h["status_ok_when_applied"] for h in hr]),
        "effective_text_acc": _frac([h["text_ok"] for h in hr]),
        "conflict_flag_acc": round(sum(h["conflict_ok"] for h in hr) / len(hr), 4) if hr else None,
    }
    t.finish(summary, rows)
    return t


if __name__ == "__main__":
    main()
