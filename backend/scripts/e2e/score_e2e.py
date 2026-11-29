"""Chấm các chỉ số TÍNH BẰNG QUY TẮC cho kết quả e2e (không gọi LLM). Đọc `final.json` của mỗi câu.

Chạy:  cd backend && .venv/Scripts/python.exe scripts/e2e/score_e2e.py [thư_mục_run ...]
Không có tham số: chấm run mới nhất của MỌI model dưới results/e2e/e2e_240/. Ghi `scores_rules.json` vào từng run và in bảng.

Chỉ số (mỗi câu một giá trị, rồi lấy trung bình + khoảng tin cậy 95% bootstrap theo câu):
  answered           câu có câu trả lời (status không phải error/failed)
  citation_valid     trích dẫn trỏ tới chunk có trong ngữ cảnh truy xuất VÀ phần trích nằm trong chunk đó (câu có trích dẫn)
  context_recall     tỷ lệ nhóm bằng chứng bắt buộc (required_evidence_groups) có ít nhất một chunk được truy xuất
  mrr                1/hạng của chunk chuẩn đầu tiên trong danh sách truy xuất (theo thứ tự trả về); 0 nếu không có chunk chuẩn nào
  validity_correct   trạng thái hiệu lực của văn bản gốc khớp expected_validity (chỉ câu có nhãn)
  latency_ms, tokens tổng token (vào + ra + suy luận, cả agent truy xuất nếu có)
Chia theo độ khó và theo loại câu. Câu lỗi vẫn nằm trong mẫu số: tính là chưa trả lời, và là sai ở validity_correct (không có trạng thái);
citation_valid chỉ tính câu có trả lời và có trích dẫn.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from statistics import mean

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

BACKEND = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND / "scripts" / "agents"))
from _common import COMPLETE_MARK, REPO_ROOT  # noqa: E402

ROOT = REPO_ROOT / "results" / "e2e" / "e2e_240"


def norm(s: str) -> str:
    return " ".join((s or "").split()).casefold()


def tokens(rec: dict) -> int | None:
    parts = []
    u = rec.get("llm_usage") or {}
    parts += [u.get("input_tokens"), u.get("output_tokens"), u.get("thinking_tokens")]
    a = rec.get("agent_usage") or {}
    if isinstance(a, dict):
        parts += [a.get("input_tokens"), a.get("output_tokens")]
    vals = [p for p in parts if isinstance(p, (int, float))]
    return int(sum(vals)) if vals else None


def score_case(rec: dict) -> dict:
    ok = rec["status"] not in ("error", "failed") and rec.get("answer") is not None
    out: dict = {"answered": float(ok), "latency_ms": rec.get("duration_ms"), "tokens": tokens(rec)}
    retrieved = {c["chunk_id"]: c["text"] for c in rec.get("retrieved_contexts", [])}
    ref_ids = {c["chunk_id"] for c in rec.get("reference_contexts", [])}
    groups = rec.get("required_evidence_groups") or [[c] for c in sorted(ref_ids)]
    if groups:
        out["context_recall"] = mean(float(any(c in retrieved for c in g)) for g in groups)
    if ref_ids:
        rank = next((i for i, cid in enumerate(retrieved, 1) if cid in ref_ids), None)
        out["mrr"] = 1 / rank if rank else 0.0
    cites = rec.get("citations") or []
    if ok and cites:
        good = [
            c["chunk_id"] in retrieved
            and norm(c.get("quote", "")) in norm(retrieved[c["chunk_id"]])
            for c in cites
        ]
        out["citation_valid"] = mean(map(float, good))
    exp = rec.get("expected_validity")
    if exp:
        got = rec.get("validity_result") or {}
        root = (rec.get("root_doc_ids") or [None])[0]
        if root in exp:
            out["validity_correct"] = float(got.get(root) == exp[root])
    return out


def ci(vals: list[float], n: int = 1000) -> tuple[float, float, float]:
    rnd = random.Random(0)
    m = mean(vals)
    boots = sorted(mean(rnd.choices(vals, k=len(vals))) for _ in range(n))
    return m, boots[int(0.025 * n)], boots[int(0.975 * n)]


def summarize(rows: list[dict]) -> dict:
    res: dict = {"n": len(rows)}
    for k in ("answered", "citation_valid", "context_recall", "mrr", "validity_correct"):
        v = [r[k] for r in rows if r.get(k) is not None]
        if v:
            m, lo, hi = ci(v)
            res[k] = {"mean": round(m, 4), "ci95": [round(lo, 4), round(hi, 4)], "n": len(v)}
    lat = sorted(r["latency_ms"] for r in rows if r.get("latency_ms") is not None)
    if lat:
        res["latency_ms"] = {
            "mean": round(mean(lat)),
            "p95": lat[min(len(lat) - 1, int(0.95 * len(lat)))],
        }
    tok = [r["tokens"] for r in rows if r.get("tokens") is not None]
    if tok:
        res["tokens_per_case"] = round(mean(tok))
    return res


def score_run(run: Path) -> dict:
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(run.glob("*/final.json"))]
    rows = [(r, score_case(r)) for r in recs]
    run = run.resolve()
    shown = run.relative_to(REPO_ROOT) if run.is_relative_to(REPO_ROOT) else run
    result = {
        "run": str(shown),
        "complete": (run / COMPLETE_MARK).exists(),
        "overall": summarize([s for _, s in rows]),
    }
    for key in ("difficulty", "category"):
        groups: dict[str, list[dict]] = {}
        for r, s in rows:
            groups.setdefault(r.get(key) or "?", []).append(s)
        result[f"by_{key}"] = {g: summarize(v) for g, v in sorted(groups.items())}
    (run / "scores_rules.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return result


def latest_runs() -> list[Path]:
    runs = []
    for model in sorted(p for p in ROOT.iterdir() if p.is_dir()):
        nums = sorted(int(p.name[4:]) for p in model.glob("run_*") if p.name[4:].isdigit())
        if nums:
            runs.append(model / f"run_{nums[-1]}")
    return runs


def fmt(d: dict | None) -> str:
    return "-" if not d else f"{d['mean']:.3f} [{d['ci95'][0]:.3f}-{d['ci95'][1]:.3f}]"


def main() -> None:
    runs = [Path(a) for a in sys.argv[1:]] or latest_runs()
    for run in runs:
        r = score_run(run)
        o = r["overall"]
        print(f"\n== {r['run']} (đủ: {r['complete']}, {o['n']} câu)")
        print(
            "nhóm            n  answered           citation_valid     recall             mrr                validity           p95_ms tokens"
        )
        rows = (
            [("TỔNG", o)]
            + [(f"khó:{k}", v) for k, v in r["by_difficulty"].items()]
            + [(f"loại:{k}", v) for k, v in r["by_category"].items()]
        )
        for name, s in rows:
            lat = (s.get("latency_ms") or {}).get("p95", "-")
            print(
                f"{name:14} {s['n']:3} {fmt(s.get('answered')):18} {fmt(s.get('citation_valid')):18} {fmt(s.get('context_recall')):18} "
                f"{fmt(s.get('mrr')):18} {fmt(s.get('validity_correct')):18} {lat!s:6} {s.get('tokens_per_case', '-')}"
            )


if __name__ == "__main__":
    main()
