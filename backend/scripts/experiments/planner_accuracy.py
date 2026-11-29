"""Đo độ chính xác định tuyến của Query Planning (3 biến thể prompt) trên dataset e2e, so với `expected_route`.

Chạy:  cd backend && .venv/Scripts/python.exe -X utf8 scripts/experiments/planner_accuracy.py
Cấu hình từ `.env` (LLM, E2E_DATASET, E2E_CONCURRENCY, TEST_LIMIT). Chỉ gọi bước Query Planning, không chạy pipeline.
Tùy chọn: PLANNER_REPEATS (mặc định 1; >1 để đo độ dao động giữa các lần gọi).

Kết quả: results/planner_accuracy/<model>/run_N/  (result.json, report.md, records.jsonl, run.log, .complete)
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import Any

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

BACKEND = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND / "scripts" / "agents"))
sys.path.insert(0, str(BACKEND / "scripts" / "experiments"))

from _baseline_common import log_factory, write  # noqa: E402
from _common import COMPLETE_MARK, model_root, pick_run_dir  # noqa: E402

from vnlegalagent.agents.query_planning.planner import PLANNER_PROMPTS, SystemClock, plan_query  # noqa: E402
from vnlegalagent.config import REPO_ROOT, Settings  # noqa: E402
from vnlegalagent.infrastructure.llm import build_llm_client, build_rate_limiter  # noqa: E402

DATASET = Path(os.environ.get("E2E_DATASET") or REPO_ROOT / "dataset" / "e2e" / "e2e_240.jsonl")
BASE = REPO_ROOT / "results" / "planner_accuracy"
REPEATS = int(os.environ.get("PLANNER_REPEATS", "1"))
ROUTES = ("LEGAL_DOCUMENT_RETRIEVAL", "HYBRID_RETRIEVAL")


async def main() -> None:
    s = Settings()
    out_root, resumed = pick_run_dir(model_root(BASE, s))  # run dở -> chạy tiếp; đủ -> run_{N+1}
    out_root.mkdir(parents=True, exist_ok=True)
    log_path = out_root / "run.log"
    if not resumed:
        log_path.write_text("", encoding="utf-8")
    log = log_factory(log_path)
    rec_path = out_root / "records.jsonl"  # ghi nối tiếp ngay khi mỗi lượt gọi xong
    done: dict[tuple[str, str, int], dict[str, Any]] = {}
    if resumed and rec_path.exists():
        for line in rec_path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except ValueError:  # dòng cuối bị cắt khi tiến trình chết giữa chừng
                continue
            if not r.get("error"):
                done[(r["variant"], r["sample_id"], r["rep"])] = r
    rec_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in done.values()), encoding="utf-8"
    )
    lock, counter = asyncio.Lock(), {"n": len(done)}
    rows = [
        json.loads(line)
        for line in DATASET.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if s.test_limit:
        rows = rows[: s.test_limit]
    limiter = build_rate_limiter(s.limits, s)
    sem = asyncio.Semaphore(s.e2e_concurrency)
    total = len(rows) * len(PLANNER_PROMPTS) * REPEATS
    log(f"{'CHẠY TIẾP' if resumed else 'CHẠY MỚI'}: {len(rows)} câu x {len(PLANNER_PROMPTS)} biến thể x {REPEATS} lần = {total}; "
        f"đã có {len(done)}; model {s.llm_model}; song song {s.e2e_concurrency}")  # fmt: skip

    async def one(variant: str, row: dict[str, Any], rep: int) -> dict[str, Any]:
        if (variant, row["sample_id"], rep) in done:
            return done[(variant, row["sample_id"], rep)]
        async with sem:
            try:
                r = await plan_query(row["question"], llm=build_llm_client(s, limiter), clock=SystemClock(),
                                     as_of_date=date.fromisoformat(row["as_of_date"]), prompt_variant=variant)  # fmt: skip
                got, err = str(r.plan.selected_agent), None
            except Exception as exc:
                got, err = None, f"{type(exc).__name__}: {exc}"
            rec = {"variant": variant, "rep": rep, "sample_id": row["sample_id"], "category": row["category"],
                   "expected": row["expected_route"], "got": got, "error": err}  # fmt: skip
            async with lock:  # ghi ngay để theo dõi tiến độ và không mất kết quả nếu đứt giữa chừng
                with rec_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                counter["n"] += 1
                if counter["n"] % 20 == 0 or counter["n"] == total:
                    log(f"tiến độ {counter['n']}/{total}")
            return rec

    tasks = [one(v, r, k) for v in PLANNER_PROMPTS for r in rows for k in range(REPEATS)]
    records = await asyncio.gather(*tasks)

    summary: dict[str, Any] = {}
    for v in PLANNER_PROMPTS:
        rs = [r for r in records if r["variant"] == v]
        ok = [r for r in rs if r["got"] == r["expected"]]
        conf = Counter((r["expected"], r["got"]) for r in rs)
        by_route = {e: {"n": sum(1 for r in rs if r["expected"] == e),
                        "acc": round(sum(1 for r in rs if r["expected"] == e and r["got"] == e) / max(1, sum(1 for r in rs if r["expected"] == e)), 3)}
                    for e in ROUTES}  # fmt: skip
        by_cat: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for r in rs:
            by_cat[r["category"]][1] += 1
            by_cat[r["category"]][0] += r["got"] == r["expected"]
        # dao động: câu mà các lần lặp không nhất quán
        per_q: dict[str, set] = defaultdict(set)
        for r in rs:
            per_q[r["sample_id"]].add(r["got"])
        summary[v] = {
            "accuracy": round(len(ok) / len(rs), 3), "n": len(rs), "errors": sum(1 for r in rs if r["error"]),
            "by_expected_route": by_route,
            "confusion": {f"{e} -> {g}": n for (e, g), n in sorted(conf.items(), key=lambda x: str(x))},
            "by_category": {c: f"{a}/{n}" for c, (a, n) in sorted(by_cat.items())},
            "unstable_questions": sum(1 for g in per_q.values() if len(g) > 1) if REPEATS > 1 else None,
            "wrong_ids": [r["sample_id"] for r in rs if r["got"] != r["expected"]][:300],
        }  # fmt: skip
    config = {"llm_provider": "nvidia", "llm_model": s.llm_model, "reasoning_effort": s.llm_reasoning_effort,
              "dataset": DATASET.name, "repeats": REPEATS, "env_prompt": s.query_planning_prompt,
              "finished": datetime.now().isoformat(timespec="seconds")}  # fmt: skip
    write(out_root / "result.json", {"config": config, "summary": summary})
    lines = [f"# Độ chính xác Query Planning ({len(rows)} câu, model {s.llm_model})", "",
             f"`.env` đang dùng: `{s.query_planning_prompt}`", "",
             "| Biến thể | Accuracy | HYBRID (đúng/n) | DOCUMENT (đúng/n) | Lỗi gọi |", "|---|---|---|---|---|"]  # fmt: skip
    for v, d in summary.items():
        h, dc = (
            d["by_expected_route"]["HYBRID_RETRIEVAL"],
            d["by_expected_route"]["LEGAL_DOCUMENT_RETRIEVAL"],
        )
        lines.append(
            f"| {v} | {d['accuracy']:.3f} | {h['acc']:.3f} (n={h['n']}) | {dc['acc']:.3f} (n={dc['n']}) | {d['errors']} |"
        )
    lines += ["", "## Ma trận nhầm lẫn (kỳ vọng -> chọn)", ""]
    for v, d in summary.items():
        lines.append(f"- **{v}**: " + "; ".join(f"{k}: {n}" for k, n in d["confusion"].items()))
    lines += ["", "## Theo category (đúng/tổng)", ""]
    cats = sorted({c for d in summary.values() for c in d["by_category"]})
    lines += ["| category | " + " | ".join(summary) + " |", "|---|" + "---|" * len(summary)]
    lines += [
        f"| {c} | " + " | ".join(d["by_category"].get(c, "–") for d in summary.values()) + " |"
        for c in cats
    ]
    (out_root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if not any(r["error"] for r in records):
        (out_root / COMPLETE_MARK).write_text(
            datetime.now().isoformat(timespec="seconds"), encoding="utf-8"
        )
    print("\n".join(lines))
    log(f"xong; kết quả: {out_root}")


if __name__ == "__main__":
    asyncio.run(main())
