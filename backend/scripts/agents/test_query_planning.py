"""Test agent 1: Query Planning Agent (dùng LLM). Câu hỏi -> điểm vào (route), chạy cô lập, không qua agent khác.

Chạy:  cd backend && ../.venv/Scripts/python.exe scripts/agents/test_query_planning.py
Cấu hình từ .env: khóa/model NVIDIA_*, QUERY_PLANNING_PROMPT (zero_shot_description|zero_shot_rules|few_shot), TEST_CONCURRENCY, TEST_LIMIT.
Tập test mặc định: dataset/agent-tests/query_planning.jsonl, bản sao của bộ e2e (dataset/e2e/e2e_240.jsonl, 240 câu,
120 câu mỗi route); sửa bộ e2e thì chép lại tệp này.
Đổi tập test: đặt biến môi trường QUERY_PLANNING_DATASET (đường dẫn tính từ gốc repo, vd. dataset/e2e/<tập_khác>.jsonl);
bảng so sánh khi đó ghi vào report_<tên_tập>.md để không đè report.md của tập mặc định.
Chỉ số: route accuracy (chia theo độ khó/loại câu hỏi), số lỗi schema/gọi LLM, ma trận nhầm, token, độ trễ.
Kết quả: results/agent-tests/query_planning/<model>/<biến_thể>/run_N/ (run dở thì chạy tiếp, đủ rồi thì mở run mới).
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import REPO_ROOT, AgentTest, dump, run_all

from vnlegalagent.agents.query_planning.planner import PLANNER_PROMPTS, SystemClock, plan_query

_custom = os.environ.get("QUERY_PLANNING_DATASET")
DATASET = REPO_ROOT / _custom if _custom else None  # None = tập mặc định của agent
if DATASET and not DATASET.is_file():
    sys.exit(f"Không thấy tập test: {DATASET}")


async def main(variant: str):
    t = AgentTest(
        "query_planning",
        uses_llm=True,
        dataset_ext="jsonl",
        variant=variant,
        dataset_path=DATASET,
    )
    t.knobs = {"QUERY_PLANNING_PROMPT": variant, "TEST_CONCURRENCY": t.concurrency}
    new_llm = t.llm_factory()
    clock = SystemClock()
    samples = [
        SimpleNamespace(**{**r, "as_of_date": date.fromisoformat(r["as_of_date"])})
        for r in t.load_cases()
    ]
    if t.prev.keys() - {s.sample_id for s in samples}:
        sys.exit(f"{t.dir} đang chạy dở với tập test khác; chạy tiếp bằng đúng tập đó trước.")
    sem = asyncio.Semaphore(t.concurrency)
    done = 0

    async def one(s: Any) -> dict[str, Any]:
        nonlocal done
        async with sem:
            llm = new_llm()
            t0 = time.perf_counter()
            pred, error, plan_dump, diags = None, None, None, []
            try:
                res = await plan_query(
                    s.question,
                    llm=llm,
                    clock=clock,
                    as_of_date=s.as_of_date,
                    prompt_variant=variant,
                )
                pred = res.plan.selected_agent if res.plan else None
                plan_dump = dump(res.plan)
                diags = dump(getattr(res, "diagnostics", []))
            except Exception as exc:
                error = f"{type(exc).__name__}: {str(exc)[:160]}"
            u = llm.usage()
            done += 1
            if done % 20 == 0:
                t.log(f"{done}/{len(samples)}")
            row = {
                "sample_id": s.sample_id, "question": s.question, "as_of_date": str(s.as_of_date),
                "plan": plan_dump, "diagnostics": diags, "llm_trace": llm.trace, "difficulty": s.difficulty,
                "category": s.category, "expected": s.expected_route, "predicted": pred,
                "error": error, "requests": u.requests_made, "n_errors": sum(1 for x in llm.trace if "error" in x),
                "tokens": (u.input_tokens or 0) + (u.output_tokens or 0),
                "latency_ms": int((time.perf_counter() - t0) * 1000),
            }  # fmt: skip
            t.write_case(row)
            return row

    prev = {k: v for k, v in t.prev.items() if k in {s.sample_id for s in samples}}
    rows = [
        *prev.values(),
        *await asyncio.gather(*(one(s) for s in samples if s.sample_id not in prev)),
    ]

    def acc(items: list[dict[str, Any]]) -> float:
        return (
            round(sum(r["expected"] == r["predicted"] for r in items) / len(items), 4)
            if items
            else 0.0
        )

    summary: dict[str, Any] = {"all": {"n": len(rows), "route_accuracy": acc(rows)}}
    for key in ("difficulty", "category"):
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            groups[r[key]].append(r)
        summary[key] = {k: {"n": len(v), "route_accuracy": acc(v)} for k, v in groups.items()}
    summary["schema_or_call_failures"] = sum(r["error"] is not None for r in rows)
    summary["confusion"] = {
        f"{k[0]}->{k[1]}": v
        for k, v in Counter((r["expected"], r["predicted"]) for r in rows).items()
    }
    lat = sorted(r["latency_ms"] for r in rows) or [0]
    summary["latency_ms"] = {"p50": lat[len(lat) // 2], "p95": lat[int(len(lat) * 0.95)]}
    summary["avg_tokens"] = round(sum(r["tokens"] for r in rows) / len(rows)) if rows else 0
    t.finish(summary, rows)
    return t


if __name__ == "__main__":
    report_name = f"report_{DATASET.stem}.md" if DATASET else "report.md"
    asyncio.run(run_all("query_planning", list(PLANNER_PROMPTS), main, report_name))
