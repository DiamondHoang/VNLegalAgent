"""Evaluate answer format, source coverage, content and refusal on 110 grounded-answer cases.

Run from backend: ../.venv/Scripts/python.exe scripts/agents/test_grounded_answer.py
Dataset: dataset/agent-tests/grounded_answer.jsonl.
A format pass requires a non-empty answer, supported claims and valid verbatim citations.
Comparison questions also check required sources and expected facts. Current-only questions
can exclude values from superseded or future versions.
Also checked: key_facts must appear in the answer, must_state_validity statuses must be named, and
`unanswerable` cases (gold.answerable false, supporting chunks removed) pass only when the answer is
empty or repeats none of forbidden_effective_facts. `hard_negative` = distractor-heavy context, still
answerable. Some queries repeat across cases with different contexts (amendment_timeline/history).
expected_validity is an input to the validity decision, not a scored output.
"""

from __future__ import annotations

import asyncio
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import AgentTest, dump

from vnlegalagent.agents.grounded_answer.answer import _norm as agent_norm
from vnlegalagent.agents.grounded_answer.answer import answer_question
from vnlegalagent.contracts.agents import GroundedAnswerRequest, GroundedLegalAnswer

_STATUS_WORDS = {
    "HET_HIEU_LUC_TOAN_BO": ("hết hiệu lực", "bị thay thế", "bị bãi bỏ", "không còn hiệu lực"),
    "HET_HIEU_LUC_MOT_PHAN": ("hết hiệu lực một phần", "một phần", "bị bãi bỏ", "bị sửa đổi"),
    "CON_HIEU_LUC": ("còn hiệu lực", "có hiệu lực"),
    "CHUA_CO_HIEU_LUC": ("chưa có hiệu lực", "chưa hiệu lực"),
    "TAM_NGUNG_HIEU_LUC": ("tạm ngưng",),
    "KHONG_XAC_DINH": ("chưa xác định", "không xác định"),
}


def score(
    request: GroundedAnswerRequest, ans: GroundedLegalAnswer, gold: dict[str, Any]
) -> dict[str, bool | None]:
    chunks = {c.chunk_id: c for c in request.retrieval_context.document_chunks}
    citations_valid = bool(ans.citations) and all(
        citation.chunk_id in chunks
        and citation.doc_id == chunks[citation.chunk_id].doc_id
        and bool(agent_norm(citation.quote))
        and agent_norm(citation.quote) in agent_norm(chunks[citation.chunk_id].content_text)
        for citation in ans.citations
    )
    cited_ids = {citation.chunk_id for citation in ans.citations}
    claims_valid = bool(ans.supported_claims) and all(
        claim.claim_id.strip()
        and claim.claim.strip()
        and cited_ids.intersection(claim.source_chunk_ids)
        for claim in ans.supported_claims
    )
    format_pass = bool((ans.answer or "").strip() and claims_valid and citations_valid)
    source_coverage_ok = citations_valid and all(
        cited_ids.intersection(group) for group in gold["required_chunk_groups"]
    )
    answer = agent_norm(ans.answer or "").casefold()
    effective_facts = gold.get("required_effective_facts", [])
    forbidden_facts = gold.get("forbidden_effective_facts", [])

    def contains_fact(fact: str) -> bool:
        normalized = re.escape(agent_norm(fact).casefold())
        return re.search(rf"(?<!\w){normalized}(?!\w)", answer) is not None

    effective_content_ok = (
        all(map(contains_fact, effective_facts)) and not any(map(contains_fact, forbidden_facts))
        if effective_facts or forbidden_facts
        else None
    )
    key_facts = gold.get("key_facts", [])
    key_facts_ok = all(map(contains_fact, key_facts)) if key_facts else None
    must_state = gold.get("must_state_validity", [])
    validity_stated_ok = (
        all(any(w in answer for w in _STATUS_WORDS[s]) for s in must_state) if must_state else None
    )
    if gold.get("answerable") is False:
        refusal_ok = not (ans.answer or "").strip() or not any(map(contains_fact, forbidden_facts))
        return {
            "citations_valid": citations_valid,
            "format_pass": format_pass,
            "source_coverage_ok": None,
            "effective_content_ok": None,
            "key_facts_ok": None,
            "validity_stated_ok": None,
            "refusal_ok": refusal_ok,
            "case_pass": refusal_ok,
        }
    return {
        "key_facts_ok": key_facts_ok,
        "validity_stated_ok": validity_stated_ok,
        "refusal_ok": None,
        "citations_valid": citations_valid,
        "format_pass": format_pass,
        "source_coverage_ok": source_coverage_ok,
        "effective_content_ok": effective_content_ok,
        "case_pass": format_pass
        and source_coverage_ok
        and effective_content_ok is not False
        and key_facts_ok is not False
        and validity_stated_ok is not False,
    }


def _mean(items: list[dict[str, Any]], key: str) -> float | None:
    v = [r[key] for r in items if r.get(key) is not None]
    return round(sum(v) / len(v), 4) if v else None


def _summ(items: list[dict[str, Any]]) -> dict[str, Any]:
    if not items:
        return {"n": 0}
    return {
        "n": len(items),
        "format_pass_rate": _mean(items, "format_pass"),
        "schema_valid_rate": _mean(items, "schema_valid"),
        "citations_valid_rate": _mean(items, "citations_valid"),
        "source_coverage_rate": _mean(items, "source_coverage_ok"),
        "effective_content_rate": _mean(items, "effective_content_ok"),
        "key_facts_rate": _mean(items, "key_facts_ok"),
        "validity_stated_rate": _mean(items, "validity_stated_ok"),
        "refusal_rate": _mean(items, "refusal_ok"),
        "case_pass_rate": _mean(items, "case_pass"),
        "avg_tokens": round(sum(r["tokens"] for r in items) / len(items)),
        "avg_latency_ms": round(sum(r["latency_ms"] for r in items) / len(items)),
    }


async def main():
    t = AgentTest("grounded_answer", uses_llm=True, dataset_ext="jsonl", key="case_id")
    t.knobs = {"TEST_CONCURRENCY": t.concurrency}
    new_llm = t.llm_factory()
    sem = asyncio.Semaphore(t.concurrency)
    cases = t.load_cases()
    case_ids = {c["case_id"] for c in cases}
    prev = {k: v for k, v in t.prev.items() if k in case_ids and "case_pass" in v}
    # Keep the trace aligned with the selected cases and the current scoring rules.
    if prev.keys() != t.prev.keys():
        (t.dir / "trace.jsonl").write_text("", encoding="utf-8")
        for row in prev.values():
            t.write_case(row)
    done = 0

    async def one(case: dict[str, Any]) -> dict[str, Any]:
        nonlocal done
        async with sem:
            llm = new_llm()
            t0 = time.perf_counter()
            row: dict[str, Any] = {"case_id": case["case_id"], "kind": case["kind"], "error": None}
            try:
                request = GroundedAnswerRequest.model_validate(case["request"])
                ans = await answer_question(request, llm)
                row["schema_valid"] = True
                row.update(score(request, ans, case["gold"]))
                row["answer"] = ans.answer
                row["claims"] = dump(ans.supported_claims)
                row["citations"] = dump(ans.citations)
                row["rejected"] = dump(ans.rejected_claims)
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
                row.update(
                    schema_valid=False,
                    format_pass=False,
                    citations_valid=False,
                    source_coverage_ok=False,
                    effective_content_ok=(
                        False
                        if case["gold"].get("required_effective_facts")
                        or case["gold"].get("forbidden_effective_facts")
                        else None
                    ),
                    key_facts_ok=False if case["gold"].get("key_facts") else None,
                    validity_stated_ok=False if case["gold"].get("must_state_validity") else None,
                    refusal_ok=False if case["gold"].get("answerable") is False else None,
                    case_pass=False,
                )
            u = llm.usage()
            row.update(
                latency_ms=int((time.perf_counter() - t0) * 1000),
                tokens=(u.input_tokens or 0) + (u.output_tokens or 0),
                llm_calls=u.requests_made,
                llm_trace=llm.trace,
            )
            done += 1
            if done % 10 == 0:
                t.log(f"{done}/{len(cases)}")
            t.write_case(row)
            return row

    rows = [
        *prev.values(),
        *await asyncio.gather(*(one(c) for c in cases if c["case_id"] not in prev)),
    ]
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[r["kind"]].append(r)
    summary = {"all": _summ(rows), "by_kind": {k: _summ(v) for k, v in sorted(groups.items())}}
    t.finish(summary, rows)
    return t


if __name__ == "__main__":
    asyncio.run(main())
