"""Test agent 5: Legal Evidence Analysis Agent (hợp nhất bằng chứng + trích xuất thay đổi; bước trích xuất dùng LLM).

Chạy:  cd backend && uv run python scripts/agents/test_legal_evidence_analysis.py
Cấu hình từ .env: khóa/model NVIDIA_*,
TEST_CONCURRENCY, TEST_LIMIT.
Không cần DB: mỗi ca đã mang sẵn đầu vào (`request` dạng EvidenceFusionRequest) và đáp án (`gold`).

Tập test: dataset/agent-tests/legal_evidence_analysis.jsonl (200 ca dựng từ kho thật, đáp án bán tự động/silver, phân tầng:
de = 1 văn bản tác động; vua = nhiều thay đổi / cấp điều khoản; kho = cây nhiều tầng, old_text thật, nhiều nhiễu;
bien = cắt ngân sách, nhiễu khó, văn bản nguồn chưa nạp, xung đột nội dung, chỉ có quan hệ thông tin).

Mỗi ca chạy: `fuse_evidence` (không LLM) -> `analyze_evidence` (LLM) với ngân sách ký tự của ca. Chỉ số:
  Bước hợp nhất (Fusion): fusion_keeps_all (đủ mọi chunk duy nhất, không mất), fusion_no_dup (không trùng chunk),
    fusion_diag_ok (số chẩn đoán missing_pointer/content_conflict đúng như đáp án), directive_in_context (đoạn chỉ thị còn trong ngữ cảnh).
  Bước trích xuất (đáp án = cạnh có thay đổi trong gold.changes_tree; cặp = (văn bản tác động, văn bản bị tác động) theo chiều `direction`):
    pair_found_rate        tỷ lệ cặp gold mà agent trả ít nhất một thay đổi
    action_match_rate      tỷ lệ (cặp, hành động) gold được trả đúng
    location_exact_match   tỷ lệ thay đổi gold có đường dẫn điều khoản được trả đúng (cặp + hành động + chuỗi nhãn điều/khoản/điểm)
    old_text_match / new_text_match  tỷ lệ thay đổi gold có cụm cũ/mới mà agent trả khớp (chuẩn hóa khoảng trắng; chấp nhận một bên là
                           tiền tố/chứa trong bên kia vì agent chỉ trích khoảng 150 ký tự đầu)
    extra_pairs            số cặp agent trả mà gold không có thay đổi (cặp thừa)
    negative_false_positive  số ca không có thay đổi nào (chỉ quan hệ thông tin) mà agent vẫn trả thay đổi
    hydration_violations   số thay đổi bịa ở văn bản nguồn chưa nạp (không có chunk)
  Cùng các chỉ số theo `tier` và `kind`; số lỗi; token và độ trễ.
Kết quả: results/agent-tests/legal_evidence_analysis/{trace.jsonl,result.json,report.md,run.log} (mỗi lần chạy ghi đè kết quả cũ).
"""

from __future__ import annotations

import asyncio
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import AgentTest, dump

from vnlegalagent.agents.legal_evidence_analysis.analyze import analyze_evidence
from vnlegalagent.agents.legal_evidence_analysis.fusion import fuse_evidence
from vnlegalagent.agents.temporal_validity_engine.paths import canonical_path
from vnlegalagent.contracts.agents import EvidenceFusionRequest

Pair = tuple[str, str]


def _norm(text: str | None) -> str:
    normalized = " ".join(unicodedata.normalize("NFC", text or "").casefold().split())
    # OCR/HTML sources differ only in spaces adjacent to these punctuation marks.
    # Preserve every word, digit and punctuation mark; never normalize substantive content.
    return re.sub(r"\s*([:;\-])\s*", r"\1", normalized)


def _text_ok(got: str | None, want: str | None) -> bool:
    g, w = (_norm(value).strip('“”" ') for value in (got, want))
    if not w:
        return not g
    # A leading excerpt is permitted; an arbitrary shared substring is not.
    # For example, "được chuyển giao" must not match "không được chuyển giao".
    return bool(g) and (
        g == w or (len(g) >= min(40, len(w)) and (w.startswith(g) or g.startswith(w)))
    )


def _gold_changes(
    nodes: list[dict[str, Any]],
    parent: str,
    out: list[dict[str, Any]],
    nodes_out: list[dict[str, Any]],
) -> None:
    """Gold không ghi direction: mọi nút là bên tác động lên văn bản cha (incoming)."""
    for n in nodes:
        pair: Pair = (n["document_id"], parent)
        nodes_out.append(
            {
                "pair": pair,
                "n_changes": len(n.get("changes", [])),
                "not_hydrated": bool(n.get("not_hydrated")),
            }
        )
        for c in n.get("changes", []):
            out.append({"pair": pair, "action": c["action"], "path": canonical_path(c.get("target_hierarchy_path")),
                        "old_text": c.get("old_text"), "new_text": c.get("new_text")})  # fmt: skip
        _gold_changes(n.get("affected_by", []), n["document_id"], out, nodes_out)


def _got_changes(nodes: list[Any], parent: str, out: list[dict[str, Any]]) -> None:
    for n in nodes:
        pair: Pair = (
            (parent, n.document_id) if n.direction == "outgoing" else (n.document_id, parent)
        )
        for c in n.changes:
            out.append({"pair": pair, "action": c.action.value, "path": canonical_path(c.target_hierarchy_path),
                        "old_text": c.old_text, "new_text": c.new_text})  # fmt: skip
        _got_changes(n.affected_by, n.document_id, out)


def _score(case: dict[str, Any], got: list[dict[str, Any]]) -> dict[str, Any]:
    gold: list[dict[str, Any]] = []
    gnodes: list[dict[str, Any]] = []
    tree = case["gold"]["changes_tree"]
    _gold_changes(tree["affected_by"], tree["document_id"], gold, gnodes)

    # Provision labels identify the same location regardless of capitalization.
    def path_key(change: dict[str, Any]) -> tuple[Pair, str, tuple[str, ...]]:
        return change["pair"], change["action"], tuple(label.casefold() for label in change["path"])

    gold_pairs = {c["pair"] for c in gold}
    got_pairs = {c["pair"] for c in got}
    gold_acts = {(c["pair"], c["action"]) for c in gold}
    got_acts = {(c["pair"], c["action"]) for c in got}
    path_gold = [c for c in gold if c["path"]]
    got_paths = {path_key(c) for c in got}
    # chỉ chấm văn bản khi agent đã trả đúng (cặp, hành động, đường dẫn)
    old_gold = [c for c in gold if c["old_text"]]
    new_gold = [c for c in gold if c["new_text"]]

    def text_hit(c: dict[str, Any], field: str) -> bool:
        return any(path_key(g) == path_key(c) and _text_ok(g[field], c[field]) for g in got)

    hydrated_bad = {n["pair"] for n in gnodes if n["not_hydrated"]}
    return {
        "n_gold_pairs": len(gold_pairs), "pairs_found": len(gold_pairs & got_pairs),
        "n_gold_actions": len(gold_acts), "actions_found": len(gold_acts & got_acts),
        "n_gold_paths": len(path_gold), "paths_found": sum(path_key(c) in got_paths for c in path_gold),
        "n_old_at_matched_path": sum(path_key(c) in got_paths for c in old_gold),
        "n_new_at_matched_path": sum(path_key(c) in got_paths for c in new_gold),
        "n_gold_old": len(old_gold), "old_found": sum(1 for c in old_gold if text_hit(c, "old_text")),
        "n_gold_new": len(new_gold), "new_found": sum(1 for c in new_gold if text_hit(c, "new_text")),
        "extra_pairs": len(got_pairs - gold_pairs),
        "negative_case": not gold, "negative_false_positive": int(not gold and bool(got)),
        "hydration_violations": sum(1 for c in got if c["pair"] in hydrated_bad),
        "got_pairs": sorted(map(list, got_pairs)), "gold_pairs": sorted(map(list, gold_pairs)),
    }  # fmt: skip


def _rate(rows: list[dict[str, Any]], found: str, total: str) -> float | None:
    n = sum(r["score"].get(total, 0) for r in rows if r.get("score"))
    return (
        round(sum(r["score"][found] for r in rows if r.get("score") and total in r["score"]) / n, 4)
        if n
        else None
    )


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r for r in rows if r.get("score")]
    fus = [r["fusion"] for r in scored]
    out: dict[str, Any] = {
        "n_cases": len(rows),
        "pair_found_rate": _rate(rows, "pairs_found", "n_gold_pairs"),
        "action_match_rate": _rate(rows, "actions_found", "n_gold_actions"),
        "location_exact_match_rate": _rate(rows, "paths_found", "n_gold_paths"),
        "old_text_match_rate": _rate(rows, "old_found", "n_gold_old"),
        "new_text_match_rate": _rate(rows, "new_found", "n_gold_new"),
        "old_text_match_given_location": _rate(rows, "old_found", "n_old_at_matched_path"),
        "new_text_match_given_location": _rate(rows, "new_found", "n_new_at_matched_path"),
        "extra_pairs": sum(r["score"]["extra_pairs"] for r in scored),
        "negative_cases": sum(r["score"]["negative_case"] for r in scored),
        "negative_false_positive": sum(r["score"]["negative_false_positive"] for r in scored),
        "hydration_violations": sum(r["score"]["hydration_violations"] for r in scored),
    }
    for key in ("keeps_all", "no_dup", "diag_ok", "directive_in_context"):
        out[f"fusion_{key}"] = round(sum(f[key] for f in fus) / len(fus), 4) if fus else None
    return out


async def main():
    t = AgentTest("legal_evidence_analysis", uses_llm=True, dataset_ext="jsonl", key="case_id")
    s = t.settings
    t.knobs = {
        "TEST_CONCURRENCY": t.concurrency,
    }
    new_llm = t.llm_factory()
    cases = t.load_cases()
    sem = asyncio.Semaphore(t.concurrency)
    done = 0

    async def one(case: dict[str, Any]) -> dict[str, Any]:
        nonlocal done
        async with sem:
            llm = new_llm()
            t0 = time.perf_counter()
            row: dict[str, Any] = {
                "case_id": case["case_id"],
                "tier": case["tier"],
                "kind": case["kind"],
                "error": None,
            }
            try:
                fused = fuse_evidence(EvidenceFusionRequest.model_validate(case["request"]))
                ids = [c.chunk_id for c in fused.context.document_chunks]
                g = case["gold"]["context"]
                diag = Counter(
                    d.code
                    for d in fused.diagnostics
                    if d.code in ("missing_pointer", "content_conflict")
                )
                row["fusion"] = {
                    "keeps_all": sorted(ids) == sorted(g["unique_chunk_ids"]),
                    "no_dup": len(ids) == len(set(ids)),
                    "diag_ok": all(
                        diag.get(k, 0) == v for k, v in g["expected_diagnostics"].items()
                    )
                    and set(diag) <= set(g["expected_diagnostics"]),
                    "directive_in_context": set(g["directive_chunk_ids"]) <= set(ids),
                }
                out = await analyze_evidence(fused.context, llm)
                got: list[dict[str, Any]] = []
                for tree in out.changes.document_change_trees:
                    _got_changes(tree.affected_by, tree.document_id, got)
                row["score"] = _score(case, got)
                row["got_changes"] = [
                    {**c, "pair": list(c["pair"]), "path": list(c["path"])} for c in got
                ]
                row["diagnostics"] = [d.code for d in out.diagnostics]
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
            u = llm.usage()
            row.update({
                "llm_trace": llm.trace, "llm_calls": u.requests_made, "n_llm_errors": sum(1 for x in llm.trace if "error" in x),
                "tokens": (u.input_tokens or 0) + (u.output_tokens or 0), "latency_ms": int((time.perf_counter() - t0) * 1000),
            })  # fmt: skip
            done += 1
            if done % 20 == 0:
                t.log(f"{done}/{len(cases)}")
            t.write_case(dump(row))
            return row

    keep = {c["case_id"] for c in cases}
    prev = {k: v for k, v in t.prev.items() if k in keep}
    rows = [
        *prev.values(),
        *await asyncio.gather(*(one(c) for c in cases if c["case_id"] not in prev)),
    ]
    rows.sort(key=lambda r: r["case_id"])

    summary: dict[str, Any] = {"all": _aggregate(rows)}
    for key in ("tier", "kind"):
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            groups[r[key]].append(r)
        summary[f"by_{key}"] = {
            k: {
                m: v
                for m, v in _aggregate(g).items()
                if m
                in (
                    "n_cases",
                    "pair_found_rate",
                    "action_match_rate",
                    "location_exact_match_rate",
                    "extra_pairs",
                    "negative_false_positive",
                )
            }
            for k, g in sorted(groups.items())
        }
    lat = sorted(r["latency_ms"] for r in rows) or [0]
    summary["errors"] = sum(r["error"] is not None for r in rows)
    summary["latency_ms"] = {"p50": lat[len(lat) // 2], "p95": lat[int(len(lat) * 0.95)]}
    summary["avg_tokens"] = round(sum(r["tokens"] for r in rows) / len(rows)) if rows else 0
    summary["diagnostics"] = dict(Counter(d for r in rows for d in r.get("diagnostics", [])))
    t.finish(summary, rows)
    return t


if __name__ == "__main__":
    asyncio.run(main())
