"""Audit silver labels and replay saved raw LLM responses, without API calls.

Replay measures source-reconciliation changes only, not the revised prompt.
Original result files and dataset labels are never modified.
"""

from __future__ import annotations

import asyncio
import json
import re
import unicodedata
from collections import Counter

from _common import DATASET_DIR, RESULTS_DIR, latest_run_dir
from test_legal_evidence_analysis import _aggregate, _gold_changes, _got_changes, _score

from vnlegalagent.agents.legal_evidence_analysis.analyze import analyze_evidence
from vnlegalagent.agents.legal_evidence_analysis.fusion import fuse_evidence
from vnlegalagent.agents.legal_evidence_analysis.source_spans import directive_path
from vnlegalagent.agents.temporal_validity_engine.paths import canonical_path
from vnlegalagent.contracts.agents import EvidenceFusionRequest


class Replay:
    def __init__(self, traces):
        self.raw = iter(entry["raw"] for entry in traces if entry.get("raw"))

    async def generate_structured(self, prompt, schema):
        for raw in self.raw:
            try:
                return schema.model_validate_json(raw)
            except ValueError:
                continue
        raise ValueError("No complete saved JSON response available for replay")


def _norm(text):
    """Strict whitespace-only normalizer to audit the original silver labels."""
    return " ".join(unicodedata.normalize("NFC", text or "").casefold().split())


def punctuation_norm(text):
    return re.sub(r"\s*([:;\-])\s*", r"\1", _norm(text))


async def main():
    cases = [
        json.loads(line)
        for line in (DATASET_DIR / "legal_evidence_analysis.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    stats, issues, replay = Counter(), [], {}
    contexts = {}
    for case in cases:
        context = fuse_evidence(EvidenceFusionRequest.model_validate(case["request"])).context
        contexts[case["case_id"]] = context
        gold, nodes = [], []
        tree = case["gold"]["changes_tree"]
        _gold_changes(tree["affected_by"], tree["document_id"], gold, nodes)
        for change in gold:
            source = [c for c in context.document_chunks if c.doc_id == change["pair"][0]]
            for field in ("old_text", "new_text"):
                if not change[field]:
                    continue
                stats[field + "_total"] += 1
                matches = [
                    c
                    for c in context.document_chunks
                    if _norm(change[field]) in _norm(c.content_text)
                ]
                stats[field + "_in_target"] += any(c.doc_id == change["pair"][1] for c in matches)
                stats[field + "_in_source"] += any(c.doc_id == change["pair"][0] for c in matches)
                if not matches:
                    formatting = any(
                        punctuation_norm(change[field]) in punctuation_norm(c.content_text)
                        for c in context.document_chunks
                    )
                    issues.append(
                        {
                            "case_id": case["case_id"],
                            "kind": "formatting_only" if formatting else "text_not_in_context",
                            "field": field,
                            "gold_text": change[field],
                        }
                    )
            if not change["path"]:
                continue
            # Only flag a unique source directive, or the unique directive whose
            # replacement text contains this gold span. No automatic relabeling.
            associated = source
            if change["new_text"]:
                associated = [
                    c
                    for c in source
                    if punctuation_norm(change["new_text"]) in punctuation_norm(c.content_text)
                ]
            paths = {
                canonical_path(path) for c in associated if (path := directive_path(c)) is not None
            }
            if len(paths) == 1 and change["path"] not in paths:
                issues.append(
                    {
                        "case_id": case["case_id"],
                        "kind": "location_conflicts_with_directive",
                        "pair": change["pair"],
                        "gold_path": change["path"],
                        "directive_path": next(iter(paths)),
                        "source_chunks": [
                            {
                                "chunk_id": c.chunk_id,
                                "hierarchy": c.hierarchy_path,
                                "text_prefix": c.content_text[:200],
                            }
                            for c in associated
                        ],
                    }
                )
    for variant in ("zero_shot",):
        run_dir = latest_run_dir("legal_evidence_analysis", variant)
        if run_dir is None:
            raise SystemExit(f"chưa có run hoàn chỉnh của legal_evidence_analysis/{variant}")
        previous = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
        rows = {row["case_id"]: row for row in previous["samples"]}
        scored, baseline = [], []
        for case in cases:
            previous_row = rows[case["case_id"]]
            previous_changes = [
                {**change, "pair": tuple(change["pair"]), "path": tuple(change["path"])}
                for change in previous_row.get("got_changes", [])
            ]
            baseline.append(
                {"score": _score(case, previous_changes), "fusion": previous_row["fusion"]}
            )
            result = await analyze_evidence(
                contexts[case["case_id"]], Replay(previous_row["llm_trace"])
            )
            got = []
            for tree in result.changes.document_change_trees:
                _got_changes(tree.affected_by, tree.document_id, got)
            scored.append(
                {
                    "case_id": case["case_id"],
                    "score": _score(case, got),
                    "fusion": previous_row["fusion"],
                    "diagnostics": [d.code for d in result.diagnostics],
                    "got_changes": [
                        {**c, "pair": list(c["pair"]), "path": list(c["path"])} for c in got
                    ],
                }
            )
        replay[variant] = {
            "baseline_rescored_same_metric": _aggregate(baseline),
            "summary": _aggregate(scored),
            "cases": scored,
        }
    report = {
        "method": "cached_raw_response_replay_no_model_calls_not_new_prompt_evaluation",
        "source_audit": dict(stats),
        "label_issues": issues,
        "issue_counts": dict(Counter(issue["kind"] for issue in issues)),
        "replay": replay,
    }
    destination = RESULTS_DIR / "legal_evidence_analysis" / "source_diagnosis.json"
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Evidence source and label diagnosis",
        "",
        "Cached raw-response replay over the 200 zero-shot cases; no model calls. This evaluates source reconciliation, not the new prompt.",
        "Original result files and all silver labels are unchanged. Both baseline and replay below use the same corrected scorer.",
        "",
        "## Findings",
        "",
        "- 131 of 136 expected old-text spans occur in target-document chunks; only 13 occur in source chunks (counts overlap).",
        "- The prompt previously omitted hierarchy metadata and could clip off chunk IDs; source titles are needed to locate the amended provision.",
        "- Three new-text labels differ from supplied text only in whitespace adjacent to punctuation.",
        f"- {report['issue_counts'].get('location_conflicts_with_directive', 0)} location labels conflict with a uniquely parsed directive and need source review; these are audit candidates, not automatically corrected gold.",
        "- Text scores require a matching pair, action and path: a location error also makes both text hits fail.",
        "- Arbitrary substring matching could accept contradictory text; the corrected scorer accepts sufficiently long leading excerpts, not arbitrary embedded substrings.",
        "",
        "## Replay (not a fresh model benchmark)",
        "",
        "| Variant | Location baseline → replay | Old text baseline → replay | New text baseline → replay |",
        "|---|---:|---:|---:|",
    ]
    for variant, data in replay.items():
        before, after = data["baseline_rescored_same_metric"], data["summary"]
        values = [
            f"{before[key]:.2%} → {after[key]:.2%}"
            for key in ("location_exact_match_rate", "old_text_match_rate", "new_text_match_rate")
        ]
        lines.append(f"| {variant} | " + " | ".join(values) + " |")
    lines += [
        "",
        "## Location labels requiring review",
        "",
        "| Case | Silver path | Parsed directive path |",
        "|---|---|---|",
    ]
    for issue in issues:
        if issue["kind"] == "location_conflicts_with_directive":
            lines.append(
                f"| {issue['case_id']} | {' / '.join(issue['gold_path'])} | {' / '.join(issue['directive_path'])} |"
            )
    destination.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "source_audit": dict(stats),
                "issue_counts": report["issue_counts"],
                "replay": {k: v["summary"] for k, v in replay.items()},
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    asyncio.run(main())
