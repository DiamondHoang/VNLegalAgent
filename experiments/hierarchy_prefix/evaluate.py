"""Score V0 / V1 / V2 against the gold set and say whether the difference is real.

With 32 questions in stratum A, a three-point move in recall@10 is one
question changing its mind. Reporting that as a percentage alone would invite
a conclusion the data cannot carry, so every headline number here is printed
next to the raw counts and a paired sign test over per-question rank changes.
The sign test is the honest minimum: it asks only "did more questions get
better than got worse, more often than a coin would".

Metrics are computed per stratum, never pooled, because the two strata are
expected to move in opposite directions and a pooled average would cancel them
into a flat "no effect".

Usage::

    python experiments/hierarchy_prefix/evaluate.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict

K_VALUES = (1, 5, 10)


def sign_test_p(better: int, worse: int) -> float:
    """Two-sided exact binomial p for ``better`` successes in ``better+worse``.

    Ties are dropped, which is the standard sign test. Returns 1.0 when there
    is nothing to test.
    """
    n = better + worse
    if n == 0:
        return 1.0
    k = min(better, worse)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2 * tail)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="experiments/hierarchy_prefix/out")
    parser.add_argument("--gold", default="experiments/hierarchy_prefix/out/gold_set.json")
    parser.add_argument("--report", default="experiments/hierarchy_prefix/out/results.json")
    parser.add_argument(
        "--variants",
        default="V0,V2",
        help=(
            "biến thể bi-encoder cần chấm. Mặc định bỏ V1: emb_V1.npy còn trên đĩa "
            "từ vòng trước, nếu không lọc thì nó vẫn chui vào bảng và vào cả phép "
            "kiểm định cặp."
        ),
    )
    parser.add_argument(
        "--baseline",
        default="V0",
        help="arm every other arm is compared against in the paired sign test",
    )
    args = parser.parse_args()

    import numpy as np

    with open(args.gold, encoding="utf-8") as handle:
        entries = json.load(handle)["entries"]
    with open(os.path.join(args.out_dir, "emb_ids.json"), encoding="utf-8") as handle:
        chunk_ids = json.load(handle)
    index_of = {cid: i for i, cid in enumerate(chunk_ids)}

    queries = np.load(os.path.join(args.out_dir, "emb_queries.npy"))
    variants = {}
    for variant in [v.strip() for v in args.variants.split(",") if v.strip()]:
        path = os.path.join(args.out_dir, f"emb_{variant}.npy")
        if os.path.exists(path):
            variants[variant] = np.load(path)
    if "V0" not in variants:
        raise SystemExit("emb_V0.npy missing - run embed_variants.py first")

    missing = [e["gold_chunk_id"] for e in entries if e["gold_chunk_id"] not in index_of]
    if missing:
        raise SystemExit(f"{len(missing)} gold chunks are not in the embedded sample")

    # rank[variant][i] = 1-based rank of the gold chunk for question i
    ranks: dict[str, list[int]] = {}
    for variant, matrix in variants.items():
        scores = queries @ matrix.T  # both L2-normalised -> cosine
        order = np.argsort(-scores, axis=1)
        per_question = []
        for i, entry in enumerate(entries):
            gold_row = index_of[entry["gold_chunk_id"]]
            position = int(np.where(order[i] == gold_row)[0][0]) + 1
            per_question.append(position)
        ranks[variant] = per_question

    # Reranked arms arrive as ranks already, not as a matrix: a cross-encoder
    # produces a score per (question, candidate) pair, never an embedding.
    rerank_path = os.path.join(args.out_dir, "rerank_ranks.json")
    rerank_meta: dict = {}
    if os.path.exists(rerank_path):
        with open(rerank_path, encoding="utf-8") as handle:
            payload = json.load(handle)
        rerank_meta = {k: v for k, v in payload.items() if k != "ranks"}
        for arm, values in payload.get("ranks", {}).items():
            if len(values) != len(entries):
                print(
                    f"  skipping {arm}: {len(values)}/{len(entries)} questions scored "
                    "- rerun rerank.py to finish it"
                )
                continue
            ranks[arm] = values

    arms = list(ranks)
    if args.baseline not in arms:
        raise SystemExit(f"baseline {args.baseline!r} not among {arms}")

    strata = sorted({e["stratum"] for e in entries})
    report: dict = {"n_chunks": len(chunk_ids), "n_questions": len(entries), "strata": {}}

    def metrics(indices: list[int], variant: str) -> dict:
        rs = [ranks[variant][i] for i in indices]
        out = {f"recall@{k}": round(sum(1 for r in rs if r <= k) / len(rs), 4) for k in K_VALUES}
        out["mrr@10"] = round(sum(1 / r if r <= 10 else 0.0 for r in rs) / len(rs), 4)
        out["median_rank"] = sorted(rs)[len(rs) // 2]
        out["hits@10"] = sum(1 for r in rs if r <= 10)
        out["hits@1"] = sum(1 for r in rs if r <= 1)
        out["n"] = len(rs)
        return out

    by_stratum = defaultdict(list)
    for i, entry in enumerate(entries):
        by_stratum[entry["stratum"]].append(i)

    # The pooled view. Printed last and kept clearly separate, because the two
    # strata are expected to move in opposite directions and a pooled average
    # can cancel them into a flat "no effect". It is here so the combined
    # figure is reproducible from the script rather than recomputed by hand
    # somewhere else - a number nobody can regenerate is not a result.
    ALL = "ALL"
    by_stratum[ALL] = list(range(len(entries)))
    strata = [s for s in strata if s != ALL] + [ALL]

    label = {
        "A": "A - hierarchy-dependent (prefix expected to help)",
        "B": "B - self-contained control (prefix must not hurt)",
        ALL: f"TẤT CẢ {len(entries)} câu (gộp A + B — đọc kèm hai bảng trên, "
             "hai nhóm có thể ngược chiều nhau)",
    }

    for stratum in strata:
        indices = by_stratum[stratum]
        block: dict = {
            "label": label.get(stratum, stratum),
            "baseline": args.baseline,
            "variants": {},
            "comparisons": {},
        }
        for variant in arms:
            block["variants"][variant] = metrics(indices, variant)
        for variant in arms:
            if variant == args.baseline:
                continue
            base = ranks[args.baseline]
            better = sum(1 for i in indices if ranks[variant][i] < base[i])
            worse = sum(1 for i in indices if ranks[variant][i] > base[i])
            same = len(indices) - better - worse
            block["comparisons"][variant] = {
                "better": better,
                "worse": worse,
                "unchanged": same,
                "sign_test_p": round(sign_test_p(better, worse), 4),
                "ranks_gained": sum(max(0, base[i] - ranks[variant][i]) for i in indices),
                "ranks_lost": sum(max(0, ranks[variant][i] - base[i]) for i in indices),
                "into_top10": sum(
                    1 for i in indices if base[i] > 10 >= ranks[variant][i]
                ),
                "out_of_top10": sum(
                    1 for i in indices if ranks[variant][i] > 10 >= base[i]
                ),
            }
        report["strata"][stratum] = block

    # Per-question detail, so a surprising headline can be traced to a case.
    report["questions"] = [
        {
            "question": entry["question"],
            "stratum": entry["stratum"],
            "gold_chunk_id": entry["gold_chunk_id"],
            "content_chars": entry["content_chars"],
            "ranks": {v: ranks[v][i] for v in arms},
        }
        for i, entry in enumerate(entries)
    ]

    if rerank_meta:
        report["rerank"] = rerank_meta

    with open(args.report, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)

    # ---- console summary -------------------------------------------------
    print(f"\ncorpus {report['n_chunks']:,} chunks   questions {report['n_questions']}\n")
    for stratum in strata:
        block = report["strata"][stratum]
        print(block["label"])
        header = (
            f"  {'':13} "
            + "".join(f"{f'R@{k}':>8}" for k in K_VALUES)
            + f"{'MRR@10':>9}{'medRank':>9}"
            + ("   hạng 1" if stratum == ALL else "")
        )
        print(header)
        for variant in arms:
            m = block["variants"][variant]
            row = f"  {variant:13} " + "".join(f"{m[f'recall@{k}']:>8.3f}" for k in K_VALUES)
            hits = f"{m['hits@1']:>5}/{m['n']}" if stratum == ALL else ""
            print(row + f"{m['mrr@10']:>9.3f}{m['median_rank']:>9}{hits}")
        print()
        for variant, cmp in block["comparisons"].items():
            verdict = (
                "khác biệt có ý nghĩa" if cmp["sign_test_p"] < 0.05 else "CHƯA đủ bằng chứng"
            )
            print(
                f"  {variant:13} vs {args.baseline}: tốt hơn {cmp['better']:>2}, "
                f"xấu hơn {cmp['worse']:>2}, không đổi {cmp['unchanged']:>2}  "
                f"(p={cmp['sign_test_p']}) -> {verdict}"
            )
            print(
                f"  {'':13}    vào top-10: {cmp['into_top10']:>2}, "
                f"ra khỏi top-10: {cmp['out_of_top10']:>2}, "
                f"bậc ròng: {cmp['ranks_gained'] - cmp['ranks_lost']:>+5}"
            )
        print()

    print(f"Full report -> {args.report}")


if __name__ == "__main__":
    main()
