"""Re-score the top-K candidates with a cross-encoder. Run where the GPU is.

The bi-encoder embeds the question and the provision separately and compares
two vectors, so a chunk's vector is fixed before any question exists. A
cross-encoder reads the pair together and can weigh the question against the
provision word by word. It is far too slow for 672.614 chunks, which is why
it only ever sees the shortlist the bi-encoder produced.

**What this measures.** Four arms, chosen so two different questions can be
told apart:

``R0_plain``      retrieve with the V0 index, rerank the bare provision text.
``R0_prefixed``   retrieve with the V0 index, rerank text with the hierarchy
                  prefix built *at query time*.
``R2_plain``      retrieve with the V2 index, rerank the bare provision text.
``R2_prefixed``   retrieve with the V2 index, rerank the prefixed text.

``R0_prefixed`` is the interesting one. The text handed to a reranker does
not have to be the text that was indexed, and ``hierarchy_path`` already sits
in PostgreSQL, so the prefix can be rendered per query for nothing. If that
arm matches ``R2_*``, the heading's benefit is available **without
re-embedding the corpus** — the 4,5 GPU-hours V2 would cost at full scale.

**Ranks beyond K are preserved, not discarded.** Reranking the top-K and
leaving the tail alone is what a real pipeline does, so a gold chunk that the
retriever placed outside K keeps its retrieval rank. Scoring it as "not
found" would flatter the reranker by hiding the recall it never had.

Resumable in the same way as embed_variants.py: one arm at a time, ranks
flushed to disk after every query.

Usage::

    python experiments/hierarchy_prefix/rerank.py --device auto --top-k 50
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from variants import render  # noqa: E402

DEFAULT_MODEL = "BAAI/bge-reranker-v2-m3"
DEFAULT_TOP_K = 50
DEFAULT_MAX_LENGTH = 1024

#: Applied to ``content_text`` BEFORE the prefix is attached, so the plain and
#: prefixed arms carry byte-identical provision text and differ only by the
#: heading. Capping afterwards would quietly give the two arms different
#: content and make the comparison meaningless.
DEFAULT_MAX_CONTENT_CHARS = 4000

ARMS = {
    # name           (index used for retrieval, variant used for rerank text)
    "R0_plain": ("V0", "V0"),
    "R0_prefixed": ("V0", "V2"),
    "R2_plain": ("V2", "V0"),
    "R2_prefixed": ("V2", "V2"),
}


def resolve_device(requested: str) -> str:
    import torch

    if requested == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but PyTorch cannot see a CUDA GPU")
    return requested


def rerank_one(
    *,
    retrieval_order,
    gold_row: int,
    top_k: int,
    score_pairs,
    build_text,
    question: str,
    chunk_id_of,
) -> int:
    """Rank of the gold chunk after reranking the top ``top_k`` candidates.

    Separated from the model so the bookkeeping — which is where a silent
    error would do the most damage — can be tested without a GPU.

    Two rules worth stating because getting either wrong flatters the method:

    * a gold chunk the retriever left outside the shortlist keeps its
      retrieval rank, since the reranker never saw it;
    * ties are broken by the retriever's order, so a run is reproducible and
      a block of equal scores cannot silently reorder.
    """
    position_in_order = int(list(retrieval_order).index(gold_row)) + 1
    if position_in_order > top_k:
        return position_in_order

    shortlist = list(retrieval_order[:top_k])
    pairs = [[question, build_text(chunk_id_of(row))] for row in shortlist]
    scores = score_pairs(pairs)
    if not isinstance(scores, list):
        scores = [scores]
    ordered = sorted(range(len(shortlist)), key=lambda j: (-scores[j], j))
    for place, j in enumerate(ordered, start=1):
        if shortlist[j] == gold_row:
            return place
    return position_in_order


def save(path: str, state: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(state, handle, ensure_ascii=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="experiments/hierarchy_prefix/out")
    parser.add_argument("--sample", default="experiments/hierarchy_prefix/out/sample_chunks.jsonl")
    parser.add_argument("--gold", default="experiments/hierarchy_prefix/out/gold_set.json")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--max-content-chars", type=int, default=DEFAULT_MAX_CONTENT_CHARS)
    parser.add_argument("--restart", action="store_true")
    parser.add_argument(
        "--arms",
        default=",".join(ARMS),
        help="comma-separated subset of: " + ", ".join(ARMS),
    )
    args = parser.parse_args()

    import numpy as np

    out = os.path.join(args.out_dir, "rerank_ranks.json")
    state = {"ranks": {}, "timings_sec": {}, "top_k": args.top_k, "model": args.model}
    if os.path.exists(out) and not args.restart:
        with open(out, encoding="utf-8") as handle:
            loaded = json.load(handle)
        if loaded.get("top_k") == args.top_k and loaded.get("model") == args.model:
            state = loaded
        else:
            print("Existing rerank_ranks.json used a different top_k/model - starting over.")

    with open(args.gold, encoding="utf-8") as handle:
        entries = json.load(handle)["entries"]
    with open(os.path.join(args.out_dir, "emb_ids.json"), encoding="utf-8") as handle:
        chunk_ids = json.load(handle)
    index_of = {cid: i for i, cid in enumerate(chunk_ids)}

    chunks: dict[str, dict] = {}
    with open(args.sample, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                content = row.get("content_text") or ""
                row["content_text"] = content[: args.max_content_chars]
                chunks[row["chunk_id"]] = row

    queries = np.load(os.path.join(args.out_dir, "emb_queries.npy"))
    matrices = {
        v: np.load(os.path.join(args.out_dir, f"emb_{v}.npy")) for v in ("V0", "V2")
    }

    # Retrieval order per index, computed once and shared by the arms using it.
    order_cache: dict[str, np.ndarray] = {}
    for name, matrix in matrices.items():
        order_cache[name] = np.argsort(-(queries @ matrix.T), axis=1)

    device = resolve_device(args.device)
    print(f"device={device}  model={args.model}  top_k={args.top_k}")
    print(f"questions={len(entries)}  pairs per arm={len(entries) * args.top_k:,}\n")

    from FlagEmbedding import FlagReranker

    reranker = FlagReranker(args.model, use_fp16=device.startswith("cuda"), devices=device)

    wanted = [a.strip() for a in args.arms.split(",") if a.strip()]
    for arm in wanted:
        if arm not in ARMS:
            raise SystemExit(f"Unknown arm {arm!r}; expected one of {list(ARMS)}")
        if len(state["ranks"].get(arm, [])) == len(entries):
            print(f"{arm}: already complete")
            continue

        index_name, text_variant = ARMS[arm]
        order = order_cache[index_name]
        done = state["ranks"].setdefault(arm, [])
        started = time.perf_counter()
        print(f"Reranking {arm}  (index {index_name}, text {text_variant}) …")

        for i in range(len(done), len(entries)):
            entry = entries[i]
            gold_row = index_of[entry["gold_chunk_id"]]
            def build_text(chunk_id: str) -> str:
                chunk = chunks[chunk_id]
                return render(
                    text_variant,
                    chunk.get("hierarchy_path"),
                    chunk.get("content_text") or "",
                )

            done.append(
                rerank_one(
                    retrieval_order=order[i],
                    gold_row=gold_row,
                    top_k=args.top_k,
                    score_pairs=lambda pairs: reranker.compute_score(
                        pairs, batch_size=args.batch_size, max_length=args.max_length
                    ),
                    build_text=build_text,
                    question=entry["question"],
                    chunk_id_of=lambda row: chunk_ids[row],
                )
            )

            if (i + 1) % 5 == 0 or i + 1 == len(entries):
                state["timings_sec"][arm] = round(time.perf_counter() - started, 1)
                save(out, state)
                rate = (i + 1 - 0) / (time.perf_counter() - started)
                print(
                    f"  {i + 1}/{len(entries)}  {rate:.2f} q/s  "
                    f"eta {(len(entries) - i - 1) / rate / 60:.1f} min   ",
                    end="\r",
                    flush=True,
                )
        print()
        state["timings_sec"][arm] = round(time.perf_counter() - started, 1)
        save(out, state)

    print(f"\nWrote {out}")
    for arm, seconds in state["timings_sec"].items():
        per_query = seconds / len(entries)
        print(f"  {arm:14} {seconds:>7.1f}s total   {per_query:.2f}s per question")
    print("\nNext: python experiments/hierarchy_prefix/evaluate.py")


if __name__ == "__main__":
    main()
