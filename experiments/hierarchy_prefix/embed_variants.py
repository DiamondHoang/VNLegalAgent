"""Embed the sample three ways with BGE-M3. Run this on the machine with the GPU.

The encode call mirrors ``processing/embed_document_chunks.py`` exactly —
same model, same ``max_length``, dense only, no instruction prefix. If it did
not, V0 would not be the current index's baseline and the comparison would
measure the difference between two embedding configs instead of the thing
under test.

**Resumable.** 15.065 embeddings is hours of work on a CPU, so this writes
rows to disk as it goes and can pick up where it stopped, the same way the
original indexing script does. Each variant's ``.npy`` is preallocated on disk
and filled in place; a small JSON file records how many rows of each are
finished. Interrupt it, lose power, hit an OOM — rerun the same command and it
continues from the last completed batch.

The checkpoint carries two independent fingerprints. The **corpus** one
covers model, ``max_length``, character cap, float16 setting and the identity
of the sample; change any of those and resuming would silently mix rows from
two configurations, so it refuses. The **queries** one covers the question
texts alone. Growing the gold set is how this experiment gains statistical
power, so it must only cost the few seconds of re-embedding the questions —
never the hours already spent on the chunk vectors, which do not depend on
what is asked of them.

Two details that decide whether the comparison is fair:

* **The content cap is applied before the prefix.** The original pipeline
  refuses text over 30.000 characters. Adding a 100-200 character prefix can
  push a chunk across that line, so capping afterwards would silently give
  V1/V2 a slightly different corpus. Content is cut first; every variant then
  carries byte-identical provision text.
* **Queries are embedded once.** The question does not change between
  variants — only the indexed text does.

Usage::

    python experiments/hierarchy_prefix/embed_variants.py --device auto
    # interrupted? same command again - it resumes
    python experiments/hierarchy_prefix/embed_variants.py --device auto --restart
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from variants import VARIANTS as ALL_VARIANTS, render  # noqa: E402

#: Mặc định vẫn là cả ba, CÓ CHỦ Ý, dù V1 đã bị loại khỏi phần đánh giá.
#:
#: fingerprint_corpus() có chứa ",".join(VARIANTS). Nên hạ mặc định xuống
#: ("V0","V2") sẽ làm checkpoint cũ không khớp và script đòi --restart, tức
#: là xoá emb_V0.npy và emb_V2.npy đang có sẵn rồi nhúng lại 4 phút GPU cho
#: đúng những vector không hề thay đổi.
#:
#: V1 bị loại ở khâu ĐÁNH GIÁ, không phải ở khâu nhúng: evaluate.py mặc định
#: --variants V0,V2. Ma trận V1 nằm im trên đĩa, không tốn gì.
#:
#: Với một corpus mới chưa từng nhúng thì --variants V0,V2 tiết kiệm được
#: khoảng 2 phút GPU; dùng khi đó.
DEFAULT_VARIANTS = ALL_VARIANTS
VARIANTS = DEFAULT_VARIANTS

DEFAULT_MODEL = "BAAI/bge-m3"
DEFAULT_MAX_LENGTH = 8192
DEFAULT_MAX_INPUT_CHARS = 30_000
QUERY_KEY = "queries"


def resolve_device(requested: str) -> str:
    import torch

    if requested == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but PyTorch cannot see a CUDA GPU")
    return requested


def load_rows(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _hash(parts: list[str]) -> str:
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]


def fingerprint_corpus(args, rows: list[dict]) -> str:
    """Identify the corpus half of the run: the three variant matrices.

    Includes the sample's identity (count plus first and last chunk_id)
    because re-running sample_chunks.py with a different seed produces a
    different corpus of the same size, and rows from the two would be
    indistinguishable once written.

    Deliberately does NOT include anything about the questions. Growing the
    gold set is the normal way this experiment gets more statistical power,
    and it must never cost the hours already spent embedding 5.002 chunks
    three ways — those vectors do not depend on what is asked of them.
    """
    return _hash(
        [
            args.model,
            str(args.max_length),
            str(args.max_input_chars),
            str(not args.no_float16),
            str(len(rows)),
            rows[0]["chunk_id"] if rows else "",
            rows[-1]["chunk_id"] if rows else "",
            ",".join(VARIANTS),
        ]
    )


def fingerprint_queries(args, queries: list[str]) -> str:
    """Identify the query matrix: the questions themselves, not just a count.

    Hashing the text rather than the number means rewording one question also
    invalidates it. A reworded question with the same index would otherwise
    keep a stale vector and be scored against the wrong embedding.
    """
    return _hash(
        [
            args.model,
            str(args.max_length),
            str(not args.no_float16),
            str(len(queries)),
            *queries,
        ]
    )


def npy_shape(path: str) -> tuple[int, ...] | None:
    """Read a ``.npy`` header's shape without numpy.

    Used to validate a legacy checkpoint, where comparing hashes is not
    possible. Stdlib only, so this also runs in a bare Python.
    """
    import ast

    if not os.path.exists(path):
        return None
    with open(path, "rb") as handle:
        if handle.read(6) != b"\x93NUMPY":
            return None
        major = handle.read(1)[0]
        handle.read(1)
        length = int.from_bytes(handle.read(2 if major == 1 else 4), "little")
        header = ast.literal_eval(handle.read(length).decode("latin1").strip())
    shape = header.get("shape")
    return tuple(shape) if shape else None


def _migrate_legacy(state: dict, out_dir: str, n_rows: int) -> dict:
    """Adopt a checkpoint written before the fingerprint was split in two.

    The old single fingerprint folded the question count into the corpus
    hash, so it cannot be compared against the new corpus hash — they differ
    by construction. Refusing on that basis would destroy exactly the work
    the split exists to protect.

    Hashes being unavailable, the matrices themselves are checked: every
    variant must be marked complete and its ``.npy`` must hold the right
    number of rows. That is a stronger guarantee than a hash anyway, since it
    inspects the artefact rather than a description of it.
    """
    problems = []
    for variant in VARIANTS:
        path = os.path.join(out_dir, f"emb_{variant}.npy")
        shape = npy_shape(path)
        if shape is None:
            problems.append(f"{variant}: emb_{variant}.npy is missing or not a .npy")
        elif shape[0] != n_rows:
            problems.append(f"{variant}: has {shape[0]} rows, the sample has {n_rows}")
        elif state["done"].get(variant, 0) != n_rows:
            problems.append(
                f"{variant}: checkpoint says {state['done'].get(variant, 0)}/{n_rows} rows"
            )
    if problems:
        raise SystemExit(
            "Found a checkpoint in the old single-fingerprint format, but its "
            "chunk matrices could not be verified:\n  "
            + "\n  ".join(problems)
            + "\nRe-run with --restart to rebuild them."
        )
    print(
        "Adopting a checkpoint from the old format. Verified all "
        f"{len(VARIANTS)} chunk matrices hold {n_rows:,} rows each; keeping them."
    )
    return state


def load_checkpoint(
    path: str, corpus_fp: str, queries_fp: str, restart: bool, *, out_dir: str, n_rows: int
) -> tuple[dict, bool]:
    """Return ``(state, queries_invalidated)``.

    The two halves are validated separately. A changed gold set resets only
    the query matrix; the variant matrices are kept, because nothing about
    them depends on the questions.
    """
    fresh = {"fingerprint_corpus": corpus_fp, "fingerprint_queries": queries_fp, "done": {}}
    if restart or not os.path.exists(path):
        return fresh, False

    with open(path, encoding="utf-8") as handle:
        state = json.load(handle)

    if "fingerprint_corpus" not in state and "fingerprint" in state:
        state = _migrate_legacy(state, out_dir, n_rows)
        state.pop("fingerprint", None)
        state["done"].pop(QUERY_KEY, None)  # cannot be trusted; cheap to redo
        state["fingerprint_corpus"] = corpus_fp
        state["fingerprint_queries"] = queries_fp
        return state, True

    if state.get("fingerprint_corpus") != corpus_fp:
        raise SystemExit(
            "The checkpoint was written for a different CORPUS configuration "
            f"({state.get('fingerprint_corpus')} != {corpus_fp}).\n"
            "Model, max_length, the character cap, the float16 setting or the "
            "sample itself has changed. Resuming would mix rows produced under "
            "two different settings. Re-run with --restart to start over."
        )

    queries_invalidated = state.get("fingerprint_queries") != queries_fp
    if queries_invalidated:
        # Only the questions moved. Keep every chunk vector; redo the queries,
        # which take seconds.
        state["done"].pop(QUERY_KEY, None)
        state["fingerprint_queries"] = queries_fp
    return state, queries_invalidated


def save_checkpoint(path: str, state: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(state, handle, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)  # atomic: a crash mid-write cannot corrupt the state


def embed_into(
    model,
    texts: list[str],
    *,
    out_path: str,
    key: str,
    done: int,
    batch_size: int,
    max_length: int,
    float16: bool,
    checkpoint_path: str,
    state: dict,
) -> float:
    """Fill ``out_path`` from row ``done`` onward, flushing after each batch."""
    import numpy as np

    if done >= len(texts):
        print(f"  {key}: already complete ({done:,} rows)")
        return 0.0

    handle = None
    started = time.perf_counter()
    try:
        for start in range(done, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            result = model.encode(
                batch,
                batch_size=len(batch),
                max_length=max_length,
                return_dense=True,
                return_sparse=False,
                return_colbert_vecs=False,
            )
            block = np.asarray(result["dense_vecs"], dtype="float32")

            # float16 rounding and L2 normalisation are both per-row, so doing
            # them per batch is identical to doing them at the end.
            if float16:
                block = block.astype("float16").astype("float32")
            norms = np.linalg.norm(block, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            block /= norms

            if handle is None:
                dim = block.shape[1]
                if os.path.exists(out_path) and done > 0:
                    handle = np.lib.format.open_memmap(out_path, mode="r+")
                    if handle.shape != (len(texts), dim):
                        raise SystemExit(
                            f"{out_path} has shape {handle.shape}, expected "
                            f"{(len(texts), dim)}. Re-run with --restart."
                        )
                else:
                    handle = np.lib.format.open_memmap(
                        out_path, mode="w+", dtype="float32", shape=(len(texts), dim)
                    )

            handle[start : start + len(block)] = block
            handle.flush()

            finished = start + len(block)
            state["done"][key] = finished
            save_checkpoint(checkpoint_path, state)

            elapsed = time.perf_counter() - started
            processed = finished - done
            rate = processed / elapsed if elapsed else 0.0
            eta = (len(texts) - finished) / rate / 60 if rate else 0.0
            print(
                f"  {key}: {finished:,}/{len(texts):,}  {rate:.1f}/s  eta {eta:.1f} min   ",
                end="\r",
                flush=True,
            )
    finally:
        if handle is not None:
            handle.flush()
            del handle
    print()
    return time.perf_counter() - started


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variants",
        default=",".join(DEFAULT_VARIANTS),
        help="biến thể cần nhúng. Mặc định cả ba để khớp checkpoint cũ; "
             "dùng V0,V2 khi nhúng một corpus hoàn toàn mới.",
    )
    parser.add_argument("--sample", default="experiments/hierarchy_prefix/out/sample_chunks.jsonl")
    parser.add_argument("--gold", default="experiments/hierarchy_prefix/out/gold_set.json")
    parser.add_argument("--out-dir", default="experiments/hierarchy_prefix/out")
    parser.add_argument("--checkpoint", default="experiments/hierarchy_prefix/out/emb_checkpoint.json")
    parser.add_argument("--restart", action="store_true", help="discard any checkpoint")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, help="default: CUDA 16, CPU 4")
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--max-input-chars", type=int, default=DEFAULT_MAX_INPUT_CHARS)
    parser.add_argument(
        "--no-float16",
        action="store_true",
        help="keep float32. By default vectors are rounded through float16 to "
        "match the production Qdrant collection (datatype=FLOAT16).",
    )
    args = parser.parse_args()

    # Gán vào biến module: fingerprint của checkpoint tính theo VARIANTS,
    # nên đổi tập biến thể sẽ tự đòi --restart thay vì lặng lẽ trộn.
    global VARIANTS
    VARIANTS = tuple(v.strip() for v in args.variants.split(",") if v.strip())
    unknown = [v for v in VARIANTS if v not in ALL_VARIANTS]
    if unknown:
        raise SystemExit(f"Biến thể lạ: {unknown}; chỉ có {list(ALL_VARIANTS)}")

    import numpy as np

    rows = load_rows(args.sample)
    with open(args.gold, encoding="utf-8") as handle:
        gold = json.load(handle)["entries"]
    queries = [entry["question"] for entry in gold]

    # Cap content FIRST, so all three variants carry identical provision text.
    truncated = 0
    for row in rows:
        content = row.get("content_text") or ""
        if len(content) > args.max_input_chars:
            row["content_text"] = content[: args.max_input_chars]
            truncated += 1

    corpus_fp = fingerprint_corpus(args, rows)
    queries_fp = fingerprint_queries(args, queries)
    os.makedirs(args.out_dir, exist_ok=True)
    state, queries_invalidated = load_checkpoint(
        args.checkpoint,
        corpus_fp,
        queries_fp,
        args.restart,
        out_dir=args.out_dir,
        n_rows=len(rows),
    )

    if args.restart:
        for key in (*VARIANTS, QUERY_KEY):
            path = os.path.join(args.out_dir, f"emb_{key}.npy")
            if os.path.exists(path):
                os.remove(path)
    elif queries_invalidated:
        # The matrix has to be rebuilt because its row count changed; the
        # three variant matrices are untouched.
        path = os.path.join(args.out_dir, f"emb_{QUERY_KEY}.npy")
        if os.path.exists(path):
            os.remove(path)
        print(
            "Gold set changed -> re-embedding the questions only "
            f"({len(queries)} of them). Chunk vectors are kept.\n"
        )

    total_units = len(rows) * len(VARIANTS) + len(queries)
    already = sum(state["done"].get(k, 0) for k in (*VARIANTS, QUERY_KEY))

    device = resolve_device(args.device)
    batch_size = args.batch_size or (16 if device.startswith("cuda") else 4)

    print(f"device={device}  batch_size={batch_size}  model={args.model}")
    print(f"chunks={len(rows):,}  queries={len(queries)}  truncated_content={truncated}")
    print(f"corpus fingerprint={corpus_fp}  queries fingerprint={queries_fp}")
    if already:
        print(f"resuming: {already:,}/{total_units:,} embeddings already on disk")
        for key, count in sorted(state["done"].items()):
            print(f"  {key}: {count:,}")
    print()

    from FlagEmbedding import BGEM3FlagModel

    model = BGEM3FlagModel(args.model, use_fp16=device.startswith("cuda"), devices=device)

    timings: dict[str, float] = dict(state.get("timings_sec", {}))

    for variant in VARIANTS:
        texts = [
            render(variant, row.get("hierarchy_path"), row.get("content_text") or "")
            for row in rows
        ]
        print(f"Embedding {variant} …")
        spent = embed_into(
            model,
            texts,
            out_path=os.path.join(args.out_dir, f"emb_{variant}.npy"),
            key=variant,
            done=state["done"].get(variant, 0),
            batch_size=batch_size,
            max_length=args.max_length,
            float16=not args.no_float16,
            checkpoint_path=args.checkpoint,
            state=state,
        )
        timings[variant] = round(timings.get(variant, 0.0) + spent, 1)
        state["timings_sec"] = timings
        save_checkpoint(args.checkpoint, state)

    print("Embedding queries (once - they are identical across variants) …")
    spent = embed_into(
        model,
        queries,
        out_path=os.path.join(args.out_dir, f"emb_{QUERY_KEY}.npy"),
        key=QUERY_KEY,
        done=state["done"].get(QUERY_KEY, 0),
        batch_size=batch_size,
        max_length=args.max_length,
        float16=not args.no_float16,
        checkpoint_path=args.checkpoint,
        state=state,
    )
    timings[QUERY_KEY] = round(timings.get(QUERY_KEY, 0.0) + spent, 1)

    with open(os.path.join(args.out_dir, "emb_ids.json"), "w", encoding="utf-8") as handle:
        json.dump([r["chunk_id"] for r in rows], handle)

    manifest = {
        "model": args.model,
        "device": device,
        "max_length": args.max_length,
        "max_input_chars": args.max_input_chars,
        "float16_roundtrip": not args.no_float16,
        "chunks": len(rows),
        "queries": len(queries),
        "truncated_content": truncated,
        "fingerprint_corpus": corpus_fp,
        "fingerprint_queries": queries_fp,
        "timings_sec": timings,
    }
    with open(os.path.join(args.out_dir, "emb_manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)

    # Only now is the run provably complete: every row of every matrix exists.
    incomplete = [
        key
        for key, expected_rows in (
            *((v, len(rows)) for v in VARIANTS),
            (QUERY_KEY, len(queries)),
        )
        if state["done"].get(key, 0) < expected_rows
    ]
    if incomplete:
        raise SystemExit(f"Still incomplete: {incomplete}. Re-run to continue.")

    print("\nDone. Next: python experiments/hierarchy_prefix/evaluate.py")
    for key, value in timings.items():
        print(f"  {key}: {value}s")


if __name__ == "__main__":
    main()
