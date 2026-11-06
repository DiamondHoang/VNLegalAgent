#!/usr/bin/env python3
"""Dựng chỉ mục BM25 cho kênh từ vựng, đọc thẳng từ PostgreSQL.

    python database/bm25/build_index.py --out <thư mục>

**Vì sao đọc từ PostgreSQL chứ không từ ``data/processed/document_chunks.json``.**
File đó 491 MB và nằm ngoài repo, nên người clone về không có nó; PostgreSQL
thì là kho chính thức và ai dựng được hệ cũng có. Thứ tự dòng của hai nguồn
khác nhau không ảnh hưởng gì: thứ tự chỉ quyết định ánh xạ dòng ↔ ``chunk_id``,
và ánh xạ đó được ghi ra cùng chỉ mục.

**Chuỗi được lập chỉ mục là ``<tên văn bản> <nguyên văn điều khoản>``.** Đó là
toàn bộ lợi ích của kênh này: cũng BM25 ấy mà chỉ lập chỉ mục nội dung thì cho
0,782, đúng bằng dense thuần (0,775); có tên văn bản thì 0,904. Lặp tên hai
hay ba lần đã thử và tệ hơn (0,898 / 0,897) vì ``b = 1,0`` phạt chính độ dài
mà việc lặp vừa sinh ra.

**Không lọc từ hiếm.** Giữ nguyên toàn bộ 52.095 từ vựng, y như lúc đo. Bỏ
token có df thấp là một cấu hình khác, chưa đo trên bản này.

Đầu ra, bốn tệp cạnh nhau, đúng định dạng mà ``Bm25LexicalStore`` chờ đợi::

    bm25_title.npz         ma trận thưa CSR, 617.649 × 52.095
    bm25_title.len.npy     số âm tiết của từng chunk — ``b`` cần nó
    bm25_title.vocab.json  từ -> chỉ số cột
    bm25_title.ids.json    chỉ số dòng -> chunk_id
    bm25_title.meta.json   số liệu để đối chiếu

Trỏ ``VNLEGAL_BM25_DIR`` vào thư mục đó là hệ tự bật kênh thứ hai.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

from vnlegalagent.infrastructure.lexical.bm25_store import DEFAULT_INDEX_NAME  # noqa: E402
from vnlegalagent.infrastructure.lexical.tokenizer import tokenize  # noqa: E402

#: Một lượt quét, nối tên văn bản vào nội dung. ``ORDER BY c.id`` để hai lần
#: dựng trên cùng dữ liệu cho ra cùng một ánh xạ dòng ↔ chunk_id.
STREAM_CHUNKS = """
SELECT c.chunk_id AS chunk_id,
       coalesce(d.title, '') AS title,
       coalesce(c.content_text, '') AS content_text
FROM document_chunks AS c
LEFT JOIN documents AS d ON d.id = c.doc_id
ORDER BY c.id
"""

#: Đọc theo lô thay vì nạp 617.649 dòng vào RAM một lúc.
FETCH_SIZE = 10_000


def compose(title: str, content: str) -> str:
    """Chuỗi được lập chỉ mục. Một dấu cách giữa hai phần, y như lúc đo."""
    return f"{title} {content}" if title else content


async def _stream(pool, callback) -> int:
    rows = 0
    started = time.time()
    async with pool.acquire() as connection:
        async with connection.transaction():
            async for record in connection.cursor(
                STREAM_CHUNKS, prefetch=FETCH_SIZE
            ):
                callback(
                    record["chunk_id"],
                    tokenize(compose(record["title"], record["content_text"])),
                )
                rows += 1
                if rows % 100_000 == 0:
                    print(f"  {rows:,} chunk  {time.time()-started:.0f}s", flush=True)
    return rows


async def build(out_dir: str, name: str) -> None:
    import numpy as np
    from scipy import sparse

    from vnlegalagent.infrastructure.postgres.connection import (
        PostgresSettings,
        create_connection_pool,
    )

    pool = await create_connection_pool(PostgresSettings.from_env())
    try:
        # Lượt 1: từ điển và số ô khác 0. Hai lượt quét vẫn rẻ hơn giữ 38,8
        # triệu phần tử trong list Python rồi mới đổi sang numpy.
        print("lượt 1/2 — từ điển…", flush=True)
        vocab: dict[str, int] = {}
        nnz = 0

        def first_pass(_chunk_id: str, tokens: list[str]) -> None:
            nonlocal nnz
            seen = set()
            for token in tokens:
                if token not in vocab:
                    vocab[token] = len(vocab)
                seen.add(token)
            nnz += len(seen)

        n_docs = await _stream(pool, first_pass)
        print(f"{n_docs:,} chunk  {len(vocab):,} từ riêng biệt  {nnz:,} ô khác 0")

        print("lượt 2/2 — điền ma trận…", flush=True)
        indices = np.zeros(nnz, dtype=np.int32)
        values = np.zeros(nnz, dtype=np.float32)
        indptr = np.zeros(n_docs + 1, dtype=np.int64)
        lengths = np.zeros(n_docs, dtype=np.float32)
        ids: list[str] = []
        state = {"row": 0, "cursor": 0}

        def second_pass(chunk_id: str, tokens: list[str]) -> None:
            row, cursor = state["row"], state["cursor"]
            counts: dict[int, int] = {}
            for token in tokens:
                column = vocab[token]
                counts[column] = counts.get(column, 0) + 1
            end = cursor + len(counts)
            indices[cursor:end] = list(counts.keys())
            values[cursor:end] = list(counts.values())
            indptr[row + 1] = end
            lengths[row] = len(tokens)
            ids.append(chunk_id)
            state["row"], state["cursor"] = row + 1, end

        again = await _stream(pool, second_pass)
        if again != n_docs:
            raise RuntimeError(
                f"Lượt 2 thấy {again:,} chunk, lượt 1 thấy {n_docs:,}. Kho đổi "
                "giữa hai lượt — chỉ mục dựng ra sẽ trỏ sai điều khoản."
            )
    finally:
        await pool.close()

    os.makedirs(out_dir, exist_ok=True)
    matrix = sparse.csr_matrix(
        (values, indices, indptr), shape=(n_docs, len(vocab))
    )
    sparse.save_npz(os.path.join(out_dir, f"{name}.npz"), matrix)
    np.save(os.path.join(out_dir, f"{name}.len.npy"), lengths)
    for suffix, payload in (("vocab.json", vocab), ("ids.json", ids)):
        with open(os.path.join(out_dir, f"{name}.{suffix}"), "w",
                  encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False)
    with open(os.path.join(out_dir, f"{name}.meta.json"), "w",
              encoding="utf-8") as handle:
        json.dump(
            {
                "n_docs": n_docs,
                "n_terms": len(vocab),
                "nnz": int(nnz),
                "with_title": True,
                "avg_len": float(lengths.mean()),
                "source": "postgres",
            },
            handle,
            ensure_ascii=False,
        )
    print(
        f"\n{os.path.join(out_dir, name)}.npz\n"
        f"  {n_docs:,} × {len(vocab):,}  độ dài trung bình {lengths.mean():.1f} âm tiết"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default=os.environ.get("VNLEGAL_BM25_DIR", os.path.join(ROOT, "data", "bm25")),
        help="Thư mục ghi chỉ mục (mặc định: $VNLEGAL_BM25_DIR hoặc data/bm25)",
    )
    parser.add_argument("--name", default=DEFAULT_INDEX_NAME)
    args = parser.parse_args()
    asyncio.run(build(args.out, args.name))


if __name__ == "__main__":
    main()
